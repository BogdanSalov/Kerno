//! Повний цикл обробки запиту:
//! 1. роутер складності → 2. retrieval із пам'яті → 3. гібридне ядро + speculative decoding
//! → 4. (для складних) режим міркування → 5. запис нових фактів, консолідація в кінці сесії.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;

use crate::adapters::{AdapterMeta, AdapterStore};
use crate::checkpoint;
use crate::memory::{
    embed_text, extract_facts, ConsolidationReport, Fact, MemoryStore, Recalled, WriteOutcome,
};
use crate::model::{Config, Model, State};
use crate::quant::Precision;
use crate::router::{route, Complexity, Route};
use crate::sessions::{now_ms, SessionLog, Turn};
use crate::speculative::{greedy_generate, speculative_generate, SpecResult};
use crate::tokenizer::Tokenizer;
use crate::web::{find_urls, WebClient, WebConfig, WebResult};

/// Розмір ембедінгів пам'яті для невченої моделі (у навченої береться з config.json).
pub const MEM_DIM: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum DraftKind {
    /// Окрема мала модель (без дистиляції з випадковими вагами майже не вгадує).
    Small,
    /// Квантизована до int4 копія основної моделі (self-speculative): дешевша й добре вгадує.
    Int4,
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub seed: u64,
    pub target_precision: Precision,
    pub draft: DraftKind,
    pub spec_k: usize,
    pub max_new_simple: usize,
    pub max_new_complex: usize,
    pub recall_k: usize,
    pub memory_dir: PathBuf,
    /// Тека з навченою моделлю (config.json, model.safetensors, tokenizer.json).
    pub checkpoint: Option<PathBuf>,
    /// Тека з навченою draft-моделлю (має той самий токенізатор).
    pub draft_checkpoint: Option<PathBuf>,
    /// Вихід в інтернет через SearXNG (None — вимкнено).
    pub web: Option<WebConfig>,
    /// Архітектура для невченої моделі (без --checkpoint); None — пресет small.
    pub model_config: Option<Config>,
    /// Журнал діалогів з оцінками (для онлайн-донавчання LoRA).
    pub sessions_dir: PathBuf,
    /// LoRA-адаптери користувачів.
    pub adapters_dir: PathBuf,
}

#[derive(Clone, Debug, Serialize)]
pub struct TurnStats {
    /// Чи працював speculative decoding у цій репліці (вимикається, якщо draft рідко вгадує).
    pub speculative: bool,
    pub generated_tokens: usize,
    pub verify_passes: usize,
    pub draft_acceptance: f32,
    pub tokens_per_target_pass: f32,
    pub early_exits: usize,
    pub experts_used: Vec<usize>,
    pub state_bytes: usize,
    pub context_tokens: usize,
    pub millis: u128,
}

#[derive(Clone, Debug, Serialize)]
pub struct MemoryWrite {
    pub fact: String,
    pub outcome: WriteOutcome,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChatReply {
    /// Id репліки в журналі (для 👍/👎 і виправлень).
    pub turn_id: String,
    /// Активна версія LoRA-адаптера користувача.
    pub adapter: Option<u32>,
    pub reply: String,
    pub route: Route,
    pub reasoning_mode: bool,
    pub recalled: Vec<Recalled>,
    pub memory_writes: Vec<MemoryWrite>,
    /// Результати пошуку в інтернеті, якщо він був.
    pub web: Option<WebResult>,
    pub stats: TurnStats,
}

struct UserSession {
    memory: MemoryStore,
    /// Моделі користувача: базові або з влитим LoRA-адаптером.
    target: Arc<Model>,
    draft: Arc<Model>,
    adapter: Option<u32>,
    /// Ковзне середнє частки прийнятих токенів draft.
    accept_ema: f32,
    /// Speculative decoding увімкнено (false — draft не вгадує, і він лише гальмує).
    spec_on: bool,
    ts: State,
    ds: State,
    /// Останній згенерований токен, який ще не поданий у стан.
    pending: Option<u32>,
}

pub struct Engine {
    pub cfg: EngineConfig,
    pub target: Arc<Model>,
    pub draft: Arc<Model>,
    pub target_f32_bytes: usize,
    /// Неквантизована базова модель (ваги з mmap): у неї вливаються адаптери.
    /// None для невченої моделі — там адаптерів немає.
    base_f32: Option<Arc<Model>>,
    pub sessions: SessionLog,
    pub adapters: AdapterStore,
    web: Option<Arc<WebClient>>,
    pub tokenizer: Arc<Tokenizer>,
    pub trained: bool,
    users: HashMap<String, UserSession>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelInfo {
    pub target: Config,
    pub draft: Config,
    pub target_precision: String,
    pub draft_kind: String,
    pub trained: bool,
    pub tokenizer: String,
    pub vocab: usize,
    pub total_params: usize,
    pub active_params_per_token: usize,
    pub weight_bytes: usize,
    pub weight_bytes_f32: usize,
    pub draft_weight_bytes: usize,
    /// (контекст, байти стану гібрида, байти KV-кешу чистого Transformer)
    pub state_vs_transformer: Vec<(usize, usize, usize)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AdaptersInfo {
    pub active: Option<u32>,
    pub versions: Vec<AdapterMeta>,
}

pub fn sanitize_user(id: &str) -> String {
    let s: String = id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(64)
        .collect();
    if s.is_empty() {
        "default".into()
    } else {
        s
    }
}

impl Engine {
    pub fn new(cfg: EngineConfig) -> anyhow::Result<Self> {
        let (base, target, tokenizer) = match &cfg.checkpoint {
            Some(dir) => {
                // Ваги відображаються з файлу (mmap); квантизована копія будується пошарово.
                let base = checkpoint::load_model(dir)?;
                let tok_path = dir.join(checkpoint::TOKENIZER_FILE);
                let tok = if tok_path.exists() {
                    Tokenizer::from_file(&tok_path)?
                } else {
                    Tokenizer::Bytes
                };
                anyhow::ensure!(
                    tok.vocab_size() <= base.cfg.vocab,
                    "словник токенізатора ({}) більший за vocab моделі ({})",
                    tok.vocab_size(),
                    base.cfg.vocab
                );
                let target = base.quantized(cfg.target_precision);
                (Some(base), target, tok)
            }
            None => {
                let tok = Tokenizer::Bytes;
                let mut mc = cfg
                    .model_config
                    .clone()
                    .unwrap_or_else(|| Config::target(tok.vocab_size(), MEM_DIM));
                mc.vocab = mc.vocab.max(tok.vocab_size());
                // Поблокова ініціалізація з одразу квантизацією: великі пресети не потребують RAM під f32.
                (
                    None,
                    Model::new_quantized(mc, cfg.seed, cfg.target_precision),
                    tok,
                )
            }
        };
        let target_f32_bytes = target.total_params() * 4;
        let draft = match (&cfg.draft_checkpoint, cfg.draft) {
            (Some(dir), _) => {
                let d = checkpoint::load_model_with(dir, Some(cfg.target_precision))?;
                anyhow::ensure!(
                    d.cfg.vocab == target.cfg.vocab && d.cfg.mem_dim == target.cfg.mem_dim,
                    "draft-модель має інший vocab або mem_dim, ніж основна"
                );
                d
            }
            (None, DraftKind::Small) => Model::new(
                Config::draft(target.cfg.vocab, target.cfg.mem_dim),
                cfg.seed + 1,
            ),
            (None, DraftKind::Int4) => {
                let mut d = match &base {
                    Some(b) => b.quantized(Precision::Int4),
                    None => target.quantized(Precision::Int4),
                };
                d.cfg.name = "draft (int4 копія target)".into();
                d
            }
        };
        let web = cfg.web.clone().map(WebClient::new).transpose()?.map(Arc::new);
        Ok(Engine {
            web,
            sessions: SessionLog {
                dir: cfg.sessions_dir.clone(),
            },
            adapters: AdapterStore {
                root: cfg.adapters_dir.clone(),
            },
            base_f32: base.map(Arc::new),
            trained: cfg.checkpoint.is_some(),
            cfg,
            target: Arc::new(target),
            draft: Arc::new(draft),
            target_f32_bytes,
            tokenizer: Arc::new(tokenizer),
            users: HashMap::new(),
        })
    }

    pub fn info(&self) -> ModelInfo {
        ModelInfo {
            target: self.target.cfg.clone(),
            draft: self.draft.cfg.clone(),
            target_precision: format!("{:?}", self.cfg.target_precision),
            draft_kind: match &self.cfg.draft_checkpoint {
                Some(p) => format!("checkpoint {}", p.display()),
                None => format!("{:?}", self.cfg.draft),
            },
            trained: self.trained,
            tokenizer: match *self.tokenizer {
                Tokenizer::Bytes => "bytes".into(),
                Tokenizer::Bpe(..) => "bpe".into(),
            },
            vocab: self.tokenizer.vocab_size(),
            total_params: self.target.total_params(),
            active_params_per_token: self.target.active_params(),
            weight_bytes: self.target.weight_bytes(),
            weight_bytes_f32: self.target_f32_bytes,
            draft_weight_bytes: self.draft.weight_bytes(),
            state_vs_transformer: [1_024, 8_192, 65_536, 1_048_576]
                .iter()
                .map(|&c| {
                    let (h, t) = self.target.state_bytes_at(c);
                    (c, h, t)
                })
                .collect(),
        }
    }

    fn memory_path(&self, user: &str) -> PathBuf {
        self.cfg.memory_dir.join(format!("{user}.json"))
    }

    /// Моделі користувача: якщо є активний LoRA-адаптер, він вливається в копію
    /// базових f32-ваг, а потім модель квантизується як основна.
    fn user_models(&self, user: &str) -> (Arc<Model>, Arc<Model>, Option<u32>) {
        let Some(base) = &self.base_f32 else {
            return (Arc::clone(&self.target), Arc::clone(&self.draft), None);
        };
        let mut merged = (**base).clone();
        match self.adapters.apply_active(user, &mut merged) {
            Ok(Some(v)) => {
                let target = Arc::new(merged.quantized(self.cfg.target_precision));
                let draft =
                    if self.cfg.draft_checkpoint.is_none() && self.cfg.draft == DraftKind::Int4 {
                        Arc::new(merged.quantized(Precision::Int4))
                    } else {
                        Arc::clone(&self.draft)
                    };
                (target, draft, Some(v))
            }
            Ok(None) => (Arc::clone(&self.target), Arc::clone(&self.draft), None),
            Err(e) => {
                tracing::warn!(
                    "адаптер користувача {user} не завантажився: {e:#}; використовую базову модель"
                );
                (Arc::clone(&self.target), Arc::clone(&self.draft), None)
            }
        }
    }

    fn session(&mut self, user: &str) -> &mut UserSession {
        if !self.users.contains_key(user) {
            let memory = MemoryStore::load_or_new(&self.memory_path(user), self.target.cfg.mem_dim);
            let (target, draft, adapter) = self.user_models(user);
            let s = UserSession {
                memory,
                ts: target.new_state(),
                ds: draft.new_state(),
                target,
                draft,
                adapter,
                accept_ema: 0.5,
                spec_on: true,
                pending: None,
            };
            self.users.insert(user.to_string(), s);
        }
        self.users.get_mut(user).unwrap()
    }

    /// Перезавантажує моделі користувача після навчання чи відкату адаптера.
    /// Пам'ять зберігається, робочий стан діалогу скидається.
    pub fn reload_user_models(&mut self, user_id: &str) {
        let user = sanitize_user(user_id);
        if self.users.contains_key(&user) {
            let (target, draft, adapter) = self.user_models(&user);
            let s = self.users.get_mut(&user).unwrap();
            s.ts = target.new_state();
            s.ds = draft.new_state();
            s.target = target;
            s.draft = draft;
            s.adapter = adapter;
            s.accept_ema = 0.5;
            s.spec_on = true;
            s.pending = None;
        }
    }

    pub fn feedback(
        &mut self,
        user_id: &str,
        turn_id: &str,
        rating: Option<i8>,
        correction: Option<String>,
    ) -> anyhow::Result<bool> {
        self.sessions
            .feedback(&sanitize_user(user_id), turn_id, rating, correction)
    }

    pub fn adapters_info(&self, user_id: &str) -> AdaptersInfo {
        let user = sanitize_user(user_id);
        let st = self.adapters.state(&user);
        AdaptersInfo {
            active: st.active,
            versions: self.adapters.list(&user),
        }
    }

    pub fn rollback_adapter(
        &mut self,
        user_id: &str,
        to: Option<u32>,
    ) -> anyhow::Result<Option<u32>> {
        let user = sanitize_user(user_id);
        let v = self.adapters.rollback(&user, to)?;
        self.reload_user_models(&user);
        Ok(v)
    }

    pub fn chat(&mut self, user_id: &str, message: &str) -> anyhow::Result<ChatReply> {
        let user = sanitize_user(user_id);
        let started = Instant::now();
        let cfg = self.cfg.clone();
        let path = self.memory_path(&user);
        let tok = Arc::clone(&self.tokenizer);
        let log = self.sessions.clone();
        let web = self.web.clone();
        let sp = tok.specials();
        let user_ids = tok.encode(message);
        let sess = self.session(&user);
        // Моделі користувача (базові або з LoRA) — окремі Arc, щоб не тримати позику сесії.
        let target_arc = Arc::clone(&sess.target);
        let draft_arc = Arc::clone(&sess.draft);
        let (target, draft) = (&*target_arc, &*draft_arc);
        let mem_dim = target.cfg.mem_dim;

        // 1. Роутер складності.
        let r = route(message);
        let complex = r.complexity == Complexity::Complex;

        // 2. Retrieval: факти → memory tokens для cross-attention.
        let recalled = sess.memory.retrieve(message, cfg.recall_k);
        let mut mem_texts: Vec<String> = recalled.iter().map(|f| f.text.clone()).collect();

        // 2б. Інтернет: пошук через SearXNG і/або сторінки з посилань → уривки теж ідуть у memory tokens.
        let urls = find_urls(message);
        let web_result = match &web {
            Some(w) if r.needs_web || !urls.is_empty() => {
                let query: String = message.split_whitespace().filter(|t| !t.contains("://")).collect::<Vec<_>>().join(" ");
                let wr = w.research(&query, &urls, 4);
                mem_texts.extend(wr.passages.iter().map(|p| p.text.clone()));
                Some(wr)
            }
            _ => None,
        };
        let embs: Vec<Vec<f32>> = mem_texts.iter().map(|t| embed_text(t, mem_dim)).collect();
        target.set_memory(&mut sess.ts, &embs);
        draft.set_memory(&mut sess.ds, &embs);

        // 3. Prefill: стан SSM переноситься між репліками — це робоча пам'ять діалогу.
        // Формат як у SFT: <bos> <|user|> … <|assistant|> [<think>] … <eos> <|user|> …
        let mut prompt = Vec::new();
        prompt.extend(sess.pending.take());
        if sess.ts.pos == 0 && prompt.is_empty() {
            prompt.push(sp.bos);
        }
        prompt.push(sp.user);
        prompt.extend(user_ids);
        prompt.push(sp.assistant);
        if complex {
            prompt.push(sp.think); // режим міркування
        }

        let mut tstats = target.new_stats();
        let mut dstats = draft.new_stats();
        let (ctx, last) = prompt.split_at(prompt.len() - 1);
        let spec_on = sess.spec_on;
        for &t in ctx {
            target.step(&mut sess.ts, t, false, &mut tstats);
            if spec_on {
                draft.step(&mut sess.ds, t, false, &mut dstats);
            }
        }
        let prefill_exits = tstats.early_exits;

        // 4. Генерація: speculative decoding; early exit лише для простих запитів.
        let max_new = if complex {
            cfg.max_new_complex
        } else {
            cfg.max_new_simple
        };
        let res = if spec_on {
            let r = speculative_generate(
                target,
                draft,
                &mut sess.ts,
                &mut sess.ds,
                last[0],
                max_new,
                cfg.spec_k,
                !complex,
                sp.eos,
                &mut tstats,
                &mut dstats,
            );
            // Адаптивність: якщо draft вгадує рідше ніж ~30%, він більше гальмує, ніж допомагає.
            // Тоді до кінця сесії генеруємо без нього (стан draft далі не оновлюється).
            sess.accept_ema = 0.6 * sess.accept_ema + 0.4 * r.acceptance_rate();
            if sess.accept_ema < 0.3 {
                sess.spec_on = false;
            }
            r
        } else {
            let tokens = greedy_generate(
                target,
                &mut sess.ts,
                last[0],
                max_new,
                !complex,
                sp.eos,
                &mut tstats,
            );
            SpecResult {
                verify_passes: tokens.len(),
                tokens,
                ..Default::default()
            }
        };
        // Останній токен (зокрема <eos>) ще не поданий у стан: подамо його на початку наступної репліки.
        sess.pending = res.tokens.last().copied();
        let end = res
            .tokens
            .iter()
            .position(|&t| t == sp.eos)
            .unwrap_or(res.tokens.len());
        let reply: String = tok
            .decode(&res.tokens[..end])
            .chars()
            .filter(|c| *c != '\u{FFFD}' && (!c.is_control() || *c == '\n'))
            .collect();

        // 5. Запис нових фактів у пам'ять і збереження на диск.
        let memory_writes = extract_facts(message)
            .into_iter()
            .map(|(k, t, multi)| MemoryWrite {
                outcome: sess.memory.write(&k, &t, multi),
                fact: t,
            })
            .collect();
        sess.memory.save(&path)?;

        // 6. Журнал для онлайн-донавчання (оцінки й виправлення додаються пізніше).
        let ts_ms = now_ms();
        let turn_id = format!("{ts_ms}-{}", sess.ts.pos);
        let adapter = sess.adapter;
        log.append(
            &user,
            &Turn {
                id: turn_id.clone(),
                ts: ts_ms,
                user: message.to_string(),
                assistant: reply.clone(),
                memory: mem_texts.clone(),
                rating: None,
                correction: None,
            },
        )?;

        let experts_used = tstats
            .expert_counts
            .iter()
            .map(|l| l.iter().filter(|&&c| c > 0).count())
            .collect();
        Ok(ChatReply {
            turn_id,
            adapter,
            reply,
            route: r,
            reasoning_mode: complex,
            recalled,
            memory_writes,
            web: web_result,
            stats: TurnStats {
                speculative: spec_on,
                generated_tokens: res.tokens.len(),
                verify_passes: res.verify_passes,
                draft_acceptance: res.acceptance_rate(),
                tokens_per_target_pass: res.tokens_per_pass(),
                early_exits: tstats.early_exits - prefill_exits,
                experts_used,
                state_bytes: sess.ts.bytes(),
                context_tokens: sess.ts.pos,
                millis: started.elapsed().as_millis(),
            },
        })
    }

    /// Кінець сесії: «сон» пам'яті й скидання робочої пам'яті (стану).
    pub fn end_session(&mut self, user_id: &str) -> anyhow::Result<ConsolidationReport> {
        let user = sanitize_user(user_id);
        let path = self.memory_path(&user);
        let sess = self.session(&user);
        let rep = sess.memory.consolidate();
        sess.ts = sess.target.new_state();
        sess.ds = sess.draft.new_state();
        sess.accept_ema = 0.5;
        sess.spec_on = true;
        sess.pending = None;
        sess.memory.save(&path)?;
        Ok(rep)
    }

    pub fn facts(&mut self, user_id: &str) -> Vec<Fact> {
        let user = sanitize_user(user_id);
        self.session(&user).memory.facts.clone()
    }

    pub fn clear_memory(&mut self, user_id: &str) -> anyhow::Result<()> {
        let user = sanitize_user(user_id);
        let path = self.memory_path(&user);
        self.users.remove(&user);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        self.sessions.clear(&user)?;
        Ok(())
    }
}
