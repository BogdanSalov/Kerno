//! Повний цикл обробки запиту:
//! 1. роутер складності → 2. retrieval із пам'яті → 3. гібридне ядро + speculative decoding
//! → 4. (для складних) режим міркування → 5. запис нових фактів, консолідація в кінці сесії.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;

use crate::adapters::{AdapterMeta, AdapterStore};
use crate::agent::tasks::{Task, TaskStore};
use crate::agent::tools::{self, now_line, run_tool, ToolEnv, ToolOutcome, ToolSpec};
use crate::agent::{system_prompt, AgentReply, AgentRun, AgentStatus, HfLlm, Limits};
use crate::checkpoint;
use crate::hf::{sample, HfModel, HfState, HfTokenizer, KvPrecision, Sampling, ScaleMode};
use crate::memory::{
    embed_text, extract_facts, ConsolidationReport, Fact, MemoryStore, Recalled, WriteOutcome,
};
use crate::model::{Config, Model, State};
use crate::quant::Precision;
use crate::router::{route, Complexity, Route};
use crate::sessions::{now_ms, SessionLog, Turn};
use crate::speculative::{greedy_generate, speculative_generate, SpecResult};
use crate::tensor::Rng;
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
    /// Готова модель з Hugging Face (BitNet b1.58, Falcon3-1.58bit, Llama) замість гібрида.
    pub hf: Option<HfOptions>,
    /// Агент: робоча тека, ліміти, семплінг.
    pub agent: AgentConfig,
}

#[derive(Clone, Debug)]
pub struct AgentConfig {
    /// Тут лежать задачі й пісочниця файлів: `<dir>/<user>/tasks.json`, `<dir>/<user>/files/`.
    pub dir: PathBuf,
    pub limits: Limits,
    /// Семплінг кроків агента (за замовчуванням жадібно: так виклики стабільніші).
    pub sampling: Sampling,
    /// Проєкт коду, з яким працюють інструменти code_* і run (None — вимкнено).
    pub code: Option<crate::agent::code::CodeConfig>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        AgentConfig {
            dir: PathBuf::from("./data/agent"),
            limits: Limits::default(),
            sampling: Sampling {
                temperature: 0.0,
                top_p: 0.9,
                top_k: 20,
                repetition_penalty: 1.0,
            },
            code: None,
        }
    }
}

/// Задачі користувача для бічної панелі чату.
#[derive(Clone, Debug, Serialize)]
pub struct TasksInfo {
    pub open: Vec<Task>,
    /// Останні виконані (до 20).
    pub done: Vec<Task>,
    /// Прострочені й на найближчі 24 години.
    pub reminders: Vec<Task>,
    /// Поточний місцевий час «YYYY-MM-DD HH:MM» (щоб клієнт міг позначити прострочені).
    pub now: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct AgentInfo {
    /// Агент працює лише з готовою HF-моделлю: невчена гібридна модель не вміє викликати інструменти.
    pub available: bool,
    pub tools: Vec<ToolSpec>,
    pub max_steps: usize,
    pub auto_approve: bool,
    /// Тека проєкту коду, якщо інструменти коду ввімкнені.
    pub workspace: Option<String>,
}

#[derive(Clone, Debug)]
pub struct HfOptions {
    pub dir: PathBuf,
    pub scale: ScaleMode,
    pub sampling: Sampling,
    /// Системний промпт (None — без нього).
    pub system: Option<String>,
    /// Максимум нових токенів у відповіді.
    pub max_new: usize,
    /// Ліміт контексту в токенах (0 — скільки дозволяє модель). Коли діалог не влазить,
    /// найстаріші репліки відкидаються, і KV-кеш більше не росте.
    pub max_ctx: usize,
    /// Точність KV-кешу.
    pub kv: KvPrecision,
}

/// Скільки чатів тримають KV-кеш одночасно. В інших кеш звільняється (історія лишається,
/// і при поверненні в чат вона подається в модель заново).
pub const HOT_CHATS: usize = 3;

/// Завантажена HF-модель з токенізатором.
pub struct HfBundle {
    pub model: HfModel,
    pub tok: HfTokenizer,
    pub opts: HfOptions,
}

#[derive(Clone, Debug, Serialize)]
pub struct HfInfo {
    pub dir: String,
    pub config: crate::hf::HfConfig,
    pub total_params: usize,
    pub weight_bytes: usize,
    pub scale_mode: ScaleMode,
    pub sampling: Sampling,
    pub chat_template: bool,
}

struct HfSession {
    state: HfState,
    /// Діалог: (роль, текст). Контекст пам'яті й пошуку додається лише до поточного запиту,
    /// тож префікс попередніх реплік не змінюється, і його K/V беруться з кешу.
    history: Vec<(String, String)>,
    rng: Rng,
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
    hf: Option<HfSession>,
    /// Агент: окремий кеш K/V (свій системний промпт), незавершене завдання й генератор.
    agent_state: Option<HfState>,
    agent_run: Option<AgentRun>,
    agent_rng: Rng,
    /// Час зміни файлу пам'яті, з якого її прочитано (пам'ять спільна для чатів користувача).
    mem_mtime: Option<std::time::SystemTime>,
    /// Проєкт коду цього чату (замість --agent-workspace).
    workspace: Option<crate::agent::code::CodeConfig>,
    /// Коли чат востаннє працював з KV-кешем HF-моделі (для звільнення кешу неактивних чатів).
    kv_used: Instant,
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
    pub hf: Option<Arc<HfBundle>>,
    users: HashMap<String, UserSession>,
    /// Байти кожного токена HF-моделі для constrained decoding (будується при першому запуску агента).
    agent_vocab: Option<Arc<Vec<Vec<u8>>>>,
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
    /// Якщо працює готова модель з Hugging Face — її параметри.
    pub hf: Option<HfInfo>,
    pub agent: AgentInfo,
}

#[derive(Clone, Debug, Serialize)]
pub struct AdaptersInfo {
    pub active: Option<u32>,
    pub versions: Vec<AdapterMeta>,
}

/// Роздільник користувача й чату в ключі сесії: `bogdan~chat-3`.
/// Пам'ять, журнал, адаптери й задачі — спільні для всіх чатів користувача,
/// а стан діалогу, історія й workspace агента — свої в кожного чату.
pub const CHAT_SEP: char = '~';

fn clean_id(id: &str) -> String {
    id.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(64)
        .collect()
}

/// Ключ сесії: `user` або `user~chat` (лише літери, цифри, `-`, `_`).
pub fn sanitize_user(id: &str) -> String {
    let (user, chat) = match id.split_once(CHAT_SEP) {
        Some((u, c)) => (clean_id(u), clean_id(c)),
        None => (clean_id(id), String::new()),
    };
    let user = if user.is_empty() { "default".to_string() } else { user };
    if chat.is_empty() {
        user
    } else {
        format!("{user}{CHAT_SEP}{chat}")
    }
}

/// Користувач без чату: `bogdan~chat-3` → `bogdan`.
pub fn base_user(key: &str) -> &str {
    key.split(CHAT_SEP).next().unwrap_or(key)
}

impl Engine {
    pub fn new(mut cfg: EngineConfig) -> anyhow::Result<Self> {
        let hf = match &cfg.hf {
            Some(o) => {
                let t0 = Instant::now();
                let mut model = HfModel::load(&o.dir, o.scale)?;
                model.kv_precision = o.kv;
                if o.max_ctx > 0 {
                    model.cfg.max_ctx = model.cfg.max_ctx.min(o.max_ctx);
                }
                let tok = HfTokenizer::load(&o.dir, &model.cfg)?;
                tracing::info!(
                    "HF-модель {} ({}, {:.2}B параметрів, ваги {:.0} МБ) завантажена за {:.1} с",
                    o.dir.display(),
                    model.cfg.architecture,
                    model.total_params() as f64 / 1e9,
                    model.weight_bytes() as f64 / 1e6,
                    t0.elapsed().as_secs_f32()
                );
                // Гібрид у цьому режимі не відповідає: беремо найменший пресет, щоб не займати пам'ять.
                cfg.checkpoint = None;
                cfg.draft_checkpoint = None;
                cfg.model_config = Config::preset("tiny", crate::tokenizer::VOCAB, MEM_DIM);
                Some(Arc::new(HfBundle {
                    model,
                    tok,
                    opts: o.clone(),
                }))
            }
            None => None,
        };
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
        let web = cfg
            .web
            .clone()
            .map(WebClient::new)
            .transpose()?
            .map(Arc::new);
        Ok(Engine {
            web,
            sessions: SessionLog {
                dir: cfg.sessions_dir.clone(),
            },
            adapters: AdapterStore {
                root: cfg.adapters_dir.clone(),
            },
            base_f32: base.map(Arc::new),
            trained: cfg.checkpoint.is_some() || hf.is_some(),
            hf,
            cfg,
            target: Arc::new(target),
            draft: Arc::new(draft),
            target_f32_bytes,
            tokenizer: Arc::new(tokenizer),
            users: HashMap::new(),
            agent_vocab: None,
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
            hf: self.hf.as_ref().map(|h| HfInfo {
                dir: h.opts.dir.display().to_string(),
                config: h.model.cfg.clone(),
                total_params: h.model.total_params(),
                weight_bytes: h.model.weight_bytes(),
                scale_mode: h.model.scale_mode,
                sampling: h.opts.sampling.clone(),
                chat_template: h.tok.has_template(),
            }),
            agent: AgentInfo {
                available: self.hf.is_some(),
                tools: tools::specs(self.web.is_some(), self.cfg.agent.code.is_some()),
                max_steps: self.cfg.agent.limits.max_steps,
                auto_approve: self.cfg.agent.limits.auto_approve,
                workspace: self
                    .cfg
                    .agent
                    .code
                    .as_ref()
                    .map(|c| c.root.display().to_string()),
            },
        }
    }

    fn memory_path(&self, user: &str) -> PathBuf {
        self.cfg.memory_dir.join(format!("{}.json", base_user(user)))
    }

    /// Моделі користувача: якщо є активний LoRA-адаптер, він вливається в копію
    /// базових f32-ваг, а потім модель квантизується як основна.
    fn user_models(&self, user: &str) -> (Arc<Model>, Arc<Model>, Option<u32>) {
        let Some(base) = &self.base_f32 else {
            return (Arc::clone(&self.target), Arc::clone(&self.draft), None);
        };
        let mut merged = (**base).clone();
        match self.adapters.apply_active(base_user(user), &mut merged) {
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
        let mem_path = self.memory_path(user);
        let mtime = std::fs::metadata(&mem_path).and_then(|m| m.modified()).ok();
        if let Some(s) = self.users.get_mut(user) {
            // Пам'ять спільна для всіх чатів користувача: якщо інший чат її змінив, перечитуємо.
            if mtime.is_some() && s.mem_mtime != mtime {
                s.memory = MemoryStore::load_or_new(&mem_path, self.target.cfg.mem_dim);
                s.mem_mtime = mtime;
            }
        }
        if !self.users.contains_key(user) {
            let memory = MemoryStore::load_or_new(&mem_path, self.target.cfg.mem_dim);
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
                hf: None,
                agent_state: None,
                agent_run: None,
                agent_rng: Rng::new(self.cfg.seed ^ 0xa9e7),
                mem_mtime: mtime,
                workspace: None,
                kv_used: Instant::now(),
            };
            self.users.insert(user.to_string(), s);
        }
        self.users.get_mut(user).unwrap()
    }

    /// Перезавантажує моделі користувача після навчання чи відкату адаптера.
    /// Пам'ять зберігається, робочий стан діалогу скидається.
    pub fn reload_user_models(&mut self, user_id: &str) {
        let base = base_user(&sanitize_user(user_id)).to_string();
        let keys: Vec<String> = self.users.keys().filter(|k| base_user(k) == base).cloned().collect();
        for user in keys {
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
            .feedback(base_user(&sanitize_user(user_id)), turn_id, rating, correction)
    }

    pub fn adapters_info(&self, user_id: &str) -> AdaptersInfo {
        let key = sanitize_user(user_id);
        let user = base_user(&key);
        let st = self.adapters.state(user);
        AdaptersInfo {
            active: st.active,
            versions: self.adapters.list(user),
        }
    }

    pub fn rollback_adapter(
        &mut self,
        user_id: &str,
        to: Option<u32>,
    ) -> anyhow::Result<Option<u32>> {
        let user = base_user(&sanitize_user(user_id)).to_string();
        let v = self.adapters.rollback(&user, to)?;
        self.reload_user_models(&user);
        Ok(v)
    }

    pub fn chat(&mut self, user_id: &str, message: &str) -> anyhow::Result<ChatReply> {
        if let Some(hf) = self.hf.clone() {
            return self.chat_hf(&hf, user_id, message);
        }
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
                let query: String = message
                    .split_whitespace()
                    .filter(|t| !t.contains("://"))
                    .collect::<Vec<_>>()
                    .join(" ");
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
            base_user(&user),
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

    /// Репліка готової HF-моделі. Пам'ять і результати пошуку йдуть у текст запиту
    /// (у Transformer немає cross-attention на memory tokens), а K/V спільного префікса
    /// діалогу беруться з кешу попередньої репліки.
    fn chat_hf(
        &mut self,
        hf: &HfBundle,
        user_id: &str,
        message: &str,
    ) -> anyhow::Result<ChatReply> {
        let user = sanitize_user(user_id);
        let started = Instant::now();
        let cfg = self.cfg.clone();
        let path = self.memory_path(&user);
        let log = self.sessions.clone();
        let web = self.web.clone();
        let seed = cfg.seed
            ^ user
                .bytes()
                .fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64));
        let sess = self.session(&user);
        sess.kv_used = Instant::now();

        let r = route(message);
        let complex = r.complexity == Complexity::Complex;
        let recalled = sess.memory.retrieve(message, cfg.recall_k);
        let mut mem_texts: Vec<String> = recalled.iter().map(|f| f.text.clone()).collect();
        let urls = find_urls(message);
        let web_result = match &web {
            Some(w) if r.needs_web || !urls.is_empty() => {
                let query: String = message
                    .split_whitespace()
                    .filter(|t| !t.contains("://"))
                    .collect::<Vec<_>>()
                    .join(" ");
                Some(w.research(&query, &urls, 4))
            }
            _ => None,
        };
        let mut context = String::new();
        if !recalled.is_empty() {
            context.push_str("Що відомо про користувача:\n");
            for f in &recalled {
                context.push_str(&format!("- {}\n", f.text));
            }
        }
        if let Some(wr) = &web_result {
            if !wr.passages.is_empty() {
                context
                    .push_str("Результати пошуку в інтернеті (посилайся на джерела за номером):\n");
                for (n, p) in wr.passages.iter().enumerate() {
                    context.push_str(&format!("[{}] {}\n{}\n", n + 1, p.url, p.text));
                    mem_texts.push(p.text.clone());
                }
            }
        }
        let user_turn = if context.is_empty() {
            message.to_string()
        } else {
            format!("{context}\nЗапит: {message}")
        };

        let hs = sess.hf.get_or_insert_with(|| HfSession {
            state: hf.model.new_state(),
            history: vec![],
            rng: Rng::new(seed),
        });
        let max_new = hf.opts.max_new;
        let max_ctx = hf.model.cfg.max_ctx;
        // Якщо діалог не влазить у контекст, відкидаємо найстаріші пари реплік — одразу із
        // запасом (до ¾ ліміту), щоб префікс не зсувався і кеш не перераховувався щоразу.
        let mut skip = 0;
        let mut limit = max_ctx;
        let ids = loop {
            let mut msgs = Vec::new();
            if let Some(sys) = &hf.opts.system {
                msgs.push(("system".to_string(), sys.clone()));
            }
            msgs.extend(hs.history[skip..].iter().cloned());
            msgs.push(("user".to_string(), user_turn.clone()));
            let mut ids = hf.tok.encode(&hf.tok.render(&msgs)?)?;
            if ids.len() + max_new <= limit || skip >= hs.history.len() {
                let keep = max_ctx.saturating_sub(max_new).max(1);
                if ids.len() > keep {
                    ids.drain(..ids.len() - keep);
                }
                break ids;
            }
            limit = max_ctx * 3 / 4;
            skip += 2;
        };
        hs.history.drain(..skip.min(hs.history.len()));
        let lcp = hs
            .state
            .tokens
            .iter()
            .zip(&ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(ids.len() - 1);
        hs.state.truncate(lcp);
        let t_prefill = Instant::now();
        let mut logits = hf.model.feed(&mut hs.state, &ids[lcp..]);
        let prefill_ms = t_prefill.elapsed().as_millis();
        let t_gen = Instant::now();
        let mut out = Vec::new();
        for _ in 0..max_new {
            let tail = hs.state.tokens.len().saturating_sub(64);
            let t = sample(
                &mut logits,
                &hs.state.tokens[tail..],
                &hf.opts.sampling,
                &mut hs.rng,
            );
            if hf.tok.stop.contains(&t) || hs.state.pos() >= max_ctx {
                break;
            }
            out.push(t);
            logits = hf.model.feed(&mut hs.state, &[t]);
        }
        let gen_s = t_gen.elapsed().as_secs_f32();
        tracing::info!(
            "HF: контекст {} (з кешу {lcp}), prefill {} ток. за {prefill_ms} мс, генерація {} ток. ({:.1} ток/с)",
            hs.state.pos(),
            ids.len() - lcp,
            out.len(),
            out.len() as f32 / gen_s.max(1e-3)
        );
        let reply = hf.tok.decode(&out).trim().to_string();
        // В історію йде саме повідомлення: факти пам'яті й результати пошуку потрібні лише
        // для поточної відповіді, а інакше вони накопичувалися б у контексті з кожною реплікою.
        hs.history.push(("user".into(), message.to_string()));
        hs.history.push(("assistant".into(), reply.clone()));
        let (state_bytes, context_tokens) = (hs.state.bytes(), hs.state.pos());
        self.evict_idle_kv(&user);
        let sess = self.session(&user);

        let memory_writes = extract_facts(message)
            .into_iter()
            .map(|(k, t, multi)| MemoryWrite {
                outcome: sess.memory.write(&k, &t, multi),
                fact: t,
            })
            .collect();
        sess.memory.save(&path)?;
        let ts_ms = now_ms();
        let turn_id = format!("{ts_ms}-{context_tokens}");
        log.append(
            base_user(&user),
            &Turn {
                id: turn_id.clone(),
                ts: ts_ms,
                user: message.to_string(),
                assistant: reply.clone(),
                memory: mem_texts,
                rating: None,
                correction: None,
            },
        )?;
        Ok(ChatReply {
            turn_id,
            adapter: None,
            reply,
            route: r,
            reasoning_mode: complex,
            recalled,
            memory_writes,
            web: web_result,
            stats: TurnStats {
                speculative: false,
                generated_tokens: out.len(),
                verify_passes: out.len(),
                draft_acceptance: 0.0,
                tokens_per_target_pass: 1.0,
                early_exits: 0,
                experts_used: vec![],
                state_bytes,
                context_tokens,
                millis: started.elapsed().as_millis(),
            },
        })
    }

    /// Звільняє KV-кеш HF-моделі в чатах, з якими давно не працювали: гарячими лишаються
    /// [`HOT_CHATS`] найсвіжіших (зокрема `current`). Історія діалогу зберігається.
    fn evict_idle_kv(&mut self, current: &str) {
        let mut hot: Vec<(&String, Instant)> = self
            .users
            .iter()
            .filter(|(k, s)| {
                k.as_str() != current
                    && (s.hf.as_ref().is_some_and(|h| h.state.pos() > 0) || s.agent_state.is_some())
            })
            .map(|(k, s)| (k, s.kv_used))
            .collect();
        hot.sort_by(|a, b| b.1.cmp(&a.1));
        let cold: Vec<String> = hot
            .into_iter()
            .skip(HOT_CHATS.saturating_sub(1))
            .map(|(k, _)| k.clone())
            .collect();
        let Some(hf) = &self.hf else { return };
        for k in cold {
            if let Some(s) = self.users.get_mut(&k) {
                if let Some(h) = &mut s.hf {
                    h.state = hf.model.new_state();
                }
                // Незавершене завдання агента тримає свій кеш, доки чекає підтвердження.
                if s.agent_run.is_none() {
                    s.agent_state = None;
                }
            }
        }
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
        sess.hf = None;
        sess.agent_state = None;
        sess.agent_run = None;
        sess.memory.save(&path)?;
        Ok(rep)
    }

    pub fn facts(&mut self, user_id: &str) -> Vec<Fact> {
        let user = sanitize_user(user_id);
        self.session(&user).memory.facts.clone()
    }

    pub fn clear_memory(&mut self, user_id: &str) -> anyhow::Result<()> {
        let key = sanitize_user(user_id);
        let user = base_user(&key).to_string();
        let path = self.memory_path(&user);
        // Пам'ять спільна, тож скидаються всі чати користувача.
        self.users.retain(|k, _| base_user(k) != user);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        self.sessions.clear(&user)?;
        Ok(())
    }

    // ------------------------------------------------------------ агент

    /// Проєкт коду для чату: свій workspace чату або глобальний --agent-workspace.
    fn code_for(&mut self, user: &str) -> Option<crate::agent::code::CodeConfig> {
        let global = self.cfg.agent.code.clone();
        self.session(user).workspace.clone().or(global)
    }

    /// Задає (або прибирає, None) проєкт коду для чату. Перевірку шляху робить викликач.
    pub fn set_workspace(&mut self, user_id: &str, code: Option<crate::agent::code::CodeConfig>) {
        let user = sanitize_user(user_id);
        let sess = self.session(&user);
        let changed = match (&sess.workspace, &code) {
            (Some(a), Some(b)) => a.root != b.root,
            (None, None) => false,
            _ => true,
        };
        if changed {
            // Новий проєкт — новий системний промпт агента.
            sess.agent_state = None;
            sess.agent_run = None;
        }
        sess.workspace = code;
    }

    /// Поточний workspace чату (None — глобальний або вимкнено).
    pub fn workspace(&mut self, user_id: &str) -> Option<PathBuf> {
        let user = sanitize_user(user_id);
        self.code_for(&user).map(|c| c.root)
    }

    fn agent_dir(&self, user: &str) -> PathBuf {
        self.cfg.agent.dir.join(base_user(user))
    }

    /// Байти токенів HF-моделі (рахуються один раз).
    fn agent_vocab(&mut self, hf: &HfBundle) -> Arc<Vec<Vec<u8>>> {
        self.agent_vocab
            .get_or_insert_with(|| Arc::new(hf.tok.token_bytes(hf.model.cfg.vocab)))
            .clone()
    }

    /// Нове завдання агенту: цикл ReAct з інструментами до відповіді, ліміту або
    /// небезпечної дії, яка чекає підтвердження (тоді див. [`Engine::agent_confirm`]).
    pub fn agent(&mut self, user_id: &str, task: &str) -> anyhow::Result<AgentReply> {
        let hf = self.hf.clone().ok_or_else(|| {
            anyhow::anyhow!(
                "агент працює лише з готовою моделлю (--hf-model): невчена гібридна модель не вміє викликати інструменти"
            )
        })?;
        let user = sanitize_user(user_id);
        let now = chrono::Local::now();
        let tasks = TaskStore::load(&self.agent_dir(&user).join("tasks.json"));
        let due = tasks.due_soon(now.naive_local(), 24);
        let code = self.code_for(&user);
        let specs = tools::specs(self.web.is_some(), code.is_some());
        let sess = self.session(&user);
        let recalled = sess.memory.retrieve(task, 3);
        let mut context = String::new();
        if !recalled.is_empty() {
            context.push_str("Known facts about the user:\n");
            for f in &recalled {
                context.push_str(&format!("- {}\n", f.text));
            }
        }
        if !due.is_empty() {
            context.push_str(
                "User's tasks that are overdue or due within 24 hours (remind if relevant):\n",
            );
            for t in &due {
                context.push_str(&format!("- {}\n", t.line(now.naive_local())));
            }
        }
        if let Some(c) = &code {
            let name = c.root.file_name().unwrap_or_default().to_string_lossy();
            context.push_str(&format!(
                "Code project: {name}. All code tool paths are relative to its root. Allowed commands: {}.\n",
                c.allow.join(", ")
            ));
        }
        let plan = route(task).complexity == Complexity::Complex;
        let system = system_prompt(&specs, &now_line(now), &context, plan);
        let run = AgentRun::new(format!("{}-{}", now_ms(), user), system, task);
        self.run_agent(&hf, &user, run, None)
    }

    /// Рішення користувача щодо небезпечної дії: виконати чи ні, і продовжити завдання.
    pub fn agent_confirm(
        &mut self,
        user_id: &str,
        run_id: &str,
        approve: bool,
    ) -> anyhow::Result<AgentReply> {
        let hf = self
            .hf
            .clone()
            .ok_or_else(|| anyhow::anyhow!("агент працює лише з --hf-model"))?;
        let user = sanitize_user(user_id);
        let sess = self.session(&user);
        match &sess.agent_run {
            Some(r) if r.id == run_id && r.pending.is_some() => {}
            _ => {
                anyhow::bail!("завдання {run_id} не чекає підтвердження (можливо, сесію завершено)")
            }
        }
        let run = sess.agent_run.take().unwrap();
        self.run_agent(&hf, &user, run, Some(approve))
    }

    fn run_agent(
        &mut self,
        hf: &HfBundle,
        user: &str,
        mut run: AgentRun,
        decision: Option<bool>,
    ) -> anyhow::Result<AgentReply> {
        let started = Instant::now();
        let vocab = self.agent_vocab(hf);
        let web = self.web.clone();
        let mut acfg = self.cfg.agent.clone();
        acfg.code = self.code_for(user);
        let dir = self.agent_dir(user);
        let mem_path = self.memory_path(user);
        let log = self.sessions.clone();
        self.evict_idle_kv(user);
        let sess = self.session(user);
        sess.kv_used = Instant::now();
        let tokens_before = run.tokens;
        let status = {
            let mut env = ToolEnv {
                memory: &mut sess.memory,
                web: web.as_deref(),
                sandbox: dir.join("files"),
                tasks_path: dir.join("tasks.json"),
                now: chrono::Local::now(),
                code: acfg.code.as_ref(),
            };
            if let Some(approve) = decision {
                run.resolve_pending(&mut env, approve)?;
            }
            let state = sess.agent_state.get_or_insert_with(|| hf.model.new_state());
            let mut llm = HfLlm {
                model: &hf.model,
                tok: &hf.tok,
                state,
                rng: &mut sess.agent_rng,
                vocab: &vocab,
                sampling: acfg.sampling.clone(),
                max_tokens: acfg.limits.max_step_tokens,
            };
            run.drive(&mut llm, &mut env, &acfg.limits)
        };
        sess.memory.save(&mem_path)?;
        let answer = run.answer(status);
        let pending = run.pending_action();
        let steps = run.steps.clone();
        let tokens = run.tokens - tokens_before;
        tracing::info!(
            "агент {user}: {:?}, кроків {}, токенів {tokens}, {} мс",
            status,
            steps.len(),
            started.elapsed().as_millis()
        );
        let mut turn_id = None;
        if status == AgentStatus::NeedsConfirmation {
            sess.agent_run = Some(run.clone());
        } else {
            let ts_ms = now_ms();
            let id = format!("{ts_ms}-agent");
            log.append(
                base_user(user),
                &Turn {
                    id: id.clone(),
                    ts: ts_ms,
                    user: run.task.clone(),
                    assistant: answer.clone(),
                    memory: vec![],
                    rating: None,
                    correction: None,
                },
            )?;
            turn_id = Some(id);
        }
        let reminders = TaskStore::load(&dir.join("tasks.json"))
            .due_soon(chrono::Local::now().naive_local(), 24);
        Ok(AgentReply {
            run_id: run.id.clone(),
            turn_id,
            status,
            answer,
            steps,
            pending,
            reminders,
            generated_tokens: tokens,
            millis: started.elapsed().as_millis(),
        })
    }

    /// Прямий виклик інструмента користувачем (без моделі): його власна дія, тож підтвердження не потрібне.
    pub fn agent_tool(
        &mut self,
        user_id: &str,
        tool: &str,
        args: &serde_json::Value,
    ) -> anyhow::Result<String> {
        let user = sanitize_user(user_id);
        let web = self.web.clone();
        let code = self.code_for(&user);
        let dir = self.agent_dir(&user);
        let mem_path = self.memory_path(&user);
        let sess = self.session(&user);
        let mut env = ToolEnv {
            memory: &mut sess.memory,
            web: web.as_deref(),
            sandbox: dir.join("files"),
            tasks_path: dir.join("tasks.json"),
            now: chrono::Local::now(),
            code: code.as_ref(),
        };
        let out = match run_tool(&mut env, tool, args, true)? {
            ToolOutcome::Done(s) => s,
            ToolOutcome::NeedsConfirm(d) => d,
        };
        sess.memory.save(&mem_path)?;
        Ok(out)
    }

    pub fn tasks(&self, user_id: &str) -> TasksInfo {
        let user = sanitize_user(user_id);
        let store = TaskStore::load(&self.agent_dir(&user).join("tasks.json"));
        let now = chrono::Local::now().naive_local();
        let mut done: Vec<Task> = store.tasks.iter().filter(|t| t.done).cloned().collect();
        done.reverse();
        done.truncate(20);
        TasksInfo {
            open: store.open_sorted(),
            done,
            reminders: store.due_soon(now, 24),
            now: now.format(crate::agent::tasks::DUE_FMT).to_string(),
        }
    }
}
