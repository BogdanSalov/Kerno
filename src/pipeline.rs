//! Повний цикл обробки запиту:
//! 1. роутер складності → 2. retrieval із пам'яті → 3. гібридне ядро + speculative decoding
//! → 4. (для складних) режим міркування → 5. запис нових фактів, консолідація в кінці сесії.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;

use crate::memory::{embed_text, extract_facts, ConsolidationReport, Fact, MemoryStore, Recalled, WriteOutcome};
use crate::model::{Config, Model, State};
use crate::quant::Precision;
use crate::router::{route, Complexity, Route};
use crate::speculative::speculative_generate;
use crate::checkpoint;
use crate::tokenizer::Tokenizer;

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
}

#[derive(Clone, Debug, Serialize)]
pub struct TurnStats {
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
    pub reply: String,
    pub route: Route,
    pub reasoning_mode: bool,
    pub recalled: Vec<Recalled>,
    pub memory_writes: Vec<MemoryWrite>,
    pub stats: TurnStats,
}

struct UserSession {
    memory: MemoryStore,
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

fn sanitize_user(id: &str) -> String {
    let s: String = id.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').take(64).collect();
    if s.is_empty() { "default".into() } else { s }
}

impl Engine {
    pub fn new(cfg: EngineConfig) -> anyhow::Result<Self> {
        let (f32_target, tokenizer, trained) = match &cfg.checkpoint {
            Some(dir) => {
                let model = checkpoint::load_model(dir)?;
                let tok_path = dir.join(checkpoint::TOKENIZER_FILE);
                let tok = if tok_path.exists() { Tokenizer::from_file(&tok_path)? } else { Tokenizer::Bytes };
                anyhow::ensure!(
                    tok.vocab_size() <= model.cfg.vocab,
                    "словник токенізатора ({}) більший за vocab моделі ({})",
                    tok.vocab_size(),
                    model.cfg.vocab
                );
                (model, tok, true)
            }
            None => {
                let tok = Tokenizer::Bytes;
                (Model::new(Config::target(tok.vocab_size(), MEM_DIM), cfg.seed), tok, false)
            }
        };
        let target_f32_bytes = f32_target.weight_bytes();
        let draft = match (&cfg.draft_checkpoint, cfg.draft) {
            (Some(dir), _) => {
                let d = checkpoint::load_model(dir)?;
                anyhow::ensure!(
                    d.cfg.vocab == f32_target.cfg.vocab && d.cfg.mem_dim == f32_target.cfg.mem_dim,
                    "draft-модель має інший vocab або mem_dim, ніж основна"
                );
                d
            }
            (None, DraftKind::Small) => {
                Model::new(Config::draft(f32_target.cfg.vocab, f32_target.cfg.mem_dim), cfg.seed + 1)
            }
            (None, DraftKind::Int4) => {
                let mut d = f32_target.quantized(Precision::Int4);
                d.cfg.name = "draft (int4 копія target)".into();
                d
            }
        };
        let target = f32_target.quantized(cfg.target_precision);
        Ok(Engine {
            cfg,
            target: Arc::new(target),
            draft: Arc::new(draft),
            target_f32_bytes,
            tokenizer: Arc::new(tokenizer),
            trained,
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

    fn session(&mut self, user: &str) -> &mut UserSession {
        if !self.users.contains_key(user) {
            let memory = MemoryStore::load_or_new(&self.memory_path(user), self.target.cfg.mem_dim);
            let s = UserSession { memory, ts: self.target.new_state(), ds: self.draft.new_state(), pending: None };
            self.users.insert(user.to_string(), s);
        }
        self.users.get_mut(user).unwrap()
    }

    pub fn chat(&mut self, user_id: &str, message: &str) -> anyhow::Result<ChatReply> {
        let user = sanitize_user(user_id);
        let started = Instant::now();
        let cfg = self.cfg.clone();
        let path = self.memory_path(&user);
        // Позичаємо моделі окремо від сесії.
        let target_arc = Arc::clone(&self.target);
        let draft_arc = Arc::clone(&self.draft);
        let (target, draft) = (&*target_arc, &*draft_arc);
        let tok = Arc::clone(&self.tokenizer);
        let sp = tok.specials();
        let mem_dim = target.cfg.mem_dim;
        let user_ids = tok.encode(message);
        let sess = self.session(&user);

        // 1. Роутер складності.
        let r = route(message);
        let complex = r.complexity == Complexity::Complex;

        // 2. Retrieval: факти → memory tokens для cross-attention.
        let recalled = sess.memory.retrieve(message, cfg.recall_k);
        let embs: Vec<Vec<f32>> = recalled.iter().map(|f| embed_text(&f.text, mem_dim)).collect();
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
        for &t in ctx {
            target.step(&mut sess.ts, t, false, &mut tstats);
            draft.step(&mut sess.ds, t, false, &mut dstats);
        }
        let prefill_exits = tstats.early_exits;

        // 4. Генерація: speculative decoding; early exit лише для простих запитів.
        let max_new = if complex { cfg.max_new_complex } else { cfg.max_new_simple };
        let res = speculative_generate(
            target, draft, &mut sess.ts, &mut sess.ds, last[0], max_new, cfg.spec_k, !complex, sp.eos, &mut tstats, &mut dstats,
        );
        // Останній токен (зокрема <eos>) ще не поданий у стан: подамо його на початку наступної репліки.
        sess.pending = res.tokens.last().copied();
        let end = res.tokens.iter().position(|&t| t == sp.eos).unwrap_or(res.tokens.len());
        let reply: String = tok.decode(&res.tokens[..end]).chars().filter(|c| *c != '\u{FFFD}' && (!c.is_control() || *c == '\n')).collect();

        // 5. Запис нових фактів у пам'ять і збереження на диск.
        let memory_writes = extract_facts(message)
            .into_iter()
            .map(|(k, t, multi)| MemoryWrite { outcome: sess.memory.write(&k, &t, multi), fact: t })
            .collect();
        sess.memory.save(&path)?;

        let experts_used = tstats.expert_counts.iter().map(|l| l.iter().filter(|&&c| c > 0).count()).collect();
        Ok(ChatReply {
            reply,
            route: r,
            reasoning_mode: complex,
            recalled,
            memory_writes,
            stats: TurnStats {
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
        let (ts, ds) = (self.target.new_state(), self.draft.new_state());
        let sess = self.session(&user);
        let rep = sess.memory.consolidate();
        sess.ts = ts;
        sess.ds = ds;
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
        Ok(())
    }
}
