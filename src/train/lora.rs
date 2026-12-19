//! Онлайн-донавчання LoRA за сесіями.
//!
//! Після сесії (або за розкладом) з журналу діалогів користувача відбираються якісні
//! приклади ([`crate::sessions::select_training_pairs`]), і на них донавчається маленький
//! LoRA-адаптер. Основні ваги не змінюються.
//!
//! Захист від псування моделі:
//! - фільтр якості (👍/👎, виправлення, перевірка тексту, дублікати);
//! - контрольний набір загальних діалогів: якщо втрати на ньому зросли більше ніж на
//!   `max_control_increase` (catastrophic forgetting), адаптер відхиляється;
//! - адаптер приймається, лише якщо втрати на даних сесії зменшились;
//! - кожна версія зберігається окремо, і будь-яку можна відкотити ([`crate::adapters::AdapterStore::rollback`]).

use std::path::PathBuf;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarMap};
use rand::rngs::StdRng;
use rand::SeedableRng;

use super::data::{Batch, Dialog, SftDataset};
use super::model::{HybridLm, LoraCfg};
use super::trainer::masked_ce;
use crate::adapters::{AdapterMeta, AdapterStore};
use crate::checkpoint::{self, TOKENIZER_FILE, WEIGHTS_FILE};
use crate::sessions::{now_ms, select_training_pairs, SessionLog};
use crate::tokenizer::Tokenizer;

#[derive(Clone, Debug)]
pub struct LoraJob {
    /// Чекпойнт базової моделі (config.json, model.safetensors, tokenizer.json).
    pub base: PathBuf,
    pub user: String,
    pub sessions_dir: PathBuf,
    pub adapters_dir: PathBuf,
    /// Контрольний набір діалогів (JSONL у форматі SFT).
    pub control: Option<PathBuf>,
    pub lora: LoraCfg,
    pub steps: usize,
    pub lr: f64,
    pub batch: usize,
    pub seq_len: usize,
    /// Допустиме відносне зростання втрат на контрольному наборі (0.02 = 2%).
    pub max_control_increase: f32,
    pub include_unrated: bool,
    pub min_examples: usize,
    pub max_memory: usize,
    pub cuda: bool,
    pub seed: u64,
}

impl LoraJob {
    pub fn defaults(
        base: PathBuf,
        user: String,
        sessions_dir: PathBuf,
        adapters_dir: PathBuf,
    ) -> Self {
        LoraJob {
            base,
            user,
            sessions_dir,
            adapters_dir,
            control: None,
            lora: LoraCfg {
                rank: 8,
                alpha: 16.0,
                targets: vec!["attn".into(), "cross".into(), "ssm".into()],
            },
            steps: 100,
            lr: 1e-3,
            batch: 8,
            seq_len: 256,
            max_control_increase: 0.02,
            include_unrated: false,
            min_examples: 4,
            max_memory: 4,
            cuda: false,
            seed: 0,
        }
    }
}

#[derive(Debug)]
pub enum LoraOutcome {
    /// Замало якісних прикладів — навчання не запускалось.
    Skipped {
        reason: String,
    },
    Trained(AdapterMeta),
}

fn eval_loss(model: &HybridLm, batches: &[Batch]) -> Result<f32> {
    let mut total = 0f32;
    for b in batches {
        let o = model.forward(&b.input, b.memory.as_ref())?;
        total += masked_ce(&o.logits, &b.target, b.mask.as_ref())?.to_scalar::<f32>()?;
    }
    Ok(total / batches.len().max(1) as f32)
}

pub fn train_session_adapter(job: &LoraJob) -> Result<LoraOutcome> {
    let store = AdapterStore {
        root: job.adapters_dir.clone(),
    };
    let log = SessionLog {
        dir: job.sessions_dir.clone(),
    };
    let mut state = store.state(&job.user);
    let turns = log.load(&job.user);
    let (pairs, filter) =
        select_training_pairs(&turns, state.trained_until_ms, job.include_unrated);
    let newest = turns
        .iter()
        .map(|t| t.ts)
        .max()
        .unwrap_or(state.trained_until_ms);
    if pairs.len() < job.min_examples {
        return Ok(LoraOutcome::Skipped {
            reason: format!(
                "якісних прикладів {} з {} (потрібно щонайменше {}); 👎 без виправлення: {}, без оцінки: {}, сміття: {}",
                pairs.len(),
                filter.total,
                job.min_examples,
                filter.skipped_negative,
                filter.skipped_unrated,
                filter.skipped_quality
            ),
        });
    }

    let dev = if job.cuda {
        Device::new_cuda(0)?
    } else {
        Device::Cpu
    };
    let cfg = checkpoint::load_config(&job.base)?;
    let tok = Tokenizer::from_file(&job.base.join(TOKENIZER_FILE))
        .context("для LoRA потрібен tokenizer.json у чекпойнті")?;
    let mut base_map = VarMap::new();
    let mut lora_map = VarMap::new();
    let model = HybridLm::with_lora(&cfg, &base_map, &lora_map, &job.lora, DType::F32, &dev)?;
    base_map.load(job.base.join(WEIGHTS_FILE))?;
    // Продовжуємо з активного адаптера, якщо він з тими самими налаштуваннями.
    let prev = store.active_meta(&job.user);
    if let Some(p) = &prev {
        if p.lora == job.lora {
            lora_map.load(store.weights_path(&job.user, p.version))?;
        }
    }

    let dialogs: Vec<Dialog> = pairs
        .iter()
        .map(|p| Dialog::single(&p.user, &p.target, p.memory.clone()))
        .collect();
    let session = SftDataset::from_dialogs(&dialogs, &tok, cfg.mem_dim, job.max_memory)?;
    let session_eval = session.eval_batches(session.len(), job.batch, job.seq_len, &dev)?;
    let control_eval = match &job.control {
        Some(p) => {
            let c = SftDataset::load(p, &tok, cfg.mem_dim, job.max_memory)?;
            Some(c.eval_batches(c.len(), job.batch, job.seq_len, &dev)?)
        }
        None => None,
    };

    let session_before = eval_loss(&model, &session_eval)?;
    let control_before = control_eval
        .as_ref()
        .map(|c| eval_loss(&model, c))
        .transpose()?;

    let vars = lora_map.all_vars();
    let mut opt = AdamW::new(
        vars,
        ParamsAdamW {
            lr: job.lr,
            weight_decay: 0.0,
            ..Default::default()
        },
    )?;
    let mut rng = StdRng::seed_from_u64(job.seed);
    for _ in 0..job.steps {
        let b = session.sample(&mut rng, job.batch, job.seq_len, &dev)?;
        let o = model.forward(&b.input, b.memory.as_ref())?;
        let loss = masked_ce(&o.logits, &b.target, b.mask.as_ref())?;
        opt.backward_step(&loss)?;
    }

    let session_after = eval_loss(&model, &session_eval)?;
    let control_after = control_eval
        .as_ref()
        .map(|c| eval_loss(&model, c))
        .transpose()?;

    let (accepted, reason) = match (control_before, control_after) {
        _ if !(session_after < session_before) => (
            false,
            format!("втрати на сесії не зменшились ({session_before:.4} → {session_after:.4})"),
        ),
        (Some(b), Some(a)) if a > b * (1.0 + job.max_control_increase) => (
            false,
            format!(
                "модель почала забувати загальне: контроль {b:.4} → {a:.4} (> +{:.0}%)",
                job.max_control_increase * 100.0
            ),
        ),
        (Some(b), Some(a)) => (
            true,
            format!("сесія {session_before:.4} → {session_after:.4}, контроль {b:.4} → {a:.4}"),
        ),
        _ => (
            true,
            format!("сесія {session_before:.4} → {session_after:.4} (контрольного набору немає)"),
        ),
    };

    let version = store.next_version(&job.user);
    std::fs::create_dir_all(store.user_dir(&job.user))?;
    lora_map.save(store.weights_path(&job.user, version))?;
    let meta = AdapterMeta {
        version,
        created_ms: now_ms(),
        lora: job.lora.clone(),
        steps: job.steps,
        filter,
        session_loss_before: session_before,
        session_loss_after: session_after,
        control_loss_before: control_before,
        control_loss_after: control_after,
        accepted,
        reason,
    };
    store.save_meta(&job.user, &meta)?;
    if accepted {
        state.active = Some(version);
    }
    state.trained_until_ms = newest;
    store.save_state(&job.user, &state)?;
    Ok(LoraOutcome::Trained(meta))
}
