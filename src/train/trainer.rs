//! Кроки 3–4: цикл навчання.
//!
//! - претрейн: передбачення наступного токена (CE) + early-exit голова + aux-loss MoE;
//! - дистиляція: до CE додається KL до розподілу моделі-вчителя (інший чекпойнт Kerno з тим
//!   самим токенізатором) — так з великої моделі вчиться менша, а draft вчиться з target;
//! - SFT: той самий цикл, але втрати лише на відповідях асистента і з фактами пам'яті.
//!
//! Оптимізатор AdamW, warmup + cosine decay, обрізання норми градієнта, регулярні
//! валідація і збереження чекпойнтів (safetensors + config.json + tokenizer.json).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::ops::{log_softmax, softmax_last_dim};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarMap};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};

use super::data::{Batch, SftDataset, TokenDataset};
use super::model::HybridLm;
use crate::checkpoint::{self, CONFIG_FILE, TOKENIZER_FILE, WEIGHTS_FILE};
use crate::model::Config;
use crate::tokenizer::Tokenizer;

#[derive(Clone, Debug)]
pub struct Hyper {
    pub steps: usize,
    pub batch: usize,
    pub seq_len: usize,
    pub lr: f64,
    pub min_lr: f64,
    pub warmup: usize,
    pub weight_decay: f64,
    pub grad_clip: f32,
    pub aux_weight: f64,
    pub exit_weight: f64,
    pub log_every: usize,
    pub eval_every: usize,
    pub eval_batches: usize,
    pub save_every: usize,
    pub seed: u64,
    pub resume: bool,
    /// Дублювати хід навчання рядками `@progress {json}` у stderr (для kerno-trainer).
    pub progress_json: bool,
}

/// Файл у теці `--out`: коли він з'являється, навчання зберігає чекпойнт і зупиняється
/// (так kerno-trainer зупиняє навчання, не перериваючи запис ваг).
pub const STOP_FILE: &str = "STOP";

/// Префікс машинних рядків прогресу.
pub const PROGRESS_PREFIX: &str = "@progress ";

fn progress(h: &Hyper, v: serde_json::Value) {
    if h.progress_json {
        eprintln!("{PROGRESS_PREFIX}{v}");
    }
}

pub struct Distill {
    pub teacher: PathBuf,
    /// Частка KL у втратах: loss = (1-α)·CE + α·KL.
    pub alpha: f64,
    pub temperature: f64,
}

#[derive(Serialize, Deserialize, Default)]
struct TrainState {
    step: usize,
    best_val: Option<f32>,
    stage: String,
}

pub fn device(cuda: bool) -> Result<Device> {
    Ok(if cuda {
        Device::new_cuda(0)?
    } else {
        Device::Cpu
    })
}

fn lr_at(h: &Hyper, step: usize) -> f64 {
    if step < h.warmup {
        return h.lr * (step + 1) as f64 / h.warmup as f64;
    }
    let p = (step - h.warmup) as f64 / (h.steps.saturating_sub(h.warmup)).max(1) as f64;
    h.min_lr + 0.5 * (h.lr - h.min_lr) * (1.0 + (std::f64::consts::PI * p.min(1.0)).cos())
}

/// Середня CE з маскою (без маски — по всіх позиціях).
pub fn masked_ce(logits: &Tensor, target: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let (b, t, v) = logits.dims3()?;
    let lp = log_softmax(
        &logits.reshape((b * t, v))?.to_dtype(DType::F32)?,
        D::Minus1,
    )?;
    let nll = lp
        .gather(&target.reshape((b * t, 1))?, 1)?
        .squeeze(1)?
        .neg()?;
    Ok(match mask {
        Some(m) => {
            let m = m.reshape(b * t)?;
            ((nll * &m)?.sum_all()? / (m.sum_all()?.to_scalar::<f32>()?.max(1.0) as f64))?
        }
        None => nll.mean_all()?,
    })
}

/// KL(teacher ‖ student) з температурою, помножена на T² (Hinton et al.).
fn kd_loss(student: &Tensor, teacher: &Tensor, temp: f64) -> Result<Tensor> {
    let (b, t, v) = student.dims3()?;
    let s = log_softmax(
        &(student.reshape((b * t, v))?.to_dtype(DType::F32)? / temp)?,
        D::Minus1,
    )?;
    let tl = (teacher.reshape((b * t, v))?.to_dtype(DType::F32)? / temp)?;
    let tp = softmax_last_dim(&tl)?;
    let tlog = log_softmax(&tl, D::Minus1)?;
    Ok(((tp * (tlog - s)?)?.sum(D::Minus1)?.mean_all()? * (temp * temp))?)
}

fn copy_tokenizer(tokenizer: &Path, out: &Path) -> Result<()> {
    if tokenizer.exists() {
        std::fs::copy(tokenizer, out.join(TOKENIZER_FILE))?;
    }
    Ok(())
}

fn save(varmap: &VarMap, cfg: &Config, dir: &Path, state: &TrainState) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    // Спершу у тимчасовий файл, щоб перерване збереження не зіпсувало чекпойнт.
    let tmp = dir.join("model.safetensors.tmp");
    varmap.save(&tmp)?;
    std::fs::rename(&tmp, dir.join(WEIGHTS_FILE))?;
    std::fs::write(dir.join(CONFIG_FILE), serde_json::to_string_pretty(cfg)?)?;
    std::fs::write(
        dir.join("train_state.json"),
        serde_json::to_string_pretty(state)?,
    )?;
    Ok(())
}

fn load_frozen(dir: &Path, dtype: DType, dev: &Device) -> Result<HybridLm> {
    let cfg = checkpoint::load_config(dir)?;
    let mut vm = VarMap::new();
    let m = HybridLm::new(&cfg, &vm, dtype, dev)?;
    vm.load(dir.join(WEIGHTS_FILE))
        .with_context(|| format!("вчитель {}", dir.display()))?;
    Ok(m)
}

enum Data {
    Pretrain {
        train: TokenDataset,
        val: Option<TokenDataset>,
    },
    Sft {
        train: SftDataset,
        val: Option<SftDataset>,
    },
}

impl Data {
    fn sample(&self, rng: &mut StdRng, h: &Hyper, dev: &Device) -> Result<Batch> {
        Ok(match self {
            Data::Pretrain { train, .. } => train.sample(rng, h.batch, h.seq_len, dev)?,
            Data::Sft { train, .. } => train.sample(rng, h.batch, h.seq_len, dev)?,
        })
    }
    fn eval(&self, h: &Hyper, dev: &Device) -> Result<Vec<Batch>> {
        Ok(match self {
            Data::Pretrain { val: Some(v), .. } => {
                v.eval_batches(h.eval_batches, h.batch, h.seq_len, dev)?
            }
            Data::Sft { val: Some(v), .. } => v.eval_batches(v.len(), h.batch, h.seq_len, dev)?,
            _ => Vec::new(),
        })
    }
}

pub struct Job {
    pub stage: &'static str,
    pub cfg: Config,
    pub out: PathBuf,
    pub tokenizer: PathBuf,
    /// Чекпойнт, з якого стартувати (для SFT — результат претрейну).
    pub init: Option<PathBuf>,
    pub distill: Option<Distill>,
    pub dtype: DType,
    pub device: Device,
}

fn run(job: Job, data: Data, h: Hyper) -> Result<()> {
    let Job {
        stage,
        cfg,
        out,
        tokenizer,
        init,
        distill,
        dtype,
        device: dev,
    } = job;
    std::fs::create_dir_all(&out)?;
    let stop_file = out.join(STOP_FILE);
    let _ = std::fs::remove_file(&stop_file);
    copy_tokenizer(&tokenizer, &out)?;

    let mut varmap = VarMap::new();
    let model = HybridLm::new(&cfg, &varmap, dtype, &dev)?;
    let mut state = TrainState {
        stage: stage.into(),
        ..Default::default()
    };
    let resume_path = out.join(WEIGHTS_FILE);
    if h.resume && resume_path.exists() {
        varmap.load(&resume_path)?;
        if let Ok(s) = std::fs::read_to_string(out.join("train_state.json")) {
            if let Ok(prev) = serde_json::from_str::<TrainState>(&s) {
                if prev.stage == stage {
                    state = prev;
                }
            }
        }
        eprintln!(
            "продовжую з {} (крок {})",
            resume_path.display(),
            state.step
        );
    } else if let Some(init) = &init {
        varmap
            .load(init.join(WEIGHTS_FILE))
            .with_context(|| format!("початкові ваги {}", init.display()))?;
        eprintln!("стартові ваги: {}", init.display());
    }

    let teacher = match &distill {
        Some(d) => {
            let t = load_frozen(&d.teacher, dtype, &dev)?;
            anyhow::ensure!(
                t.cfg.vocab == cfg.vocab,
                "у вчителя інший vocab ({} ≠ {})",
                t.cfg.vocab,
                cfg.vocab
            );
            eprintln!(
                "дистиляція з {} (α = {}, T = {})",
                d.teacher.display(),
                d.alpha,
                d.temperature
            );
            Some(t)
        }
        None => None,
    };

    let vars = varmap.all_vars();
    let n_params: usize = vars.iter().map(|v| v.elem_count()).sum();
    eprintln!("[{stage}] параметрів: {n_params}, пристрій: {dev:?}, dtype: {dtype:?}");
    progress(
        &h,
        serde_json::json!({"event": "start", "stage": stage, "params": n_params, "step": state.step, "steps": h.steps, "best_val": state.best_val}),
    );
    let mut opt = AdamW::new(
        vars.clone(),
        ParamsAdamW {
            lr: h.lr,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: h.weight_decay,
        },
    )?;
    let mut rng = StdRng::seed_from_u64(h.seed.wrapping_add(state.step as u64));
    let eval_set = data.eval(&h, &dev)?;
    let mut timer = Instant::now();
    let mut tokens_since = 0usize;

    while state.step < h.steps {
        if stop_file.exists() {
            let _ = std::fs::remove_file(&stop_file);
            save(&varmap, &cfg, &out, &state)?;
            eprintln!(
                "[{stage}] зупинено на кроці {}, чекпойнт збережено: {}",
                state.step,
                out.display()
            );
            progress(
                &h,
                serde_json::json!({"event": "stopped", "step": state.step}),
            );
            return Ok(());
        }
        let step = state.step;
        let lr = lr_at(&h, step);
        opt.set_learning_rate(lr);
        let batch = data.sample(&mut rng, &h, &dev)?;
        let out_f = model.forward(&batch.input, batch.memory.as_ref())?;
        let ce = masked_ce(&out_f.logits, &batch.target, batch.mask.as_ref())?;
        let mut loss = ce.clone();
        if let Some(t) = &teacher {
            let tl = t
                .forward(&batch.input, batch.memory.as_ref())?
                .logits
                .detach();
            let kd = kd_loss(&out_f.logits, &tl, distill.as_ref().unwrap().temperature)?;
            let a = distill.as_ref().unwrap().alpha;
            loss = ((loss * (1.0 - a))? + (kd * a)?)?;
        }
        let mut exit_ce = None;
        if let Some(el) = &out_f.exit_logits {
            let e = masked_ce(el, &batch.target, batch.mask.as_ref())?;
            loss = (loss + (&e * h.exit_weight)?)?;
            exit_ce = Some(e);
        }
        loss = (loss + (out_f.aux_loss.to_dtype(DType::F32)? * h.aux_weight)?)?;

        let mut grads = loss.backward()?;
        // Обрізання глобальної норми градієнта.
        let mut sq = 0f32;
        for v in &vars {
            if let Some(g) = grads.get(v) {
                sq += g
                    .to_dtype(DType::F32)?
                    .sqr()?
                    .sum_all()?
                    .to_scalar::<f32>()?;
            }
        }
        let gnorm = sq.sqrt();
        if gnorm.is_finite() && gnorm > h.grad_clip {
            let s = (h.grad_clip / gnorm) as f64;
            for v in &vars {
                if let Some(g) = grads.get(v) {
                    let scaled = (g * s)?;
                    grads.insert(v, scaled);
                }
            }
        }
        if !gnorm.is_finite() {
            eprintln!("крок {step}: градієнт не скінченний, крок пропущено (спробуйте менший lr)");
        } else {
            opt.step(&grads)?;
        }
        state.step += 1;
        tokens_since += h.batch * h.seq_len;

        if state.step.is_multiple_of(h.log_every) {
            let el = timer.elapsed().as_secs_f64();
            let loss_v = loss.to_scalar::<f32>()?;
            let ce_v = ce.to_scalar::<f32>()?;
            let exit_v = exit_ce.as_ref().map(|e| e.to_scalar::<f32>()).transpose()?;
            let tok_s = tokens_since as f64 / el;
            eprintln!(
                "[{stage}] крок {:>6}/{} | loss {:.4} | ce {:.4}{} | lr {:.2e} | |g| {:.2} | {:.0} ток/с",
                state.step,
                h.steps,
                loss_v,
                ce_v,
                match exit_v {
                    Some(e) => format!(" | exit-ce {e:.4}"),
                    None => String::new(),
                },
                lr,
                gnorm,
                tok_s
            );
            progress(
                &h,
                serde_json::json!({"event": "step", "step": state.step, "steps": h.steps, "loss": loss_v, "ce": ce_v, "lr": lr, "tok_s": tok_s}),
            );
            timer = Instant::now();
            tokens_since = 0;
        }

        let last = state.step == h.steps;
        if !eval_set.is_empty() && (state.step.is_multiple_of(h.eval_every) || last) {
            let mut total = 0f32;
            for b in &eval_set {
                let o = model.forward(&b.input, b.memory.as_ref())?;
                total += masked_ce(&o.logits, &b.target, b.mask.as_ref())?.to_scalar::<f32>()?;
            }
            let val = total / eval_set.len() as f32;
            eprintln!(
                "[{stage}] валідація: loss {val:.4}, perplexity {:.2}",
                val.exp()
            );
            progress(
                &h,
                serde_json::json!({"event": "val", "step": state.step, "loss": val}),
            );
            if state.best_val.is_none_or(|b| val < b) {
                state.best_val = Some(val);
                save(&varmap, &cfg, &out.join("best"), &state)?;
                copy_tokenizer(&tokenizer, &out.join("best"))?;
            }
        }
        if state.step.is_multiple_of(h.save_every) || last {
            save(&varmap, &cfg, &out, &state)?;
            eprintln!("[{stage}] чекпойнт збережено: {}", out.display());
            progress(
                &h,
                serde_json::json!({"event": "saved", "step": state.step}),
            );
        }
    }
    progress(&h, serde_json::json!({"event": "done", "step": state.step}));
    Ok(())
}

pub fn pretrain(job: Job, train: &Path, val: Option<&Path>, h: Hyper) -> Result<()> {
    let train = TokenDataset::load(train)?;
    let val = val.map(TokenDataset::load).transpose()?;
    eprintln!(
        "претрейн: {} токенів у train, {} у val",
        train.tokens.len(),
        val.as_ref().map_or(0, |v| v.tokens.len())
    );
    run(job, Data::Pretrain { train, val }, h)
}

pub fn sft(job: Job, train: &Path, val: Option<&Path>, max_memory: usize, h: Hyper) -> Result<()> {
    let tok = Tokenizer::from_file(&job.tokenizer)?;
    let train = SftDataset::load(train, &tok, job.cfg.mem_dim, max_memory)?;
    let val = val
        .map(|p| SftDataset::load(p, &tok, job.cfg.mem_dim, max_memory))
        .transpose()?;
    eprintln!(
        "SFT: {} діалогів у train, {} у val",
        train.len(),
        val.as_ref().map_or(0, |v| v.len())
    );
    run(job, Data::Sft { train, val }, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_warmup_then_cosine() {
        let h = Hyper {
            steps: 100,
            batch: 1,
            seq_len: 1,
            lr: 1e-3,
            min_lr: 1e-4,
            warmup: 10,
            weight_decay: 0.0,
            grad_clip: 1.0,
            aux_weight: 0.0,
            exit_weight: 0.0,
            log_every: 1,
            eval_every: 1,
            eval_batches: 1,
            save_every: 1,
            seed: 0,
            resume: false,
            progress_json: false,
        };
        assert!(lr_at(&h, 0) < lr_at(&h, 9));
        assert!((lr_at(&h, 10) - 1e-3).abs() < 1e-9);
        assert!((lr_at(&h, 100) - 1e-4).abs() < 1e-9);
    }
}
