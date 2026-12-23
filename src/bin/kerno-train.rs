//! Навчання Kerno: BPE → підготовка корпусу → претрейн / дистиляція → SFT.
//!
//!   cargo run --release --features train --bin kerno-train -- --help
//!   (для GPU: --features cuda і прапорець --cuda)

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use candle_core::DType;
use clap::{Args, Parser, Subcommand, ValueEnum};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use kerno::checkpoint;
use kerno::model::Config;
use kerno::tensor::softmax;
use kerno::tokenizer::Tokenizer;
use kerno::train::{bpe, trainer};

#[derive(Parser)]
#[command(name = "kerno-train", about = "Навчання гібридної моделі Kerno")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Preset {
    /// Основна модель (12 шарів, d=64, 8 експертів)
    Target,
    /// Мала draft-модель (4 шари, d=32)
    Draft,
}

#[derive(Clone, Copy, ValueEnum)]
enum Dt {
    F32,
    Bf16,
    F16,
}

#[derive(Subcommand)]
enum Cmd {
    /// Крок 1а: навчити BPE-токенізатор на текстових файлах
    Tokenizer {
        /// Текстові файли корпусу
        #[arg(required = true)]
        files: Vec<PathBuf>,
        #[arg(long, default_value_t = 8000)]
        vocab_size: usize,
        #[arg(long, default_value_t = 2)]
        min_frequency: u64,
        #[arg(long, default_value = "runs/tokenizer.json")]
        out: PathBuf,
    },
    /// Крок 1б: токенізувати корпус у бінарні файли train/val
    Prepare {
        /// Файли .txt (документи розділені порожнім рядком) або .jsonl (поле "text")
        #[arg(required = true)]
        files: Vec<PathBuf>,
        #[arg(long, default_value = "runs/tokenizer.json")]
        tokenizer: PathBuf,
        #[arg(long, default_value = "runs/data/train.bin")]
        out_train: PathBuf,
        #[arg(long, default_value = "runs/data/val.bin")]
        out_val: PathBuf,
        #[arg(long, default_value_t = 0.01)]
        val_fraction: f64,
    },
    /// Записати конфіг архітектури, щоб відредагувати розміри перед навчанням
    InitConfig {
        #[arg(long, value_enum, default_value_t = Preset::Target)]
        preset: Preset,
        /// Пресет розміру замість --preset: tiny, small, draft, base, medium, large, xl-8b
        #[arg(long)]
        size: Option<String>,
        #[arg(long, default_value = "runs/tokenizer.json")]
        tokenizer: PathBuf,
        #[arg(long, default_value_t = 256)]
        mem_dim: usize,
        #[arg(long, default_value = "runs/config.json")]
        out: PathBuf,
    },
    /// Крок 3: претрейн (передбачення наступного токена), за бажання з дистиляцією
    Pretrain {
        #[command(flatten)]
        common: Common,
        #[arg(long, default_value = "runs/data/train.bin")]
        data: PathBuf,
        #[arg(long)]
        val: Option<PathBuf>,
        /// Чекпойнт моделі-вчителя (той самий токенізатор) — вмикає дистиляцію
        #[arg(long)]
        teacher: Option<PathBuf>,
        /// Частка KL до вчителя у втратах
        #[arg(long, default_value_t = 0.5)]
        kd_alpha: f64,
        /// Температура дистиляції
        #[arg(long, default_value_t = 2.0)]
        kd_temperature: f64,
    },
    /// Крок 4: SFT на діалогах (JSONL), стартуючи з результату претрейну
    Sft {
        #[command(flatten)]
        common: Common,
        /// Чекпойнт після претрейну
        #[arg(long)]
        init: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        val: Option<PathBuf>,
        /// Максимум фактів пам'яті на діалог
        #[arg(long, default_value_t = 4)]
        max_memory: usize,
    },
    /// Онлайн-донавчання: LoRA-адаптер на журналі діалогів користувача (з фільтром якості й контролем)
    Lora {
        /// Чекпойнт базової моделі
        #[arg(long)]
        base: PathBuf,
        #[arg(long, default_value = "default")]
        user: String,
        #[arg(long, default_value = "./data/sessions")]
        sessions_dir: PathBuf,
        #[arg(long, default_value = "./data/adapters")]
        adapters_dir: PathBuf,
        /// Контрольний набір діалогів (JSONL) — захист від забування
        #[arg(long)]
        control: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        rank: usize,
        #[arg(long, default_value_t = 16.0)]
        alpha: f64,
        /// Групи шарів через кому: attn, cross, ssm, expert, router, head, mem
        #[arg(long, default_value = "attn,cross,ssm")]
        targets: String,
        #[arg(long, default_value_t = 100)]
        steps: usize,
        #[arg(long, default_value_t = 1e-3)]
        lr: f64,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 256)]
        seq_len: usize,
        /// Допустиме відносне зростання втрат на контрольному наборі
        #[arg(long, default_value_t = 0.02)]
        max_control_increase: f32,
        /// Вчитися й на відповідях без оцінки
        #[arg(long)]
        include_unrated: bool,
        #[arg(long, default_value_t = 4)]
        min_examples: usize,
        #[arg(long)]
        cuda: bool,
    },
    /// Показати версії LoRA-адаптерів користувача
    LoraList {
        #[arg(long, default_value = "default")]
        user: String,
        #[arg(long, default_value = "./data/adapters")]
        adapters_dir: PathBuf,
    },
    /// Відкотити LoRA-адаптер: до вказаної версії, 0 — до базової моделі, без --to — до попередньої
    LoraRollback {
        #[arg(long, default_value = "default")]
        user: String,
        #[arg(long, default_value = "./data/adapters")]
        adapters_dir: PathBuf,
        #[arg(long)]
        to: Option<u32>,
    },
    /// Пресети розміру з кількістю параметрів (JSON) — для kerno-trainer
    Presets {
        /// Розмір словника токенізатора
        #[arg(long, default_value_t = 8000)]
        vocab: usize,
        #[arg(long, default_value_t = 256)]
        mem_dim: usize,
    },
    /// Згенерувати текст із чекпойнта (через серверну модель) — щоб перевірити навчання
    Sample {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        prompt: String,
        /// Обгорнути як репліку чату (<|user|> … <|assistant|>)
        #[arg(long)]
        chat: bool,
        #[arg(long, default_value_t = 200)]
        max_new: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
}

#[derive(Args)]
struct Common {
    /// Тека для чекпойнтів
    #[arg(long)]
    out: PathBuf,
    /// Конфіг архітектури (з init-config); без нього — пресет
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = Preset::Target)]
    preset: Preset,
    #[arg(long, default_value = "runs/tokenizer.json")]
    tokenizer: PathBuf,
    #[arg(long, default_value_t = 10_000)]
    steps: usize,
    #[arg(long, default_value_t = 16)]
    batch: usize,
    #[arg(long, default_value_t = 256)]
    seq_len: usize,
    #[arg(long, default_value_t = 1e-3)]
    lr: f64,
    #[arg(long, default_value_t = 1e-4)]
    min_lr: f64,
    #[arg(long, default_value_t = 500)]
    warmup: usize,
    #[arg(long, default_value_t = 0.1)]
    weight_decay: f64,
    #[arg(long, default_value_t = 1.0)]
    grad_clip: f32,
    /// Вага aux-loss балансування експертів MoE
    #[arg(long, default_value_t = 0.01)]
    aux_weight: f64,
    /// Вага втрат early-exit голови
    #[arg(long, default_value_t = 0.3)]
    exit_weight: f64,
    #[arg(long, default_value_t = 10)]
    log_every: usize,
    #[arg(long, default_value_t = 500)]
    eval_every: usize,
    #[arg(long, default_value_t = 20)]
    eval_batches: usize,
    #[arg(long, default_value_t = 1000)]
    save_every: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Продовжити з останнього чекпойнта в --out
    #[arg(long)]
    resume: bool,
    /// Навчати на GPU (потрібна збірка з --features cuda)
    #[arg(long)]
    cuda: bool,
    #[arg(long, value_enum, default_value_t = Dt::F32)]
    dtype: Dt,
    /// Дублювати хід навчання машинними рядками `@progress {json}` у stderr
    #[arg(long)]
    progress_json: bool,
}

fn preset_config(p: Preset, vocab: usize, mem_dim: usize) -> Config {
    match p {
        Preset::Target => Config::target(vocab, mem_dim),
        Preset::Draft => Config::draft(vocab, mem_dim),
    }
}

impl Common {
    fn hyper(&self) -> trainer::Hyper {
        trainer::Hyper {
            steps: self.steps,
            batch: self.batch,
            seq_len: self.seq_len,
            lr: self.lr,
            min_lr: self.min_lr,
            warmup: self.warmup,
            weight_decay: self.weight_decay,
            grad_clip: self.grad_clip,
            aux_weight: self.aux_weight,
            exit_weight: self.exit_weight,
            log_every: self.log_every.max(1),
            eval_every: self.eval_every.max(1),
            eval_batches: self.eval_batches.max(1),
            save_every: self.save_every.max(1),
            seed: self.seed,
            resume: self.resume,
            progress_json: self.progress_json,
        }
    }

    fn job(
        &self,
        stage: &'static str,
        cfg: Config,
        init: Option<PathBuf>,
        distill: Option<trainer::Distill>,
    ) -> Result<trainer::Job> {
        Ok(trainer::Job {
            stage,
            cfg,
            out: self.out.clone(),
            tokenizer: self.tokenizer.clone(),
            init,
            distill,
            dtype: match self.dtype {
                Dt::F32 => DType::F32,
                Dt::Bf16 => DType::BF16,
                Dt::F16 => DType::F16,
            },
            device: trainer::device(self.cuda)?,
        })
    }

    fn config(&self) -> Result<Config> {
        let tok = Tokenizer::from_file(&self.tokenizer)?;
        let cfg = match &self.config {
            Some(p) => serde_json::from_str(
                &std::fs::read_to_string(p).with_context(|| p.display().to_string())?,
            )?,
            None => preset_config(self.preset, tok.vocab_size(), 256),
        };
        check_vocab(&cfg, &tok)?;
        Ok(cfg)
    }
}

fn check_vocab(cfg: &Config, tok: &Tokenizer) -> Result<()> {
    anyhow::ensure!(
        cfg.vocab >= tok.vocab_size(),
        "vocab у конфігу ({}) менший за словник токенізатора ({})",
        cfg.vocab,
        tok.vocab_size()
    );
    Ok(())
}

fn sample(
    dir: &Path,
    prompt: &str,
    chat: bool,
    max_new: usize,
    temperature: f32,
    seed: u64,
) -> Result<()> {
    let model = checkpoint::load_model(dir)?;
    let tok_path = dir.join(checkpoint::TOKENIZER_FILE);
    let tok = if tok_path.exists() {
        Tokenizer::from_file(&tok_path)?
    } else {
        Tokenizer::Bytes
    };
    let sp = tok.specials();
    let mut ids = vec![sp.bos];
    if chat {
        ids.push(sp.user);
        ids.extend(tok.encode(prompt));
        ids.push(sp.assistant);
    } else {
        ids.extend(tok.encode(prompt));
    }
    let mut st = model.new_state();
    let mut stats = model.new_stats();
    let mut logits = Vec::new();
    for &t in &ids {
        logits = model.step(&mut st, t, false, &mut stats);
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::new();
    for _ in 0..max_new {
        let next = if temperature <= 0.0 {
            kerno::tensor::argmax(&logits) as u32
        } else {
            let scaled: Vec<f32> = logits.iter().map(|l| l / temperature).collect();
            let p = softmax(&scaled);
            let mut r: f32 = rng.random();
            let mut pick = p.len() - 1;
            for (i, pi) in p.iter().enumerate() {
                if r < *pi {
                    pick = i;
                    break;
                }
                r -= pi;
            }
            pick as u32
        };
        if next == sp.eos {
            break;
        }
        out.push(next);
        logits = model.step(&mut st, next, false, &mut stats);
    }
    println!("{}{}", if chat { "" } else { prompt }, tok.decode(&out));
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Tokenizer {
            files,
            vocab_size,
            min_frequency,
            out,
        } => {
            bpe::train_tokenizer(&files, vocab_size, min_frequency, &out)?;
            let tok = Tokenizer::from_file(&out)?;
            println!(
                "токенізатор збережено: {} (словник {})",
                out.display(),
                tok.vocab_size()
            );
        }
        Cmd::Prepare {
            files,
            tokenizer,
            out_train,
            out_val,
            val_fraction,
        } => {
            let tok = Tokenizer::from_file(&tokenizer)?;
            let s = bpe::prepare_corpus(&tok, &files, &out_train, &out_val, val_fraction)?;
            println!(
                "документів: {}, токенів train: {}, val: {} → {}, {}",
                s.docs,
                s.train_tokens,
                s.val_tokens,
                out_train.display(),
                out_val.display()
            );
        }
        Cmd::InitConfig {
            preset,
            size,
            tokenizer,
            mem_dim,
            out,
        } => {
            let tok = Tokenizer::from_file(&tokenizer)?;
            let cfg = match &size {
                Some(name) => {
                    Config::preset(name, tok.vocab_size(), mem_dim).with_context(|| {
                        format!(
                            "невідомий розмір «{name}», є: {}",
                            kerno::model::PRESETS.join(", ")
                        )
                    })?
                }
                None => preset_config(preset, tok.vocab_size(), mem_dim),
            };
            if let Some(d) = out.parent() {
                std::fs::create_dir_all(d)?;
            }
            std::fs::write(&out, serde_json::to_string_pretty(&cfg)?)?;
            println!(
                "конфіг записано: {} — відредагуйте розміри перед навчанням",
                out.display()
            );
        }
        Cmd::Pretrain {
            common,
            data,
            val,
            teacher,
            kd_alpha,
            kd_temperature,
        } => {
            let cfg = common.config()?;
            let distill = teacher.map(|t| trainer::Distill {
                teacher: t,
                alpha: kd_alpha,
                temperature: kd_temperature,
            });
            let job = common.job(
                if distill.is_some() {
                    "distill"
                } else {
                    "pretrain"
                },
                cfg,
                None,
                distill,
            )?;
            trainer::pretrain(job, &data, val.as_deref(), common.hyper())?;
        }
        Cmd::Sft {
            common,
            init,
            data,
            val,
            max_memory,
        } => {
            let cfg = checkpoint::load_config(&init)?;
            check_vocab(&cfg, &Tokenizer::from_file(&common.tokenizer)?)?;
            let job = common.job("sft", cfg, Some(init), None)?;
            trainer::sft(job, &data, val.as_deref(), max_memory, common.hyper())?;
        }
        Cmd::Lora {
            base,
            user,
            sessions_dir,
            adapters_dir,
            control,
            rank,
            alpha,
            targets,
            steps,
            lr,
            batch,
            seq_len,
            max_control_increase,
            include_unrated,
            min_examples,
            cuda,
        } => {
            use kerno::train::lora::{train_session_adapter, LoraJob, LoraOutcome};
            let mut job = LoraJob::defaults(
                base,
                kerno::pipeline::sanitize_user(&user),
                sessions_dir,
                adapters_dir,
            );
            job.control = control;
            job.lora = kerno::adapters::LoraSpec {
                rank,
                alpha,
                targets: targets
                    .split(',')
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty())
                    .collect(),
                layers: 0,
            };
            job.steps = steps;
            job.lr = lr;
            job.batch = batch;
            job.seq_len = seq_len;
            job.max_control_increase = max_control_increase;
            job.include_unrated = include_unrated;
            job.min_examples = min_examples;
            job.cuda = cuda;
            match train_session_adapter(&job)? {
                LoraOutcome::Skipped { reason } => println!("пропущено: {reason}"),
                LoraOutcome::Trained(m) => println!(
                    "адаптер v{}: {} — {}\n{}",
                    m.version,
                    if m.accepted {
                        "ПРИЙНЯТО й активовано"
                    } else {
                        "ВІДХИЛЕНО (активна версія не змінилась)"
                    },
                    m.reason,
                    serde_json::to_string_pretty(&m.filter)?
                ),
            }
        }
        Cmd::LoraList { user, adapters_dir } => {
            let store = kerno::adapters::AdapterStore { root: adapters_dir };
            let user = kerno::pipeline::sanitize_user(&user);
            println!("{}", store.summary(&user));
        }
        Cmd::LoraRollback {
            user,
            adapters_dir,
            to,
        } => {
            let store = kerno::adapters::AdapterStore { root: adapters_dir };
            let v = store.rollback(&kerno::pipeline::sanitize_user(&user), to)?;
            println!("{}", kerno::adapters::active_line(v));
        }
        Cmd::Presets { vocab, mem_dim } => {
            let list: Vec<_> = kerno::model::PRESETS
                .iter()
                .filter_map(|n| Config::preset(n, vocab, mem_dim).map(|c| (n, c)))
                .map(|(preset, cfg)| {
                    let m = kerno::model::Model::skeleton(cfg.clone());
                    // У скелеті немає таблиці ембедінгів: додаємо її вручну.
                    let embed = cfg.vocab * cfg.d_model;
                    serde_json::json!({
                        "preset": preset,
                        "params": m.total_params() + embed,
                        "active": m.active_params(),
                        "config": cfg,
                    })
                })
                .collect();
            println!("{}", serde_json::to_string(&list)?);
        }
        Cmd::Sample {
            checkpoint,
            prompt,
            chat,
            max_new,
            temperature,
            seed,
        } => {
            sample(&checkpoint, &prompt, chat, max_new, temperature, seed)?;
        }
    }
    Ok(())
}
