//! Допоміжні команди: пресети конфігів, квантизація чекпойнтів, випадкові моделі для замірів.
//!
//!   cargo run --release --bin kerno-tools -- presets --out configs
//!   cargo run --release --bin kerno-tools -- quantize --checkpoint runs/sft/best --quant int4 --out runs/sft-int4
//!   cargo run --release --bin kerno-tools -- random --preset base --quant int4 --out runs/random-base
//!   cargo run --release --bin kerno-tools -- info --preset xl-8b

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};

use kerno::checkpoint::{self, TOKENIZER_FILE};
use kerno::model::{layer_precision, Config, Model, PRESETS};
use kerno::quant::Precision;

#[derive(Parser)]
#[command(
    name = "kerno-tools",
    about = "Пресети, квантизація й заміри для Kerno"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Записати JSON-конфіги всіх пресетів розміру
    Presets {
        #[arg(long, default_value = "configs")]
        out: PathBuf,
        #[arg(long, default_value_t = 32000)]
        vocab: usize,
        #[arg(long, default_value_t = 256)]
        mem_dim: usize,
    },
    /// Квантизувати чекпойнт і зберегти (завантажується через mmap без перерахунку)
    Quantize {
        #[arg(long)]
        checkpoint: PathBuf,
        /// f64, f32, bf16, f16, int8, int4, ternary
        #[arg(long)]
        quant: Precision,
        #[arg(long)]
        out: PathBuf,
    },
    /// Створити випадкову модель заданого розміру (для перевірки швидкості й пам'яті)
    Random {
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value = "int4")]
        quant: Precision,
        #[arg(long, default_value_t = 32000)]
        vocab: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Параметри й розмір ваг у різних точностях
    Info {
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        #[arg(long, default_value_t = 32000)]
        vocab: usize,
    },
}

fn pick_config(preset: &Option<String>, config: &Option<PathBuf>, vocab: usize) -> Result<Config> {
    Ok(match (config, preset) {
        (Some(p), _) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
        (None, Some(n)) => Config::preset(n, vocab, 256)
            .ok_or_else(|| anyhow::anyhow!("невідомий пресет {n}; є: {}", PRESETS.join(", ")))?,
        (None, None) => anyhow::bail!("вкажіть --preset або --config"),
    })
}

/// Розмір ваг для точності — аналітично, без створення моделі.
fn bytes_for(cfg: &Config, bulk: Precision) -> (usize, usize, usize) {
    let skel = Model::skeleton(cfg.clone());
    let mut total = 0;
    let mut bytes = cfg.vocab * cfg.d_model * 4; // ембедінги лишаються f32
    for (name, kind) in skel.linear_names() {
        let l = skel.linear(&name).unwrap();
        let n = l.params();
        total += n;
        bytes += match layer_precision(kind, bulk) {
            Precision::F64 => n * 8,
            Precision::F32 => n * 4,
            Precision::Bf16 | Precision::F16 => n * 2,
            Precision::Int8 => n + l.out_dim * 4,
            Precision::Int4 => n / 2 + n.div_ceil(32) * 4,
            Precision::Ternary => n / 4 + l.out_dim * 4,
        };
    }
    let inactive: usize = skel
        .blocks
        .iter()
        .map(|b| b.moe.total_params() - b.moe.active_params())
        .sum();
    (total + cfg.vocab * cfg.d_model, total - inactive, bytes)
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Presets {
            out,
            vocab,
            mem_dim,
        } => {
            std::fs::create_dir_all(&out)?;
            for name in PRESETS {
                let cfg = Config::preset(name, vocab, mem_dim).unwrap();
                let p = out.join(format!("{name}.json"));
                std::fs::write(&p, serde_json::to_string_pretty(&cfg)? + "\n")?;
                let (total, active, _) = bytes_for(&cfg, Precision::F32);
                println!(
                    "{:<8} {:>14} параметрів, активних на токен {:>14} → {}",
                    name,
                    total,
                    active,
                    p.display()
                );
            }
        }
        Cmd::Quantize {
            checkpoint: dir,
            quant,
            out,
        } => {
            let t0 = Instant::now();
            let m = checkpoint::load_model_with(&dir, Some(quant))?;
            checkpoint::save_model(&m, &out)?;
            let tok = dir.join(TOKENIZER_FILE);
            if tok.exists() {
                std::fs::copy(&tok, out.join(TOKENIZER_FILE))?;
            }
            println!(
                "{} → {} ({:?}, {:.1} МБ, {:.1} с)",
                dir.display(),
                out.display(),
                quant,
                m.weight_bytes() as f64 / 1e6,
                t0.elapsed().as_secs_f64()
            );
        }
        Cmd::Random {
            preset,
            config,
            quant,
            vocab,
            out,
        } => {
            let cfg = pick_config(&preset, &config, vocab)?;
            let t0 = Instant::now();
            let m = Model::new_quantized(cfg, 42, quant);
            checkpoint::save_model(&m, &out)?;
            println!(
                "випадкова модель {} ({:?}, {:.1} МБ) → {} за {:.1} с",
                m.cfg.name,
                quant,
                m.weight_bytes() as f64 / 1e6,
                out.display(),
                t0.elapsed().as_secs_f64()
            );
        }
        Cmd::Info {
            preset,
            config,
            checkpoint: ckpt,
            vocab,
        } => {
            let cfg = match &ckpt {
                Some(d) => checkpoint::load_config(d)?,
                None => pick_config(&preset, &config, vocab)?,
            };
            let (total, active, _) = bytes_for(&cfg, Precision::F32);
            println!(
                "{}: d_model {}, шарів {} (увага кожен {}-й), експертів {} top-{}",
                cfg.name, cfg.d_model, cfg.n_layers, cfg.attn_every, cfg.n_experts, cfg.top_k
            );
            println!("параметрів {total}, активних на токен {active}");
            for p in [
                Precision::F32,
                Precision::Bf16,
                Precision::Int8,
                Precision::Int4,
                Precision::Ternary,
            ] {
                let (_, _, b) = bytes_for(&cfg, p);
                println!("  {:<8} {:>10.2} ГБ", format!("{p:?}"), b as f64 / 1e9);
            }
        }
    }
    Ok(())
}
