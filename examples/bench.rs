//! Заміри швидкості інференсу на CPU.
//!   cargo run --release --example bench [-- --config configs/small.json]
//!
//! Для кожного варіанта точності: prefill і генерація (токенів/с), а також
//! повний цикл чату (роутер + пам'ять + speculative decoding + early exit).

use std::path::PathBuf;
use std::time::Instant;

use kerno::model::{Config, Model};
use kerno::pipeline::{DraftKind, Engine, EngineConfig};
use kerno::quant::Precision;
use kerno::tensor::argmax;
use kerno::tokenizer::VOCAB;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cfg = match args.iter().position(|a| a == "--config") {
        Some(i) => serde_json::from_str::<Config>(&std::fs::read_to_string(&args[i + 1])?)?,
        None => Config::target(VOCAB, 256),
    };
    let n = if cfg.d_model >= 512 { 32 } else { 128 };
    let base = Model::new(cfg.clone(), 42);
    println!(
        "модель: d_model {}, шарів {}, експертів {} (top-{}), параметрів {}",
        cfg.d_model,
        cfg.n_layers,
        cfg.n_experts,
        cfg.top_k,
        base.total_params()
    );
    println!(
        "{:<6} {:>14} {:>16}",
        "тип", "prefill ток/с", "генерація ток/с"
    );
    for p in [
        Precision::F32,
        Precision::Bf16,
        Precision::F16,
        Precision::Int8,
        Precision::Int4,
        Precision::Ternary,
    ] {
        let m = base.quantized(p);
        let mut st = m.new_state();
        let mut stats = m.new_stats();
        let t0 = Instant::now();
        let mut logits = Vec::new();
        for i in 0..n {
            logits = m
                .step(&mut st, (i * 31 % 256) as u32, false, &mut stats)
                .logits;
        }
        let prefill = n as f64 / t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        for _ in 0..n {
            let t = argmax(&logits) as u32;
            logits = m.step(&mut st, t, false, &mut stats).logits;
        }
        let gen = n as f64 / t0.elapsed().as_secs_f64();
        println!("{:<6} {:>14.0} {:>16.0}", format!("{p:?}"), prefill, gen);
    }

    // Повний цикл чату через Engine (int8 + int4-draft, як у сервера за замовчуванням).
    let tmp = std::env::temp_dir().join(format!("kerno-bench-{}", std::process::id()));
    let mut engine = Engine::new(EngineConfig {
        check_code: true,
        seed: 42,
        target_precision: Precision::Int8,
        draft: DraftKind::Int4,
        spec_k: 4,
        max_new_simple: 48,
        max_new_complex: 96,
        recall_k: 3,
        memory_dir: tmp.join("memory"),
        checkpoint: None,
        draft_checkpoint: None,
        model_config: None,
        hf: None,
        web: None,
        sessions_dir: tmp.join("sessions"),
        adapters_dir: tmp.join("adapters"),
        agent: Default::default(),
        roles: Default::default(),
    })?;
    let msgs = [
        "Привіт! Мене звати Богдан, я живу в Києві.",
        "Як мене звати?",
        "Поясни, чому SSM швидші за увагу?",
        "Дякую!",
    ];
    let t0 = Instant::now();
    let mut toks = 0;
    for m in msgs {
        let r = engine.chat("bench", m)?;
        toks += r.stats.generated_tokens + r.stats.context_tokens;
    }
    let el = t0.elapsed();
    println!(
        "чат: {} реплік за {:.0} мс ({:.0} мс на репліку, ~{} токенів контексту оброблено)",
        msgs.len(),
        el.as_secs_f64() * 1000.0,
        el.as_secs_f64() * 1000.0 / msgs.len() as f64,
        toks
    );
    let _ = PathBuf::from(&tmp);
    std::fs::remove_dir_all(&tmp).ok();
    Ok(())
}
