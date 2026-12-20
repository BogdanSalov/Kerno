//! Час кроку LoRA і проходу вперед на HF-моделі (для оцінки нічного донавчання).
//!
//!   cargo run --release --example lora_bench -- models/mamaylm-4b [токенів] [шарів_LoRA]

use std::time::Instant;

use kerno::adapters::LoraSpec;
use kerno::hf::{HfModel, HfQuant, LoadOptions, ScaleMode};
use kerno::hf_lora::{loss_and_grad, Example, HfLora};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = a.get(1).expect("тека моделі");
    let n: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(384);
    let layers: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let t = Instant::now();
    let m = HfModel::load_with(std::path::Path::new(dir), LoadOptions { scale: ScaleMode::Auto, quant: std::env::var("Q").ok().map(|q| match q.as_str() { "int8" => HfQuant::Int8, "none" => HfQuant::None, _ => HfQuant::Int4 }).unwrap_or(HfQuant::Auto) })?;
    println!("завантаження {:.1} с, {:?}, ваги {:.2} ГБ", t.elapsed().as_secs_f32(), m.quant, m.weight_bytes() as f64 / 1e9);
    let ids: Vec<u32> = (0..n as u32).map(|i| (i * 7919) % m.cfg.vocab as u32).collect();
    let ex = Example { mask: (0..n).map(|i| i >= n / 2).collect(), ids };
    let spec = LoraSpec { rank: 8, alpha: 16.0, targets: vec!["q_proj".into(), "v_proj".into()], layers };
    let lora = HfLora::new(&m, &spec, 1);
    let t = Instant::now();
    let l = loss_and_grad(&m, &lora, &ex, None);
    let fwd = t.elapsed().as_secs_f32();
    let mut g = lora.clone();
    let t = Instant::now();
    loss_and_grad(&m, &lora, &ex, Some(&mut g));
    let step = t.elapsed().as_secs_f32();
    println!("{n} токенів, {} шарів: прохід уперед {fwd:.1} с, крок навчання {step:.1} с (втрати {l:.3})", m.cfg.layers);
    Ok(())
}
