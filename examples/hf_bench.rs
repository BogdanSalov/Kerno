//! Швидкість HF-моделі: `cargo run --release --example hf_bench -- <тека> [prefill] [генерація]`.
use std::time::Instant;

use kerno::hf::{HfModel, ScaleMode};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("вкажіть теку моделі");
    let prefill: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(64);
    let gen: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(32);
    let t = Instant::now();
    let m = HfModel::load(std::path::Path::new(dir), ScaleMode::Auto)?;
    println!(
        "завантаження {:.2} с, {:.2}B параметрів, ваги в пам'яті {:.0} МБ",
        t.elapsed().as_secs_f32(),
        m.total_params() as f64 / 1e9,
        m.weight_bytes() as f64 / 1e6
    );
    let mut st = m.new_state();
    let prompt: Vec<u32> = (0..prefill as u32).map(|i| 3 + i * 7 % 90).collect();
    let t = Instant::now();
    let mut logits = m.feed(&mut st, &prompt);
    let pf = t.elapsed().as_secs_f32();
    println!(
        "prefill {prefill} токенів: {:.2} с ({:.1} ток/с)",
        pf,
        prefill as f32 / pf
    );
    let t = Instant::now();
    for _ in 0..gen {
        let tok = kerno::tensor::argmax(&logits) as u32;
        logits = m.feed(&mut st, &[tok]);
    }
    let g = t.elapsed().as_secs_f32();
    println!(
        "генерація {gen} токенів: {:.2} с ({:.2} ток/с, {:.0} мс/токен)",
        g,
        gen as f32 / g,
        1000.0 * g / gen as f32
    );
    Ok(())
}
