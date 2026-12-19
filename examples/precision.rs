//! Порівняння варіантів точності: розмір ваг, швидкість і відхилення від f32.
//!   cargo run --release --example precision

use std::time::Instant;

use kerno::model::{Config, Model};
use kerno::quant::Precision;
use kerno::tensor::argmax;
use kerno::tokenizer::VOCAB;

fn main() {
    let base = Model::new(Config::target(VOCAB, 256), 42);
    let tokens: Vec<u32> = "Мене звати Богдан, я пишу модель на Rust."
        .bytes()
        .map(|b| b as u32)
        .collect();
    let run = |m: &Model| {
        let mut st = m.new_state();
        let mut stats = m.new_stats();
        let t0 = Instant::now();
        let logits: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| m.step(&mut st, t, false, &mut stats).logits)
            .collect();
        (
            logits,
            t0.elapsed().as_secs_f64() * 1000.0 / tokens.len() as f64,
        )
    };
    let (reference, _) = run(&base);
    println!(
        "{:<6} {:>10} {:>12} {:>14} {:>12}",
        "тип", "ваги, КБ", "мс/токен", "відхилення", "збіг argmax"
    );
    for p in [
        Precision::F64,
        Precision::F32,
        Precision::Bf16,
        Precision::F16,
        Precision::Int8,
        Precision::Int4,
        Precision::Ternary,
    ] {
        let m = base.quantized(p);
        let _ = run(&m); // прогрів
        let (logits, ms) = run(&m);
        let (mut num, mut den, mut same) = (0f64, 0f64, 0);
        for (a, b) in reference.iter().zip(&logits) {
            num += a
                .iter()
                .zip(b)
                .map(|(x, y)| ((x - y) as f64).powi(2))
                .sum::<f64>();
            den += a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
            same += (argmax(a) == argmax(b)) as usize;
        }
        println!(
            "{:<6} {:>10.0} {:>12.3} {:>14.2e} {:>9}/{}",
            format!("{p:?}"),
            m.weight_bytes() as f64 / 1024.0,
            ms,
            (num / den).sqrt(),
            same,
            tokens.len()
        );
    }
}
