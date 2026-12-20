//! Швидкість одного токена (матриця × вектор) для ваг bf16, int8 і int4 на цьому CPU
//! і грубий прогноз токенів за секунду для моделей 4B, 7B і 9B.
//!
//!   cargo run --release --example quant_bench

use std::time::Instant;

use kerno::quant::{Linear, Precision};
use kerno::tensor::Rng;

fn main() {
    let (rows, cols) = (4096, 4096);
    let mut rng = Rng::new(1);
    let w = rng.normal_vec(rows * cols, 0.02);
    let base = Linear::from_weights(cols, rows, w);
    let x = vec![rng.normal_vec(cols, 1.0)];
    println!("{:<6} {:>10} {:>12} {:>9} {:>9} {:>9}", "ваги", "мс/матр.", "ГБ/с ваг", "4B ток/с", "7B ток/с", "9B ток/с");
    for p in [Precision::Bf16, Precision::Int8, Precision::Int4] {
        let l = base.quantized(p);
        let q8 = l.supports_q8();
        let run = |n: usize| {
            for _ in 0..n {
                std::hint::black_box(if q8 { l.forward_batch_q8(&x) } else { l.forward_batch(&x) });
            }
        };
        run(3);
        let n = 30;
        let t0 = Instant::now();
        run(n);
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        let params = (rows * cols) as f64;
        let tps = |b: f64| 1000.0 / (ms * b * 1e9 / params);
        println!(
            "{:<6} {:>10.2} {:>12.1} {:>9.1} {:>9.1} {:>9.1}",
            format!("{p:?}"),
            ms,
            l.bytes() as f64 / ms / 1e6,
            tps(4.0),
            tps(7.0),
            tps(9.0)
        );
    }
}
