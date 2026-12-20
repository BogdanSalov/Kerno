//! Мікрозамір ядер: `cargo run --release --example kernel_bench -- [рядки] [стовпці] [входи]`.
use std::time::Instant;

use kerno::quant::{quantize_act_i8, Linear};

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let (rows, cols, t) = (
        a.first().copied().unwrap_or(6912),
        a.get(1).copied().unwrap_or(2560),
        a.get(2).copied().unwrap_or(1),
    );
    let lin = Linear::ternary_from_fn(cols, rows, vec![0.05; rows], |r, c| {
        let h = ((r * 7919 + c) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 33) % 3) as i8 - 1
    })
    .unwrap();
    let xs: Vec<_> = (0..t)
        .map(|i| {
            quantize_act_i8(
                &(0..cols)
                    .map(|j| ((i * 31 + j * 17) % 97) as f32 - 48.0)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    for threads in [1, 0] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let _ = lin.forward_batch_i8(&xs);
            let n = 50;
            let t0 = Instant::now();
            for _ in 0..n {
                std::hint::black_box(lin.forward_batch_i8(&xs));
            }
            let dt = t0.elapsed().as_secs_f64() / n as f64;
            println!(
                "{rows}×{cols}, входів {t}, потоків {}: {:.3} мс, {:.1} ГБ/с ваг, {:.1} Гваг·вх/с",
                rayon::current_num_threads(),
                dt * 1e3,
                (rows * cols / 4) as f64 / dt / 1e9,
                (rows * cols * t) as f64 / dt / 1e9
            );
        });
    }
}
