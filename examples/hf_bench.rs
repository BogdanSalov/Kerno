//! Швидкість HF-моделі: `cargo run --release --example hf_bench -- <тека> [prefill] [генерація] [auto|none|int8|int4]`.
//! П'ятий аргумент — тека draft-моделі: заміряє перевірку чернетки й оцінює speculative decoding.
//! Повнорозмірні моделі з випадковими вагами для замірів: `scripts/make_bench_model.py`.
use std::time::Instant;

use clap::ValueEnum;
use kerno::hf::{HfModel, HfQuant, LoadOptions, ScaleMode};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    // Як у сервері: потік на фізичне ядро, прив'язаний до нього (KERNO_NO_PIN=1 — без прив'язки).
    let threads = std::env::var("KERNO_THREADS")
        .ok()
        .and_then(|s| s.parse().ok());
    let ts = kerno::cpu::init_threads(threads, std::env::var_os("KERNO_NO_PIN").is_none())?;
    println!(
        "потоків {} (ядер {}, CPU {}), прив'язка: {}",
        ts.threads, ts.physical_cores, ts.logical_cpus, ts.pinned
    );
    let dir = args.get(1).expect("вкажіть теку моделі");
    let prefill: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(64);
    let gen: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(32);
    let t = Instant::now();
    let quant = args
        .get(4)
        .map(|s| HfQuant::from_str(s, true).expect("auto|none|int8|int4"))
        .unwrap_or_default();
    let m = HfModel::load_with(
        std::path::Path::new(dir),
        LoadOptions {
            scale: ScaleMode::Auto,
            quant,
        },
    )?;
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
    if let Some(ddir) = args.get(5) {
        let d = HfModel::load_with(
            std::path::Path::new(ddir),
            LoadOptions {
                scale: ScaleMode::Auto,
                quant,
            },
        )?;
        let mut ds = d.new_state();
        d.feed(&mut ds, &st.tokens);
        let n = 16;
        let t = Instant::now();
        for i in 0..n {
            d.feed(&mut ds, &[(i * 13 % 90 + 3) as u32]);
        }
        let td = t.elapsed().as_secs_f64() / n as f64;
        let base = st.pos();
        let t1 = per_pass(&m, &mut st, base, 1);
        println!(
            "draft: {:.0} мс/токен; велика модель: {:.0} мс на 1 токен",
            td * 1e3,
            t1 * 1e3
        );
        for k in [2usize, 4, 6] {
            let tk = per_pass(&m, &mut st, base, k + 1);
            print!(
                "k = {k}: перевірка {} токенів {:.0} мс ({:.2}× від одного); ток/с при прийнятті",
                k + 1,
                tk * 1e3,
                tk / t1
            );
            for a in [0.5f64, 0.6, 0.7, 0.8] {
                let per = (1.0 - a.powi(k as i32 + 1)) / (1.0 - a);
                print!(" {:.0}%: {:.1}", a * 100.0, per / (tk + k as f64 * td));
            }
            println!("  (без draft: {:.1})", 1.0 / t1);
        }
    }
    Ok(())
}

/// Середній час одного проходу великої моделі на `k` токенів (з відкатом кешу).
fn per_pass(m: &HfModel, st: &mut kerno::hf::HfState, base: usize, k: usize) -> f64 {
    let toks: Vec<u32> = (0..k as u32).map(|i| 5 + i).collect();
    let n = 8;
    let t = Instant::now();
    for _ in 0..n {
        std::hint::black_box(m.feed_all(st, &toks, None));
        st.truncate(base);
    }
    t.elapsed().as_secs_f64() / n as f64
}
