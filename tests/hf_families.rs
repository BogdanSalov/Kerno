//! Паритет HF-ядра з transformers на крихітних моделях із випадковими вагами
//! (scripts/make_hf_fixtures_tf.py): Qwen2, Qwen3, Gemma, Gemma 2 (softcap, ковзне вікно),
//! Gemma 3 (qk-norm, локальний/глобальний RoPE, linear scaling), Gemma 3 з картинками
//! (ваги language_model.*), Mistral (ковзне вікно), Llama 3 (rope llama3).
//! Плюс квантизація int8/int4 під час завантаження і LoRA (градієнти проти скінченних різниць).

use std::path::{Path, PathBuf};

use kerno::adapters::LoraSpec;
use kerno::hf::{HfModel, HfQuant, LoadOptions, ScaleMode};
use kerno::hf_lora::{loss_and_grad, Example, HfLora, LoraProj};

fn dir(kind: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("hf-{kind}"))
}

fn expected(kind: &str) -> (Vec<u32>, Vec<Vec<f32>>) {
    let exp: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir(kind).join("expected.json")).unwrap()).unwrap();
    let tokens = exp["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let logits = exp["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect())
        .collect();
    (tokens, logits)
}

fn load(kind: &str, quant: HfQuant) -> HfModel {
    HfModel::load_with(&dir(kind), LoadOptions { scale: ScaleMode::Auto, quant }).unwrap()
}

fn check(kind: &str) {
    let (tokens, want) = expected(kind);
    let m = load(kind, HfQuant::None);
    let got = m.logits_all(&tokens);
    let mut max = 0f32;
    for (g, w) in got.iter().zip(&want) {
        for (a, b) in g.iter().zip(w) {
            max = max.max((a - b).abs());
        }
        assert_eq!(kerno::tensor::argmax(g), kerno::tensor::argmax(w), "{kind}: argmax");
    }
    // Пакетний prefill дає ті самі логіти, що й покроковий.
    let mut st = m.new_state();
    let last = m.feed(&mut st, &tokens);
    let batch = last.iter().zip(got.last().unwrap()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("{kind}: {} / {}, макс. розбіжність {max:.2e}, batch {batch:.2e}", m.cfg.architecture, m.cfg.family);
    assert!(max < 1e-3, "{kind}: розбіжність {max}");
    assert!(batch < 1e-4);

    // Квантизація під час завантаження. Ваги тут випадкові (гірше квантизуються, ніж навчені),
    // тож межі грубі: перевіряється, що шлях працює й не ламає модель.
    for (q, tol) in [(HfQuant::Int8, 0.08), (HfQuant::Int4, 0.45)] {
        let mq = load(kind, q);
        assert!(mq.weight_bytes() < m.weight_bytes());
        let lq = mq.logits_all(&tokens);
        let (mut num, mut den, mut agree) = (0f32, 0f32, 0);
        for (g, w) in lq.iter().zip(&want) {
            for (a, b) in g.iter().zip(w) {
                num += (a - b) * (a - b);
                den += b * b;
            }
            agree += (kerno::tensor::argmax(g) == kerno::tensor::argmax(w)) as usize;
        }
        let rel = (num / den).sqrt();
        println!("  {q:?}: ваги {} → {} байт, відн. похибка {rel:.3}, argmax {agree}/{}", m.weight_bytes(), mq.weight_bytes(), tokens.len());
        assert!(rel < tol, "{kind} {q:?}: {rel}");
    }
}

#[test]
fn qwen2_matches_transformers() {
    check("qwen2");
}
#[test]
fn qwen3_matches_transformers() {
    check("qwen3");
}
#[test]
fn gemma_matches_transformers() {
    check("gemma");
}
#[test]
fn gemma2_matches_transformers() {
    check("gemma2");
}
#[test]
fn gemma3_matches_transformers() {
    check("gemma3");
}
#[test]
fn gemma3_multimodal_text_part_matches_transformers() {
    check("gemma3mm");
}
#[test]
fn mistral_sliding_window_matches_transformers() {
    check("mistral");
}
#[test]
fn llama3_rope_matches_transformers() {
    check("llama3");
}

fn example(tokens: &[u32]) -> Example {
    let n = tokens.len();
    Example { ids: tokens.to_vec(), mask: (0..n).map(|i| i >= n / 2).collect() }
}

/// Аналітичні градієнти LoRA збігаються зі скінченними різницями (Gemma 2 — найскладніший шар:
/// sandwich-норми, softcap, ковзне вікно; Qwen3 — qk-norm; Llama BitNet — тернарні ваги).
fn grad_check(kind: &str, quant: HfQuant) {
    let m = load(kind, quant);
    let (tokens, _) = expected(kind);
    let ex = example(&tokens);
    let spec = LoraSpec { rank: 4, alpha: 8.0, targets: vec!["q_proj".into(), "v_proj".into()], layers: 2 };
    let mut lora = HfLora::new(&m, &spec, 7);
    // Ненульове B, щоб градієнт за A не був нульовим.
    let mut rng = kerno::tensor::Rng::new(3);
    for l in lora.layers.iter_mut() {
        for p in l.iter_mut().flatten() {
            p.b = rng.normal_vec(p.b.len(), 0.05);
        }
    }
    let first = m.cfg.layers - 2;
    assert!(lora.pair(first - 1, LoraProj::Q).is_none() && lora.pair(first, LoraProj::Q).is_some());
    let mut grad = lora.clone();
    for l in grad.layers.iter_mut() {
        for p in l.iter_mut().flatten() {
            p.a.iter_mut().for_each(|v| *v = 0.0);
            p.b.iter_mut().for_each(|v| *v = 0.0);
        }
    }
    let base = loss_and_grad(&m, &lora, &ex, Some(&mut grad));
    let eps = 1e-2f32;
    let mut checked = 0;
    for (li, p, is_a, idx) in [
        (first, LoraProj::Q, true, 5usize),
        (first, LoraProj::V, false, 3),
        (first, LoraProj::Q, false, 17),
        (first + 1, LoraProj::V, true, 40),
        (first + 1, LoraProj::Q, true, 2),
    ] {
        let get = |l: &mut HfLora| -> *mut f32 {
            let pi = if p == LoraProj::Q { 0 } else { 1 };
            let pair = l.layers[li][pi].as_mut().unwrap();
            if is_a { &mut pair.a[idx] } else { &mut pair.b[idx] }
        };
        let analytic = unsafe { *get(&mut grad) };
        let mut plus = lora.clone();
        unsafe { *get(&mut plus) += eps };
        let mut minus = lora.clone();
        unsafe { *get(&mut minus) -= eps };
        let num = (loss_and_grad(&m, &plus, &ex, None) - loss_and_grad(&m, &minus, &ex, None)) / (2.0 * eps);
        println!("{kind} шар {li} {p:?} {} [{idx}]: аналітичний {analytic:.5}, чисельний {num:.5}", if is_a { "A" } else { "B" });
        assert!((analytic - num).abs() <= 0.05 * num.abs().max(analytic.abs()) + 2e-4, "{kind}: {analytic} vs {num}");
        checked += 1;
    }
    assert_eq!(checked, 5);
    assert!(base.is_finite() && base > 0.0);
}

#[test]
fn lora_gradients_gemma2() {
    grad_check("gemma2", HfQuant::None);
}
#[test]
fn lora_gradients_qwen3() {
    grad_check("qwen3", HfQuant::None);
}
#[test]
fn lora_gradients_gemma3() {
    grad_check("gemma3", HfQuant::None);
}
#[test]
fn lora_gradients_qwen2_bias() {
    grad_check("qwen2", HfQuant::None);
}

/// Навчальний прохід дає ті самі логіти, що й інференс (з адаптером), а кілька кроків
/// навчання помітно зменшують втрати на прикладі.
/// Квантизовані активації (int8 у BitNet і в ядрі int4/int8) роблять втрати східчастими,
/// тож тут градієнт (straight-through) перевіряється тим, що навчання зменшує втрати.
#[test]
fn lora_training_reduces_loss_and_matches_inference() {
    train_check("qwen2", HfQuant::Int4);
    train_check("falcon", HfQuant::None);
    train_check("gemma2", HfQuant::Int8);
}

fn train_check(kind: &str, quant: HfQuant) {
    let m = load(kind, quant);
    let (tokens, _) = expected(kind);
    let ex = example(&tokens);
    let spec = LoraSpec { rank: 8, alpha: 16.0, targets: vec!["q_proj".into(), "v_proj".into()], layers: 0 };
    let mut lora = HfLora::new(&m, &spec, 1);
    let before = loss_and_grad(&m, &lora, &ex, None);
    let mut grad = lora.clone();
    for _ in 0..60 {
        for l in grad.layers.iter_mut() {
            for p in l.iter_mut().flatten() {
                p.a.iter_mut().for_each(|v| *v = 0.0);
                p.b.iter_mut().for_each(|v| *v = 0.0);
            }
        }
        loss_and_grad(&m, &lora, &ex, Some(&mut grad));
        for (l, g) in lora.layers.iter_mut().zip(&grad.layers) {
            for (p, gp) in l.iter_mut().zip(g) {
                if let (Some(p), Some(gp)) = (p.as_mut(), gp.as_ref()) {
                    p.a.iter_mut().zip(&gp.a).for_each(|(w, d)| *w -= 0.05 * d);
                    p.b.iter_mut().zip(&gp.b).for_each(|(w, d)| *w -= 0.05 * d);
                }
            }
        }
    }
    let after = loss_and_grad(&m, &lora, &ex, None);
    println!("{kind} {quant:?}: втрати {before:.4} → {after:.4}");
    assert!(after < before * 0.9, "{kind}: {before} → {after}");
    // Інференс з адаптером: втрати з логітів feed_lora збігаються з навчальним проходом.
    let mut st = m.new_state();
    let mut ce = 0f32;
    let mut n = 0;
    for (i, &t) in tokens.iter().enumerate().take(tokens.len() - 1) {
        let lg = m.feed_lora(&mut st, &[t], Some(&lora));
        if ex.mask[i + 1] {
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + lg.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
            ce += lse - lg[tokens[i + 1] as usize];
            n += 1;
        }
    }
    assert!((ce / n as f32 - after).abs() < 1e-3, "{} vs {after}", ce / n as f32);
    // Збереження й завантаження адаптера.
    let path = std::env::temp_dir().join(format!("kerno-lora-{}.safetensors", std::process::id()));
    lora.save(&path).unwrap();
    let back = HfLora::load(&path, &m, lora.scale).unwrap();
    assert!((loss_and_grad(&m, &back, &ex, None) - after).abs() < 1e-6);
    std::fs::remove_file(path).ok();
}
