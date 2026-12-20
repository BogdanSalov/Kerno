//! Паритет Transformer-ядра з еталоном на numpy, написаним за кодом transformers
//! (scripts/make_hf_fixture.py): BitNet b1.58 (AutoBitLinear), Llama + bitnet (BitLinear, як Falcon3-1.58bit)
//! і звичайна Llama у f32.

use std::path::Path;

use kerno::hf::{HfModel, ScaleMode};

fn check(kind: &str, tol: f32) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("hf-{kind}"));
    let exp: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let tokens: Vec<u32> = exp["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let want: Vec<Vec<f32>> = exp["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    let m = HfModel::load(&dir, ScaleMode::Auto).unwrap();
    let got = m.logits_all(&tokens);
    let mut max = 0f32;
    let mut argmax_ok = 0;
    for (g, w) in got.iter().zip(&want) {
        for (a, b) in g.iter().zip(w) {
            max = max.max((a - b).abs());
        }
        argmax_ok += (kerno::tensor::argmax(g) == kerno::tensor::argmax(w)) as usize;
    }
    // Пакетний prefill дає ті самі логіти, що й покроковий.
    let mut st = m.new_state();
    let last = m.feed(&mut st, &tokens);
    let batch_diff = last
        .iter()
        .zip(got.last().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    println!(
        "{kind}: макс. розбіжність {max:.2e}, argmax {argmax_ok}/{}, batch {batch_diff:.2e}",
        tokens.len()
    );
    assert!(max < tol, "{kind}: розбіжність {max}");
    assert_eq!(argmax_ok, tokens.len());
    assert!(batch_diff < 1e-3);
}

#[test]
fn bitnet_b158_matches_reference() {
    check("bitnet", 2e-2);
}

#[test]
fn llama_bitnet_falcon_style_matches_reference() {
    check("falcon", 2e-2);
}

#[test]
fn plain_llama_matches_reference() {
    check("llama", 1e-3);
}

#[test]
fn prefill_projects_only_last_position_without_changing_cache() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf-llama");
    let model = HfModel::load(&dir, ScaleMode::Auto).unwrap();
    let tokens: Vec<u32> = (0..65).map(|i| i % 90 + 3).collect();
    let mut single = model.new_state();
    let mut all = model.new_state();
    let last = model.feed(&mut single, &tokens);
    let every = model.feed_all(&mut all, &tokens, None);
    assert_eq!(single.tokens, all.tokens);
    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
    };
    assert!(max_diff(&last, every.last().unwrap()) < 1e-5);
    assert_eq!(model.feed(&mut single, &[7]), model.feed(&mut all, &[7]));
}
