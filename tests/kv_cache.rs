//! KV-кеш у f16/int8 дає ті самі відповіді, що й f32, а пам'ять не росте подвоєнням буферів.

use std::path::Path;

use kerno::hf::{HfModel, KvPrecision, ScaleMode};

fn fixture() -> HfModel {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf-llama");
    HfModel::load(&dir, ScaleMode::Auto).unwrap()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

#[test]
fn reduced_precision_kv_matches_f32() {
    let mut m = fixture();
    let tokens: Vec<u32> = (0..100).map(|i| (i * 37 % 90 + 3) as u32).collect();
    m.kv_precision = KvPrecision::F32;
    let base = m.logits_all(&tokens);
    for (p, tol) in [(KvPrecision::F16, 1e-2f32), (KvPrecision::Int8, 5e-2)] {
        m.kv_precision = p;
        let got = m.logits_all(&tokens);
        let mut worst = 0f32;
        let mut same = 0;
        for (a, b) in base.iter().zip(&got) {
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
            let d = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            worst = worst.max(d / scale);
            same += (argmax(a) == argmax(b)) as usize;
        }
        eprintln!("{p:?}: відносна похибка {worst:.2e}, argmax {same}/100");
        assert!(worst < tol, "{p:?}: відносна похибка логітів {worst}");
        assert!(same >= 98, "{p:?}: збіг argmax {same}/100");
    }
}

#[test]
fn kv_memory_per_token() {
    let mut m = fixture();
    let tokens: Vec<u32> = (0..600).map(|i| (i * 13 % 90 + 3) as u32).collect();
    let kvd = m.kv_dim();
    let layers = m.cfg.layers;
    let mut sizes = vec![];
    for p in [KvPrecision::F32, KvPrecision::F16, KvPrecision::Int8] {
        m.kv_precision = p;
        let mut st = m.new_state();
        m.feed(&mut st, &tokens);
        let ideal_f32 = 600 * kvd * 2 * layers * 4;
        sizes.push(st.bytes() as f64 / ideal_f32 as f64);
        // Запас росту — шматок на 256 токенів, а не подвоєння, як у Vec.
        let reserved = st.reserved_bytes() as f64 / st.bytes() as f64;
        assert!(reserved < 1.0 + 256.0 * 1.05 / 600.0, "{p:?}: {reserved}");
        // Після обрізання запас звільняється.
        st.truncate(10);
        assert!(st.reserved_bytes() < ideal_f32 / 2, "{p:?}");
    }
    assert!(sizes[0] < 1.01, "f32: {}", sizes[0]);
    assert!(sizes[1] < 0.51, "f16: {}", sizes[1]);
    assert!(sizes[2] < 0.32, "int8: {}", sizes[2]);
}

/// Кеш префікса між чатами: третій новий чат бере системний промпт з кешу, а логіти
/// такі самі, як без кешу (для всіх точностей KV).
#[test]
fn prefix_cache_reuses_system_prompt() {
    let mut m = fixture();
    let system: Vec<u32> = (0..40).map(|i| (i * 7 % 90 + 3) as u32).collect();
    let chat = |tail: u32| -> Vec<u32> {
        let mut v = system.clone();
        v.extend((1..11).map(|i| (i * tail % 90 + 3) as u32));
        v
    };
    for p in [KvPrecision::F32, KvPrecision::Int8] {
        m.kv_precision = p;
        m.prefix_cache.clear();
        let mut a = m.new_state();
        assert_eq!(m.prefill(&mut a, &chat(11), None).1, 0);
        let mut b = m.new_state();
        assert_eq!(m.prefill(&mut b, &chat(13), None).1, 0);
        // Спільний початок перших двох чатів (40 токенів системного промпту) тепер у кеші.
        let mut c = m.new_state();
        let ids = chat(17);
        let (got, reused) = m.prefill(&mut c, &ids, None);
        assert_eq!(reused, 40, "{p:?}");
        assert_eq!(m.prefix_cache.hits(), 1);
        let mut d = m.new_state();
        let want = m.feed(&mut d, &ids);
        let diff = got
            .iter()
            .zip(&want)
            .fold(0f32, |x, (a, b)| x.max((a - b).abs()));
        assert!(diff < 1e-4, "{p:?}: {diff}");
        assert_eq!(c.tokens, d.tokens);
        // Продовження чату з кешу стану, а не з кешу префіксів.
        let mut more = ids.clone();
        more.extend([5, 6, 7]);
        assert_eq!(m.prefill(&mut c, &more, None).1, ids.len());
    }
}
