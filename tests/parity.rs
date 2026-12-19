//! Перевіряє, що модель на candle (навчання) і серверна модель (інференс)
//! рахують однакові логіти на тих самих вагах — тобто навчені ваги можна
//! безпечно завантажувати в сервер.
#![cfg(feature = "train")]

use candle_core::{DType, Device, Tensor};
use candle_nn::VarMap;
use kerno::checkpoint;
use kerno::memory::embed_text;
use kerno::model::Config;
use kerno::train::model::{HybridLm, MemoryBatch};

fn small_cfg() -> Config {
    Config {
        name: "parity".into(),
        vocab: 50,
        d_model: 32,
        n_layers: 4,
        attn_every: 2,
        d_inner: 48,
        d_state: 8,
        n_heads: 4,
        n_kv_heads: 2,
        window: 6,
        n_experts: 4,
        top_k: 2,
        d_ff: 40,
        mem_dim: 32,
        early_exit_layer: Some(1),
        early_exit_threshold: 0.9,
    }
}

#[test]
fn candle_and_server_logits_match() -> anyhow::Result<()> {
    let dev = Device::Cpu;
    let cfg = small_cfg();
    let varmap = VarMap::new();
    let lm = HybridLm::new(&cfg, &varmap, DType::F32, &dev)?;
    // Увімкнемо gate пам'яті, щоб перевірити й cross-attention.
    for (name, var) in varmap.data().lock().unwrap().iter() {
        if name.ends_with(".gate") {
            var.set(&Tensor::new(&[0.7f32], &dev)?)?;
        }
    }

    let dir = std::env::temp_dir().join(format!("kerno-parity-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    varmap.save(dir.join(checkpoint::WEIGHTS_FILE))?;
    std::fs::write(dir.join(checkpoint::CONFIG_FILE), serde_json::to_string(&cfg)?)?;
    let server = checkpoint::load_model(&dir)?;

    // Послідовність довша за вікно уваги (6), щоб перевірити й sliding window.
    let toks: Vec<u32> = (0..14).map(|i| (i * 7 + 3) % 50).collect();
    let facts = ["Мене звати Богдан", "Я живу в Києві"];
    let embs: Vec<Vec<f32>> = facts.iter().map(|f| embed_text(f, cfg.mem_dim)).collect();

    for with_mem in [false, true] {
        let mem = if with_mem {
            let flat: Vec<f32> = embs.concat();
            Some(MemoryBatch {
                emb: Tensor::from_vec(flat, (1, embs.len(), cfg.mem_dim), &dev)?,
                mask: Tensor::ones((1, embs.len()), DType::F32, &dev)?,
            })
        } else {
            None
        };
        let input = Tensor::new(toks.as_slice(), &dev)?.unsqueeze(0)?;
        let logits: Vec<Vec<f32>> = lm.forward(&input, mem.as_ref())?.logits.squeeze(0)?.to_vec2()?;

        let mut st = server.new_state();
        if with_mem {
            server.set_memory(&mut st, &embs);
        }
        let mut stats = server.new_stats();
        let mut max_diff = 0f32;
        for (t, &tok) in toks.iter().enumerate() {
            let out = server.step(&mut st, tok, false, &mut stats).logits;
            for (a, b) in out.iter().zip(&logits[t]) {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert!(max_diff < 1e-3, "пам'ять={with_mem}: розбіжність логітів {max_diff}");
        println!("пам'ять={with_mem}: max |Δ| = {max_diff:.2e}");
    }
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}
