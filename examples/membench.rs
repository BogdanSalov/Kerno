//! Заміри пам'яті під час діалогу: як ростуть KV-кеш і RSS процесу з кожною реплікою.
//!   cargo run --release --example membench [-- --turns 8 --max-new 200 --ctx 4096 --kv f16]
//!
//! Створює HF-модель з геометрією уваги BitNet b1.58 2B4T (30 шарів, 20 голів запитів,
//! 5 голів K/V по 128) і випадковими вагами (вужчий hidden, щоб не займати гігабайти),
//! і веде з нею діалог через Engine — так само, як сервер. Потім те саме для гібрида.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use kerno::hf::{KvPrecision, Sampling, ScaleMode};
use kerno::pipeline::{AgentConfig, DraftKind, Engine, EngineConfig, HfOptions};
use kerno::quant::Precision;
use kerno::tensor::Rng;
use safetensors::tensor::{Dtype, TensorView};
use serde_json::{json, Value};

fn rss_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with("VmRSS:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<f64>().ok())
        .map(|kb| kb / 1024.0)
        .unwrap_or(0.0)
}

fn byte_char(b: u8) -> char {
    if (33..=126).contains(&b) {
        b as char
    } else {
        char::from_u32(256 + b as u32).unwrap()
    }
}

fn make_model(dir: &Path, ctx: usize) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    let (hidden, inter, layers, heads, kv, hd, vocab) = (256, 512, 30, 20, 5, 128, 96);
    let cfg = json!({
        "architectures": ["BitNetForCausalLM"], "model_type": "bitnet",
        "vocab_size": vocab, "hidden_size": hidden, "intermediate_size": inter,
        "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv,
        "head_dim": hd, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
        "max_position_embeddings": ctx, "tie_word_embeddings": true, "eos_token_id": 95
    });
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    let mut rng = Rng::new(7);
    let mut data: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, ones: bool| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|_| if ones { 1.0 } else { rng.normal() * 0.05 })
            .collect();
        data.push((name, shape, bytemuck::cast_slice(&v).to_vec()));
    };
    add("model.embed_tokens.weight".into(), vec![vocab, hidden], false);
    add("model.norm.weight".into(), vec![hidden], true);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        add(format!("{p}.input_layernorm.weight"), vec![hidden], true);
        add(format!("{p}.post_attention_layernorm.weight"), vec![hidden], true);
        add(format!("{p}.self_attn.q_proj.weight"), vec![heads * hd, hidden], false);
        add(format!("{p}.self_attn.k_proj.weight"), vec![kv * hd, hidden], false);
        add(format!("{p}.self_attn.v_proj.weight"), vec![kv * hd, hidden], false);
        add(format!("{p}.self_attn.o_proj.weight"), vec![hidden, heads * hd], false);
        add(format!("{p}.mlp.gate_proj.weight"), vec![inter, hidden], false);
        add(format!("{p}.mlp.up_proj.weight"), vec![inter, hidden], false);
        add(format!("{p}.mlp.down_proj.weight"), vec![hidden, inter], false);
    }
    let views: HashMap<String, TensorView> = data
        .iter()
        .map(|(n, s, b)| (n.clone(), TensorView::new(Dtype::F32, s.clone(), b).unwrap()))
        .collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors"))?;

    let mut v = serde_json::Map::new();
    for b in 32u8..=126 {
        v.insert(byte_char(b).to_string(), json!(b as u32 - 32));
    }
    v.insert("</s>".into(), json!(95));
    let tok = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [{"id": 95, "content": "</s>", "single_word": false, "lstrip": false,
                          "rstrip": false, "normalized": false, "special": true}],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                  "vocab": v, "merges": []}
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string())?;
    Ok(())
}

fn engine(dir: &Path, hf: Option<HfOptions>, max_new: usize) -> anyhow::Result<Engine> {
    Engine::new(EngineConfig {
        check_code: true,
        python: None,
        roles: Default::default(),
        seed: 1,
        target_precision: Precision::Int8,
        draft: DraftKind::Int4,
        spec_k: 4,
        max_new_simple: max_new,
        max_new_complex: max_new,
        recall_k: 3,
        memory_dir: dir.join("memory"),
        checkpoint: None,
        draft_checkpoint: None,
        web: None,
        model_config: None,
        sessions_dir: dir.join("sessions"),
        adapters_dir: dir.join("adapters"),
        hf,
        agent: AgentConfig {
            dir: dir.join("agent"),
            ..Default::default()
        },
    })
}

fn arg(args: &[String], name: &str, def: &str) -> String {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
        .unwrap_or_else(|| def.to_string())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let turns: usize = arg(&args, "--turns", "8").parse()?;
    let max_new: usize = arg(&args, "--max-new", "200").parse()?;
    let ctx: usize = arg(&args, "--ctx", "4096").parse()?;
    let max_ctx: usize = arg(&args, "--max-ctx", "0").parse()?;
    let kv: KvPrecision = match arg(&args, "--kv", "f16").as_str() {
        "f32" => KvPrecision::F32,
        "int8" | "i8" => KvPrecision::Int8,
        _ => KvPrecision::F16,
    };
    let dir: PathBuf = std::env::temp_dir().join(format!("kerno-membench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    make_model(&dir.join("model"), ctx)?;

    // ~100 токенів на повідомлення (токенізатор побайтовий).
    let msg = "Tell me more about memory usage of transformers. How big is the KV cache per token? Answer briefly.";
    let r0 = rss_mb();
    let mut e = engine(
        &dir,
        Some(HfOptions {
            dir: dir.join("model"),
            scale: ScaleMode::Auto,
            sampling: Sampling::default(),
            system: Some("You are a helpful assistant.".into()),
            max_new,
            max_ctx,
            kv,
            draft: None,
            quant: Default::default(),
        }),
        max_new,
    )?;
    let r1 = rss_mb();
    println!("HF (геометрія BitNet 2B, KV {kv:?}): RSS до моделі {r0:.0} МБ, з моделлю {r1:.0} МБ");
    println!("репліка | контекст, ток. | KV-кеш, МБ | RSS, МБ | ΔRSS, МБ | час, с");
    let mut prev = r1;
    for i in 1..=turns {
        let r = e.chat("bench", msg)?;
        let rss = rss_mb();
        println!(
            "{i:>7} | {:>14} | {:>10.1} | {:>7.0} | {:>+8.0} | {:>6.1}",
            r.stats.context_tokens,
            r.stats.state_bytes as f64 / 1e6,
            rss,
            rss - prev,
            r.stats.millis as f64 / 1e3
        );
        prev = rss;
    }
    // Ще один чат того самого користувача (вкладка в kerno-gui) — окремий кеш.
    let r = e.chat("bench#2", msg)?;
    println!(
        "другий чат: контекст {}, KV {:.1} МБ, RSS {:.0} МБ",
        r.stats.context_tokens,
        r.stats.state_bytes as f64 / 1e6,
        rss_mb()
    );
    drop(e);

    let r0 = rss_mb();
    let mut e = engine(&dir, None, max_new)?;
    println!("\nГібрид Kerno (пресет за замовчуванням): RSS з моделлю {:.0} МБ (було {r0:.0})", rss_mb());
    println!("репліка | контекст, ток. | стан, МБ | RSS, МБ");
    for i in 1..=turns {
        let r = e.chat("bench", msg)?;
        println!(
            "{i:>7} | {:>14} | {:>8.2} | {:>7.0}",
            r.stats.context_tokens,
            r.stats.state_bytes as f64 / 1e6,
            rss_mb()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _: Option<Value> = None;
    Ok(())
}
