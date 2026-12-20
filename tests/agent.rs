//! Агент наскрізно: Engine + крихітна HF-модель (випадкові ваги) + справжній токенізатор.
//! Модель не навчена, тож інструменти вона викликає навмання, але кожен її крок мусить бути
//! валідним JSON завдяки constrained decoding, а цикл — завершуватися в межах лімітів.

use std::path::{Path, PathBuf};

use kerno::agent::{AgentStatus, Limits, STEP_PREFIX};
use kerno::hf::{HfModel, HfTokenizer, Sampling, ScaleMode};
use kerno::pipeline::{AgentConfig, Engine, EngineConfig, HfOptions};
use kerno::quant::Precision;
use serde_json::{json, Value};

/// GPT-2 bytes_to_unicode для друкованих ASCII (пробіл → «Ġ»).
fn byte_char(b: u8) -> char {
    if (33..=126).contains(&b) {
        b as char
    } else {
        // 0..=32 ідуть першими серед «невидимих» байтів: 256 + b
        char::from_u32(256 + b as u32).unwrap()
    }
}

/// Копія фікстури hf-llama з byte-level BPE токенізатором на 95 ASCII-символів і довшим контекстом.
fn model_dir(name: &str) -> PathBuf {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf-llama");
    let dir = std::env::temp_dir().join(format!("kerno-agent-it-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for e in std::fs::read_dir(&src).unwrap().flatten() {
        std::fs::copy(e.path(), dir.join(e.file_name())).unwrap();
    }
    let mut cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    cfg["max_position_embeddings"] = json!(16384);
    cfg["eos_token_id"] = json!(95);
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let mut vocab = serde_json::Map::new();
    for b in 32u8..=126 {
        vocab.insert(byte_char(b).to_string(), json!(b as u32 - 32));
    }
    vocab.insert("</s>".into(), json!(95));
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
                  "vocab": vocab, "merges": []}
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    dir
}

fn engine(dir: &Path, hf: Option<PathBuf>) -> Engine {
    engine_ctx(dir, hf, 0)
}

fn engine_ctx(dir: &Path, hf: Option<PathBuf>, max_ctx: usize) -> Engine {
    Engine::new(EngineConfig {
        seed: 1,
        target_precision: Precision::Int8,
        draft: kerno::pipeline::DraftKind::Int4,
        spec_k: 4,
        max_new_simple: 8,
        max_new_complex: 8,
        recall_k: 3,
        memory_dir: dir.join("memory"),
        checkpoint: None,
        draft_checkpoint: None,
        web: None,
        model_config: kerno::model::Config::preset(
            "tiny",
            kerno::tokenizer::VOCAB,
            kerno::pipeline::MEM_DIM,
        ),
        sessions_dir: dir.join("sessions"),
        adapters_dir: dir.join("adapters"),
        hf: hf.map(|d| HfOptions {
            dir: d,
            scale: ScaleMode::Auto,
            sampling: Sampling::default(),
            system: None,
            max_new: 16,
            max_ctx,
            kv: Default::default(),
        }),
        agent: AgentConfig {
            dir: dir.join("agent"),
            limits: Limits {
                max_steps: 3,
                max_step_tokens: 48,
                ..Default::default()
            },
            ..Default::default()
        },
    })
    .unwrap()
}

#[test]
fn token_bytes_roundtrip() {
    let dir = model_dir("tok");
    let m = HfModel::load(&dir, ScaleMode::Auto).unwrap();
    let tok = HfTokenizer::load(&dir, &m.cfg).unwrap();
    let vb = tok.token_bytes(m.cfg.vocab);
    assert_eq!(vb.len(), 96);
    for b in 32u8..=126 {
        assert_eq!(vb[(b - 32) as usize], vec![b]);
    }
    assert!(vb[95].is_empty(), "спецтокен не має байтів");
    let ids = tok.encode("{\"a\": 1}").unwrap();
    let joined: Vec<u8> = ids.iter().flat_map(|&i| vb[i as usize].clone()).collect();
    assert_eq!(joined, b"{\"a\": 1}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn agent_runs_end_to_end_with_valid_json_steps() {
    let dir = model_dir("e2e");
    let mut e = engine(&dir, Some(dir.clone()));
    assert!(e.info().agent.available);
    for task in ["What is 2+2?", "Add a task: buy milk tomorrow"] {
        let r = e.agent("tester", task).unwrap();
        assert!(!r.steps.is_empty());
        assert!(r.steps.len() <= 3);
        for s in &r.steps {
            assert!(s.raw.starts_with(STEP_PREFIX), "{}", s.raw);
            let v: Value =
                serde_json::from_str(&s.raw).unwrap_or_else(|err| panic!("{}: {err}", s.raw));
            assert!(v.is_object());
        }
        match r.status {
            AgentStatus::Answered | AgentStatus::StepLimit => assert!(r.turn_id.is_some()),
            AgentStatus::NeedsConfirmation => assert!(r.pending.is_some()),
            other => panic!("неочікуваний статус {other:?}: {}", r.answer),
        }
        assert!(!r.answer.is_empty());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hybrid_engine_rejects_agent_but_tools_and_tasks_work() {
    let dir = std::env::temp_dir().join(format!("kerno-agent-it-hybrid-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut e = engine(&dir, None);
    assert!(!e.info().agent.available);
    assert!(e.agent("u", "2+2").is_err());
    let out = e
        .agent_tool(
            "u",
            "task_add",
            &json!({"title": "Здати звіт", "due": "+1h"}),
        )
        .unwrap();
    assert!(out.contains("#1"), "{out}");
    e.agent_tool("u", "task_add", &json!({"title": "Прочитати книгу"}))
        .unwrap();
    let t = e.tasks("u");
    assert_eq!(t.open.len(), 2);
    assert_eq!(t.reminders.len(), 1);
    e.agent_tool("u", "task_done", &json!({"id": 1})).unwrap();
    let t = e.tasks("u");
    assert_eq!((t.open.len(), t.done.len(), t.reminders.len()), (1, 1, 0));
    assert_eq!(
        e.agent_tool("u", "calc", &json!({"expr": "sqrt(144)"}))
            .unwrap(),
        "sqrt(144) = 12"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn chat_context_is_capped_by_limit() {
    let dir = model_dir("ctx");
    let mut e = engine_ctx(&dir, Some(dir.clone()), 200);
    let msg = "Tell me something about the weather today, please.";
    let mut first = 0;
    for i in 0..12 {
        let r = e.chat("u", msg).unwrap();
        assert!(r.stats.context_tokens <= 200, "{}", r.stats.context_tokens);
        if i == 0 {
            first = r.stats.state_bytes;
        }
    }
    // Кеш не росте далі за ліміт (із запасом буфера на 256 токенів).
    let r = e.chat("u", msg).unwrap();
    assert!(r.stats.state_bytes <= first.max(1) * 4, "{} vs {first}", r.stats.state_bytes);
    let _ = std::fs::remove_dir_all(&dir);
}
