//! Окремі чати одного користувача (`user~chat`): пам'ять спільна, стан діалогу й workspace — свої.

use std::path::Path;

use kerno::agent::Limits;
use kerno::pipeline::{base_user, sanitize_user, AgentConfig, Engine, EngineConfig};
use kerno::quant::Precision;

fn engine(dir: &Path) -> Engine {
    Engine::new(EngineConfig {
        seed: 1,
        target_precision: Precision::Int8,
        draft: kerno::pipeline::DraftKind::Int4,
        spec_k: 4,
        max_new_simple: 4,
        max_new_complex: 4,
        recall_k: 3,
        memory_dir: dir.join("memory"),
        checkpoint: None,
        draft_checkpoint: None,
        web: None,
        model_config: kerno::model::Config::preset("tiny", kerno::tokenizer::VOCAB, kerno::pipeline::MEM_DIM),
        sessions_dir: dir.join("sessions"),
        adapters_dir: dir.join("adapters"),
        hf: None,
        roles: Default::default(),
        agent: AgentConfig {
            dir: dir.join("agent"),
            limits: Limits { max_steps: 1, max_step_tokens: 16, ..Default::default() },
            ..Default::default()
        },
    })
    .unwrap()
}

#[test]
fn session_keys() {
    assert_eq!(sanitize_user("bogdan~chat-1"), "bogdan~chat-1");
    assert_eq!(sanitize_user("bo/gdan~ch~at"), "bogdan~chat");
    assert_eq!(sanitize_user("~x"), "default~x");
    assert_eq!(sanitize_user("bogdan~"), "bogdan");
    assert_eq!(base_user("bogdan~chat-1"), "bogdan");
    assert_eq!(base_user("bogdan"), "bogdan");
}

#[test]
fn chats_share_memory_but_not_workspace() {
    let dir = std::env::temp_dir().join(format!("kerno-chats-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("proj")).unwrap();
    let mut e = engine(&dir);

    e.chat("bogdan~a", "Мене звати Богдан").unwrap();
    // Інший чат того самого користувача бачить факт одразу, хоч його сесія вже була відкрита.
    e.chat("bogdan~b", "Привіт").unwrap();
    e.chat("bogdan~a", "Я живу в Києві").unwrap();
    let facts: Vec<String> = e.facts("bogdan~b").into_iter().map(|f| f.text).collect();
    assert!(facts.iter().any(|f| f.contains("Богдан")), "{facts:?}");
    assert!(facts.iter().any(|f| f.contains("Києві")), "{facts:?}");
    assert!(dir.join("memory/bogdan.json").exists());
    assert!(e.facts("ivan~a").is_empty());

    let code = kerno::agent::code::CodeConfig::new(&dir.join("proj"), &[], std::time::Duration::from_secs(5)).unwrap();
    e.set_workspace("bogdan~a", Some(code));
    assert!(e.workspace("bogdan~a").is_some());
    assert!(e.workspace("bogdan~b").is_none());
    e.set_workspace("bogdan~a", None);
    assert!(e.workspace("bogdan~a").is_none());

    // Стерти пам'ять — для всіх чатів користувача.
    e.clear_memory("bogdan~b").unwrap();
    assert!(e.facts("bogdan~a").is_empty());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn new_chat_does_not_get_a_task_from_a_deleted_one() {
    let dir = tempfile::tempdir().unwrap();
    let mut e = engine(dir.path());
    let question = "як думаєш в чому причина війни в Україні";

    e.chat("bogdan~old", "напиши мені сортування бульбашкою в c++ на 10 елементів").unwrap();
    let reply = e.chat("bogdan~new", question).unwrap();
    assert!(reply.recalled.is_empty(), "{:?}", reply.recalled);
    assert!(e.facts("bogdan~new").is_empty(), "прохання — не факт про користувача");

    // Нотатка агента про ту саму роботу лишається в пам'яті, але згадується лише до речі.
    let note = serde_json::json!({"fact": "Код сортування бульбашкою в C++ збережено в sort.cpp"});
    e.agent_tool("bogdan~old", "memory_save", &note).unwrap();
    let reply = e.chat("bogdan~new", question).unwrap();
    assert!(reply.recalled.is_empty(), "{:?}", reply.recalled);
    let reply = e.chat("bogdan~new", "Де лежить код сортування?").unwrap();
    assert_eq!(reply.recalled.len(), 1);
}
