//! Окремі чати одного користувача (`user~chat`): пам'ять спільна, стан діалогу й workspace — свої.

use std::path::Path;

use kerno::agent::Limits;
use kerno::pipeline::{base_user, sanitize_user, AgentConfig, Engine, EngineConfig};
use kerno::quant::Precision;

fn engine(dir: &Path) -> Engine {
    engine_web(dir, None)
}

fn engine_web(dir: &Path, web: Option<kerno::web::WebConfig>) -> Engine {
    Engine::new(EngineConfig {
        check_code: true,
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
        web,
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

/// Увімкнений пошук лише дозволяє шукати: чи він потрібен, спершу вирішує маршрутизація.
#[test]
fn enabled_search_runs_only_when_the_message_needs_it() {
    use std::io::{Read, Write};
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", server.local_addr().unwrap());
    let (seen, requests) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for mut stream in server.incoming().flatten() {
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let _ = seen.send(String::from_utf8_lossy(&buf[..n]).lines().next().unwrap_or_default().to_owned());
            let body = r#"{"results":[{"title":"Коронація","url":"http://example.invalid/a","content":"Вільгельма коронували 25 грудня 1066 року."}]}"#;
            let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let mut e = engine_web(dir.path(), Some(kerno::web::WebConfig { searxng_url: url, fetch_pages: 0, ..Default::default() }));

    let remember = "запам'ятай що я живу в Дніпрі мені 25 років і мене звати Богдан";
    let reply = e.agent_dispatched("b~a", remember, None, None, None, kerno::agent::AgentProfile::Organizer, true, true).unwrap();
    assert_eq!(reply.answer, "Запам'ятав: я живу в Дніпрі; мені 25 років; мене звати Богдан.");
    assert_eq!((reply.generated_tokens, e.facts("b").len()), (0, 3));
    for text in [remember, "Привіт!", "Як мене звати?"] {
        assert!(e.chat_with_web("b~a", text, None, None, true).unwrap().web.is_none(), "{text}");
    }
    let question = "Коли коронували Вільгельма Завойовника?";
    assert!(e.chat_with_web("b~a", question, None, None, false).unwrap().web.is_none(), "без дозволу не шукаємо");
    assert!(requests.try_recv().is_err());

    let web = e.chat_with_web("b~a", question, None, None, true).unwrap().web.unwrap();
    assert!(web.passages[0].text.contains("25 грудня 1066"));
    assert!(requests.try_recv().unwrap().starts_with("GET /search"));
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

/// Без моделі із зором Kerno каже, чого бракує, а не вигадує, що на фото.
#[test]
fn a_photo_is_never_described_blindly() {
    let dir = tempfile::tempdir().unwrap();
    let docs = dir.path().join("agent/bob/docs");
    std::fs::create_dir_all(&docs).unwrap();
    image::RgbImage::from_pixel(64, 48, image::Rgb([200, 30, 30])).save(docs.join("кіт.png")).unwrap();
    let mut e = engine(dir.path());
    let photos = ["кіт.png".to_owned()];

    let seen = e.chat_with_photos("bob~a", "Опиши це", &photos, None, None, false).unwrap();
    assert!(seen.reply.contains("не бачу") && seen.reply.contains("mmproj"), "{}", seen.reply);
    // Фото можна назвати й без `photos`, а запитання про нього лишається в розмові.
    let named = e.chat("bob~b", "Хто на фото кіт.png?").unwrap();
    assert!(named.reply.contains("не бачу"), "{}", named.reply);
    let again = e.chat("bob~a", "Подивись на фото ще раз").unwrap();
    assert!(again.reply.contains("не бачу"), "{}", again.reply);

    assert!(e.chat_with_photos("bob~a", "Опиши", &["../кіт.png".to_owned()], None, None, false).is_err());
    assert!(e.chat_with_photos("bob~a", "Опиши", &["немає.png".to_owned()], None, None, false).unwrap_err().to_string().contains("немає в Kerno"));
    assert!(e.chat_with_photos("bob~a", "Опиши", &vec!["кіт.png".to_owned(); 5], None, None, false).is_err());
}
