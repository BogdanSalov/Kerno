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
    engine_full(dir, hf, Default::default(), 0)
}

fn engine_with(dir: &Path, hf: Option<PathBuf>, roles: kerno::pool::RolesConfig) -> Engine {
    engine_full(dir, hf, roles, 0)
}

fn engine_ctx(dir: &Path, hf: Option<PathBuf>, max_ctx: usize) -> Engine {
    engine_full(dir, hf, Default::default(), max_ctx)
}

fn engine_full(
    dir: &Path,
    hf: Option<PathBuf>,
    roles: kerno::pool::RolesConfig,
    max_ctx: usize,
) -> Engine {
    Engine::new(EngineConfig {
        check_code: true,
        roles,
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
            quant: kerno::hf::HfQuant::None,
            max_ctx,
            kv: Default::default(),
            draft: None,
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
    for task in ["Describe the number two", "Add a task: buy milk tomorrow"] {
        let r = e.agent("tester", task).unwrap();
        if r.status == AgentStatus::Error {
            assert!(r.answer.contains("не завершила JSON"), "{}", r.answer);
        } else {
            assert!(!r.steps.is_empty());
        }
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
            AgentStatus::Error => assert!(r.answer.contains("не завершила JSON")),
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
    assert!(e.agent("u", "Опиши число два").is_err());
    // Прості прохання виконує сервер, готова модель для них не потрібна.
    let sum = e.agent("u", "Скільки буде 2+2?").unwrap();
    assert_eq!((sum.answer.as_str(), sum.generated_tokens, sum.status), ("2+2 = 4", 0, AgentStatus::Answered));
    let reminder = e.agent("other", "Нагадай завтра о 9:00 оплатити рахунок").unwrap();
    assert!(reminder.answer.starts_with("Додав у задачі: «Оплатити рахунок»"), "{}", reminder.answer);
    assert!(e.tasks("other").open[0].due.as_deref().unwrap().ends_with("09:00"));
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

/// Ролі моделей: роутер розмова/код, явний вибір моделі, вивантаження за keep_loaded = one;
/// LoRA для HF-моделі: навчання на виправленнях, підключення в чаті й відкат.
#[test]
fn roles_routing_and_hf_lora_end_to_end() {
    use kerno::adapters::LoraOutcome;
    use kerno::hf_lora::{train_hf_adapter, HfLoraJob};
    use kerno::pool::{KeepLoaded, RolesConfig};
    use kerno::router::Role;

    let chat_dir = model_dir("roles-chat");
    let code_dir = model_dir("roles-code");
    let work = std::env::temp_dir().join(format!("kerno-roles-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    let code_opts = HfOptions {
        dir: code_dir.clone(),
        scale: ScaleMode::Auto,
        sampling: Sampling::default(),
        system: None,
        max_new: 8,
        quant: kerno::hf::HfQuant::Int8,
        max_ctx: 0,
        kv: Default::default(),
        draft: None,
    };
    let mut e = engine_with(
        &work,
        Some(chat_dir.clone()),
        RolesConfig {
            chat_name: "chat-m".into(),
            code: Some(("code-m".into(), code_opts)),
            models_dir: None,
            hf_template: HfOptions::default(),
            keep_loaded: KeepLoaded::One,
            adapters_root: Some(work.join("adapters")),
        },
    );
    let r = e.roles_info();
    assert_eq!((r.chat.as_deref(), r.code.as_deref()), (Some("chat-m"), Some("code-m")));
    assert_eq!(r.loaded, vec!["chat-m"]);

    let a = e.chat("u", "Hello! How are you?").unwrap();
    assert_eq!((a.model.as_deref(), a.role), (Some("chat-m"), Some(Role::Chat)));
    let b = e.chat("u", "Please fix the failing test in src/main.rs").unwrap();
    assert_eq!((b.model.as_deref(), b.role), (Some("code-m"), Some(Role::Code)));
    // keep_loaded = one: розмовна модель вивантажена, щоб звільнити пам'ять.
    assert_eq!(e.roles_info().loaded, vec!["code-m"]);
    let c = e.chat_with("u", "Please fix the failing test in src/main.rs", Some("chat")).unwrap();
    assert_eq!(c.model.as_deref(), Some("chat-m"));
    assert_eq!(e.roles_info().loaded, vec!["chat-m"]);
    assert!(e.chat_with("u", "hi", Some("no-such-model")).is_err());

    // Виправлення користувача → навчальні приклади для chat-m.
    for (i, q) in ["Hi there", "What is your name?", "Say hello", "Good morning", "How are you?"]
        .iter()
        .enumerate()
    {
        let r = e.chat("u", q).unwrap();
        assert_eq!(r.model.as_deref(), Some("chat-m"));
        assert!(e.feedback("u", r.turn_id.as_deref().unwrap(), Some(-1), Some(format!("Hello friend, nice day number {i}"))).unwrap());
    }
    let (name, bundle, adapters) = e
        .loaded_hf()
        .into_iter()
        .find(|t| t.0 == "chat-m")
        .unwrap();
    let mut job = HfLoraJob::defaults("u".into(), name, work.join("sessions"), adapters);
    job.steps = 30;
    job.lr = 5e-3;
    job.lora.layers = 1;
    let m = match train_hf_adapter(&bundle.model, &bundle.tok, &job).unwrap() {
        LoraOutcome::Trained(m) => m,
        LoraOutcome::Skipped { reason } => panic!("пропущено: {reason}"),
    };
    println!("LoRA: {} ({} прикладів)", m.reason, m.filter.used);
    assert_eq!(m.filter.used, 5);
    assert!(m.accepted, "{}", m.reason);
    e.reload_user_models("u");
    let d = e.chat("u", "Hi there").unwrap();
    assert_eq!(d.adapter, Some(1));
    assert_eq!(e.adapters_info("u", None).active, Some(1));
    // Модель для коду має свої адаптери: тут їх немає.
    assert_eq!(e.adapters_info("u", Some("code-m")).active, None);
    // Повторне навчання без нових реплік пропускається.
    assert!(matches!(train_hf_adapter(&bundle.model, &bundle.tok, &job).unwrap(), LoraOutcome::Skipped { .. }));
    assert_eq!(e.rollback_adapter("u", Some(0), None).unwrap(), None);
    assert_eq!(e.chat("u", "Hi there").unwrap().adapter, None);

    // Агент: без робочої теки коду завдання йде за роутером; модель для коду — за явним вибором.
    let ag = e.agent_with("u", "Describe the number two", Some("code")).unwrap();
    assert_eq!(ag.model.as_deref(), Some("code-m"));
    for d in [chat_dir, code_dir, work] {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// Рушій із вбудованою моделлю і текою, де лежать готові моделі `names`.
fn builtin_engine(work: &Path, names: &[&str]) -> Engine {
    let models = work.join("models");
    std::fs::create_dir_all(&models).unwrap();
    for name in names {
        std::fs::rename(model_dir(&format!("builtin-{}-{name}", work.file_name().unwrap().to_string_lossy())), models.join(name)).unwrap();
    }
    let roles = kerno::pool::RolesConfig {
        models_dir: Some(models),
        hf_template: HfOptions { max_new: 8, quant: kerno::hf::HfQuant::None, ..Default::default() },
        ..Default::default()
    };
    engine_with(work, None, roles)
}

#[test]
fn model_can_be_chosen_per_message_when_server_started_with_builtin() {
    let work = tempfile::tempdir().unwrap();
    let mut e = builtin_engine(work.path(), &["alpha", "beta"]);
    assert!(e.info().agent.available);

    // Моделей кілька і жодної не вибрано: людина бачить, з чого вибрати.
    for error in [
        e.chat("u", "Hello").unwrap_err(),
        e.chat_with("u", "Hello", Some("chat")).unwrap_err(),
        e.agent("u", "Describe the number two").unwrap_err(),
    ] {
        let error = error.to_string();
        assert!(error.contains("alpha, beta") && error.contains("default_model = \"alpha\""), "{error}");
    }

    let chosen = e.chat_with("u", "Hello", Some("beta")).unwrap();
    assert_eq!(chosen.model.as_deref(), Some("beta"));
    assert!(chosen.stats.generated_tokens <= 8);
    // «Авто» далі відповідає вибраною моделлю, а гібрид лишається доступним за явним вибором.
    assert_eq!(e.chat("u", "Hello").unwrap().model.as_deref(), Some("beta"));
    assert_eq!(e.chat_with("u", "Hello", Some(kerno::models::BUILTIN)).unwrap().model, None);
    let agent = e.agent_with("u", "Describe the number two", Some("alpha")).unwrap();
    assert_eq!(agent.model.as_deref(), Some("alpha"));

    // Завдання на вибраній моделі продовжується й після перезапуску сервера.
    assert!(agent.resumable, "{:?}: {}", agent.status, agent.answer);
    drop(e);
    let mut e = builtin_engine(work.path(), &[]);
    let resumed = e.agent_resume("u", &agent.run_id).unwrap();
    assert_eq!(resumed.model.as_deref(), Some("alpha"));
    assert!(!resumed.answer.contains("не знайдено"), "{}", resumed.answer);
}

#[test]
fn auto_uses_the_only_model_when_server_started_with_builtin() {
    let work = tempfile::tempdir().unwrap();
    let mut e = builtin_engine(work.path(), &["only"]);
    assert_eq!(e.chat("u", "Hello").unwrap().model.as_deref(), Some("only"));

    let empty = tempfile::tempdir().unwrap();
    let mut e = builtin_engine(empty.path(), &[]);
    assert!(!e.info().agent.available);
    assert_eq!(e.chat("u", "Hello").unwrap().model, None);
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
    let lowered = e.chat_with_context("u", msg, None, Some(80)).unwrap();
    assert!(lowered.stats.context_tokens <= 80);
    // Кеш не росте далі за ліміт (із запасом буфера на 256 токенів).
    let r = e.chat("u", msg).unwrap();
    assert!(r.stats.state_bytes <= first.max(1) * 4, "{} vs {first}", r.stats.state_bytes);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn explicit_hf_context_can_exceed_server_default_but_not_checkpoint_limit() {
    let dir = model_dir("ctx-override");
    let model_config = dir.join("config.json");
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&model_config).unwrap()).unwrap();
    cfg["max_position_embeddings"] = json!(4096);
    std::fs::write(&model_config, cfg.to_string()).unwrap();
    let mut engine = engine_ctx(&dir, Some(dir.clone()), 2048);
    let hf = engine.info().hf.unwrap();
    assert_eq!(hf.config.max_ctx, 4096);
    assert_eq!(hf.default_context, 2048);

    let msg = "x ".repeat(1150);
    let auto = engine.agent_with_context("auto", &msg, None, None).unwrap();
    assert_eq!(auto.status, AgentStatus::Error);
    assert!(auto.answer.contains("2048 токенів"));
    let explicit = engine.agent_with_context("selected", &msg, None, Some(4096)).unwrap();
    assert!(
        !explicit.steps.is_empty() || explicit.answer.contains("не завершила JSON"),
        "{}",
        explicit.answer
    );

    let chat = engine.chat_with_context("chat", &"x ".repeat(1200), None, Some(4096)).unwrap();
    assert!(chat.stats.context_tokens > 2048);
    let too_long = "x ".repeat(2300);
    let limited = engine.agent_with_context("limited", &too_long, None, Some(8192)).unwrap();
    assert_eq!(limited.status, AgentStatus::Error);
    assert!(limited.answer.contains("4096 токенів"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn workspace_commands_work_without_hf_and_respect_permissions() {
    use kerno::agent::{code::CodeConfig, AgentProfile};
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("project");
    std::fs::create_dir(&workspace).unwrap();
    std::fs::write(workspace.join("source file.rs"), "first line\nfn example() {}\n").unwrap();
    let mut engine = engine(dir.path(), None);
    assert!(engine.agent("local", "/tree").is_err());
    let config = CodeConfig::new(&workspace, &[], Duration::from_secs(5)).unwrap();
    engine.set_workspace("local", Some(config));

    for (command, output) in [
        ("/tree", "source file.rs"),
        ("/read source file.rs:2", "fn example() {}"),
        ("/search fn example", "source file.rs:2:"),
    ] {
        let reply = engine.agent("local", command).unwrap();
        assert_eq!(reply.status, AgentStatus::Answered);
        assert!(reply.answer.contains(output), "{}", reply.answer);
        assert_eq!(reply.generated_tokens, 0);
        assert!(reply.model.is_none());
        assert!(reply.steps[0].ok);
    }
    assert!(engine.agent("local", "/read ../outside.rs").is_err());
    assert!(engine.agent_with_profile("local", "/diff", None, None, None, AgentProfile::Navigation).is_err());
    assert!(engine.agent("local", "Explain this project").is_err());
}

#[test]
fn short_workspace_task_fits_by_shrinking_agent_prompt() {
    use kerno::agent::{code::CodeConfig, system_prompt, tools};
    use std::time::Duration;

    let dir = model_dir("compact-prompt");
    let mut engine = engine_ctx(&dir, Some(dir.clone()), 2048);
    let model = HfModel::load(&dir, ScaleMode::Auto).unwrap();
    let tokenizer = HfTokenizer::load(&dir, &model.cfg).unwrap();
    let text = "x".repeat(40);
    assert_eq!(tokenizer.encode(&text).unwrap().len(), 40);
    let full_prompt = system_prompt(&tools::specs(false, true), "2026-01-01", "", false, true, Some(&dir));
    assert!(tokenizer.encode(&full_prompt).unwrap().len() > 2048);

    let workspace = CodeConfig::new(&dir, &[], Duration::from_secs(5)).unwrap();
    engine.set_workspace("short-task", Some(workspace));
    let reply = engine.agent("short-task", &text).unwrap();
    assert!(
        !reply.steps.is_empty() || reply.answer.contains("не завершила JSON"),
        "{}",
        reply.answer
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn chat_remembers_what_the_agent_did() {
    let dir = model_dir("shared-agent-history");
    let mut e = engine(&dir, Some(dir.clone()));
    let fresh = e.chat("fresh", "Say hello").unwrap();
    e.agent("after", "Скільки буде 2350*17/100?").unwrap();
    let after = e.chat("after", "Say hello").unwrap();
    assert!(after.stats.context_tokens > fresh.stats.context_tokens);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn edited_message_replaces_the_old_turns() {
    let dir = model_dir("rewind");
    let mut e = engine(&dir, Some(dir.clone()));
    let texts = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    for model in [Some("chat"), Some(kerno::models::BUILTIN)] {
        // Довжина контексту показує, що саме модель бачила перед відповіддю.
        let prompt = |r: &kerno::pipeline::ChatReply| r.stats.context_tokens - r.stats.generated_tokens;
        let alone = prompt(&e.chat_with("alone", "Second question", model).unwrap());
        e.chat_with("u", "First", model).unwrap();
        e.chat_with("u", "And one more", model).unwrap();
        // «lost» завершилося помилкою, тож в історії сервера його немає.
        e.rewind("u", &texts(&["First", "And one more", "lost"]), "Second question");
        assert_eq!(prompt(&e.chat_with("u", "Second question", model).unwrap()), alone);
        e.rewind("u", &texts(&["Second question"]), "Second question");
        assert_eq!(prompt(&e.chat_with("u", "Second question", model).unwrap()), alone, "інша відповідь на те саме");
        e.rewind("u", &texts(&["not in history"]), "x");
        assert!(prompt(&e.chat_with("u", "Second question", model).unwrap()) > alone, "решта розмови лишилася");
        e.end_session("u").unwrap();
        e.end_session("alone").unwrap();
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn switching_backends_retains_chat_history_and_can_reset_it() {
    let dir = model_dir("shared-backend-history");
    let mut e = engine(&dir, Some(dir.clone()));
    let builtin = Some(kerno::models::BUILTIN);
    let question = "Say hello";
    let native_seed = e.chat_with("native", "Hello from the hybrid model", builtin).unwrap();
    assert!(native_seed.model.is_none());
    let after_native = e.chat("native", question).unwrap();
    let fresh_hf = e.chat("fresh-hf", question).unwrap();
    assert!(after_native.model.is_some());
    assert!(after_native.stats.context_tokens > fresh_hf.stats.context_tokens);

    let after_hf = e.chat_with("fresh-hf", question, builtin).unwrap();
    let fresh_native = e.chat_with("fresh-native", question, builtin).unwrap();
    assert!(after_hf.stats.context_tokens > fresh_native.stats.context_tokens);
    e.end_session("fresh-hf").unwrap();
    let reset = e.chat_with("fresh-hf", question, builtin).unwrap();
    assert_eq!(reset.stats.context_tokens, fresh_native.stats.context_tokens);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn chat_warns_about_cut_reply_and_cut_request() {
    let dir = model_dir("cut");
    let mut e = engine_ctx(&dir.join("data"), Some(dir.clone()), 64);
    // Невчена модель не закінчує відповідь сама: її обриває ліміт.
    let r = e.chat("u", "Hi").unwrap();
    assert_eq!(r.stats.generated_tokens, 16);
    assert!(r.stats.prefill_tokens > 0 && r.stats.tokens_per_second.unwrap() > 0.0);
    assert!(r.stats.prefill_millis + r.stats.generation_millis <= r.stats.millis);
    assert!(r.warnings.len() == 1 && r.warnings[0].contains("16 токенів"), "{:?}", r.warnings);
    let r = e.chat("u2", &"x".repeat(200)).unwrap();
    assert!(r.warnings[0].contains("не вмістився"), "{:?}", r.warnings);
}

#[test]
fn reply_limit_leaves_half_of_a_small_context_to_the_request() {
    let dir = model_dir("half");
    let mut e = engine_ctx(&dir.join("data"), Some(dir.clone()), 24);
    let r = e.chat("u", "Hi").unwrap();
    assert_eq!(r.stats.generated_tokens, 12);
    assert!(r.warnings[0].contains("перших 6 із 18"), "{:?}", r.warnings);
}

/// «Стоп» зупиняє саму модель, а не лише показ: інакше вона дописувала б відповідь до кінця,
/// і наступне повідомлення чекало б на неї.
#[test]
fn stopping_a_chat_reply_stops_the_model() {
    use std::{cell::Cell, rc::Rc};
    let tmp = tempfile::tempdir().unwrap();
    let mut e = engine(tmp.path(), Some(model_dir("stop-chat")));
    let full = e.chat("u", "Привіт").unwrap();
    assert!(full.stats.generated_tokens > 2, "{}", full.stats.generated_tokens);

    let wrote = Rc::new(Cell::new(false));
    let seen = Rc::clone(&wrote);
    let cut = kerno::progress::with_stream(
        move |event| seen.set(seen.get() || event["kind"] == "text"),
        move || wrote.get(),
        || e.chat("v", "Привіт"),
    ).unwrap();
    assert_eq!(cut.stats.generated_tokens, 1);
    assert!(cut.warnings.is_empty(), "{:?}", cut.warnings);

    // Поки модель читає запит, показувати ще нічого, тож відповіді немає зовсім.
    assert!(kerno::progress::with_stream(|_| {}, || true, || e.chat("w", "Привіт")).is_err());
    assert!(e.chat("v", "Ще раз").is_ok());
}

/// Правила чату йдуть з кожним запитом, якщо контекст достатній, і читаються лише раз.
#[test]
fn chat_rules_are_read_once_and_skipped_in_a_small_context() {
    let tmp = tempfile::tempdir().unwrap();
    let hf = model_dir("chat-rules");
    let read = |e: &mut Engine, text: &str| e.chat("u", text).unwrap().stats.prefill_tokens;
    let mut small = engine_ctx(&tmp.path().join("small"), Some(hf.clone()), 1024);
    let bare = read(&mut small, "Say hello");
    let mut e = engine(&tmp.path().join("large"), Some(hf.clone()));
    assert!(read(&mut e, "Say hello") > bare + 200);
    assert!(read(&mut e, "Say hello") < 100, "правила мають братися з кешу");
    let _ = std::fs::remove_dir_all(hf);
}

/// На прості питання про себе відповідає програма, а модель отримує довідку лише тоді, коли питають про Kerno.
#[test]
fn kerno_knows_itself_and_pays_for_it_only_when_asked() {
    let work = std::env::temp_dir().join(format!("kerno-about-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    let hf = model_dir("about");
    let model = hf.file_name().unwrap().to_string_lossy().into_owned();
    // У малому контексті немає загальних правил чату, тож видно ціну самої довідки.
    let mut e = engine_ctx(&work, Some(hf.clone()), 1024);

    let r = e.chat("u~a", "Яка ти модель?").unwrap();
    assert!(r.reply.contains("Kerno") && r.reply.contains(&model), "{}", r.reply);
    assert_eq!((r.stats.generated_tokens, r.stats.prefill_tokens, r.turn_id), (0, 0, None));

    let read = |e: &mut Engine, chat: &str, text: &str| e.chat(chat, text).unwrap().stats.prefill_tokens;
    let plain = read(&mut e, "u~b", "Who is he??");
    let about = read(&mut e, "u~c", "Who are you?");
    assert!(plain < 40, "у звичайному запиті немає довідки: {plain}");
    assert!(about > plain + 40, "{about} проти {plain}");
    // Відповідь програми лишається в діалозі, тож модель розуміє уточнення.
    assert!(read(&mut e, "u~a", "Who is he??") > plain);
    for dir in [work, hf] {
        std::fs::remove_dir_all(dir).ok();
    }
}
