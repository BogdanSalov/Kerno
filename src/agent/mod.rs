//! Агент: цикл ReAct «подумай → дій → подивись на результат → повтори».
//!
//! 1. Модель бачить опис інструментів і на кожному кроці відповідає одним JSON-об'єктом:
//!    `{"thought": "...", "tool": "calc", "args": {...}}` або `{"thought": "...", "answer": "..."}`.
//! 2. Генерація обмежена граматикою JSON ([`grammar`]): недопустимі токени відкидаються до
//!    семплінгу, тож навіть мала модель не ламає формат.
//! 3. Сервер виконує інструмент ([`tools`]), додає результат у контекст як `Observation` і знову
//!    викликає модель, доки вона не дасть відповідь або не вичерпається ліміт кроків чи часу.
//! 4. Небезпечні дії чекають підтвердження користувача; файли живуть у пісочниці; кожен крок
//!    повертається в чат для показу.
//!
//! Модель абстрагована трейтом [`Llm`]: у сервері це готова HF-модель ([`HfLlm`]),
//! у тестах — сценарій.

pub mod calc;
pub mod code;
pub mod grammar;
pub mod tasks;
pub mod tools;

use std::time::{Duration, Instant};

use anyhow::Result;
use serde::Serialize;
use serde_json::Value;

use crate::hf::{HfModel, HfState, HfTokenizer, Sampling};
use crate::tensor::Rng;
use grammar::JsonGrammar;
use tasks::Task;
use tools::{clip, run_tool, ToolEnv, ToolOutcome, ToolSpec, MAX_OBSERVATION};

/// Початок кожної відповіді агента: модель одразу пише думку, а не довільний текст.
pub const STEP_PREFIX: &str = "{\"thought\": \"";

#[derive(Clone, Debug)]
pub struct Limits {
    /// Максимум викликів моделі за один запуск.
    pub max_steps: usize,
    /// Максимум часу на один запуск (без очікування підтвердження).
    pub max_time: Duration,
    /// Максимум токенів у відповіді моделі на одному кроці.
    pub max_step_tokens: usize,
    /// Виконувати небезпечні дії без підтвердження.
    pub auto_approve: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_steps: 8,
            max_time: Duration::from_secs(180),
            max_step_tokens: 256,
            auto_approve: false,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct AgentStep {
    pub n: usize,
    pub thought: String,
    pub tool: Option<String>,
    pub args: Option<Value>,
    pub observation: Option<String>,
    /// Інструмент відпрацював без помилки.
    pub ok: bool,
    pub answer: Option<String>,
    /// Сирий JSON від моделі.
    pub raw: String,
    pub tokens: usize,
    pub millis: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum AgentStatus {
    /// Модель дала фінальну відповідь.
    Answered,
    /// Чекаємо підтвердження небезпечної дії.
    NeedsConfirmation,
    StepLimit,
    TimeLimit,
    Error,
}

#[derive(Clone, Debug, Serialize)]
pub struct PendingAction {
    pub run_id: String,
    pub tool: String,
    pub args: Value,
    pub description: String,
}

/// Стан одного завдання агента; зберігається між запитами, поки чекає підтвердження.
#[derive(Clone, Debug)]
pub struct AgentRun {
    pub id: String,
    pub task: String,
    pub messages: Vec<(String, String)>,
    pub steps: Vec<AgentStep>,
    pub pending: Option<(String, Value, String)>,
    pub tokens: usize,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AgentReply {
    pub run_id: String,
    /// Id репліки в журналі (для 👍/👎), коли завдання завершене.
    pub turn_id: Option<String>,
    pub status: AgentStatus,
    pub answer: String,
    pub steps: Vec<AgentStep>,
    pub pending: Option<PendingAction>,
    /// Прострочені задачі й задачі з терміном у найближчі 24 години.
    pub reminders: Vec<Task>,
    pub generated_tokens: usize,
    pub millis: u128,
    /// Яка модель виконувала завдання.
    pub model: Option<String>,
}

/// Мовна модель, яка робить один крок агента: повертає JSON-текст і кількість токенів.
pub trait Llm {
    fn step(&mut self, messages: &[(String, String)]) -> Result<(String, usize)>;
}

/// Системний промпт: формат, інструменти, приклад. Англійською, бо так малі моделі
/// краще тримають формат; відповідь користувачу — його мовою.
pub fn system_prompt(specs: &[ToolSpec], now: &str, context: &str, plan: bool) -> String {
    let mut s = format!(
        "You are Kerno, a helpful assistant that solves tasks step by step using tools.\n\
         Current date and time: {now}.\n\n\
         On every turn reply with exactly ONE JSON object and nothing else, in one of two forms:\n\
         {{\"thought\": \"short reasoning\", \"tool\": \"tool_name\", \"args\": {{...}}}}\n\
         {{\"thought\": \"short reasoning\", \"answer\": \"final answer for the user\"}}\n\n\
         After a tool call you get a message starting with \"Observation\" that contains the result. \
         Use tools for calculations, dates, tasks, files and fresh facts; never invent tool results. \
         When you have enough information, give the answer. \
         Write the answer in the same language as the user's request.\n\nTools:\n"
    );
    for t in specs {
        s.push_str(&format!("- {} {}: {}\n", t.name, t.args, t.description));
    }
    if specs.iter().any(|t| t.code) {
        s.push_str(
            "\nCode tasks: locate code with code_search or code_tree, look at the exact text with code_read, \
             change it with code_edit using a small unique old fragment (copied exactly, without line numbers), \
             then run the tests or the compiler with run and fix the errors until they pass. \
             Never claim that code works without running it. Keep edits minimal.\n\
             Example:\nUser: тест test_add падає, виправ\n\
             {\"thought\": \"Run tests to see the failure\", \"tool\": \"run\", \"args\": {\"command\": \"cargo test\"}}\n\
             Observation (run): ... assertion failed: add(2, 2) == 4 ... src/lib.rs\n\
             {\"thought\": \"Find add\", \"tool\": \"code_search\", \"args\": {\"pattern\": \"fn add\"}}\n\
             Observation (code_search): src/lib.rs:1: pub fn add(a: i32, b: i32) -> i32 {\n\
             {\"thought\": \"Read it\", \"tool\": \"code_read\", \"args\": {\"path\": \"src/lib.rs\", \"start\": 1, \"end\": 5}}\n\
             Observation (code_read): src/lib.rs ... 2|     a - b\n\
             {\"thought\": \"Wrong operator\", \"tool\": \"code_edit\", \"args\": {\"path\": \"src/lib.rs\", \"old\": \"    a - b\", \"new\": \"    a + b\"}}\n\
             Observation (code_edit): готово ...\n\
             {\"thought\": \"Check\", \"tool\": \"run\", \"args\": {\"command\": \"cargo test\"}}\n\
             Observation (run): код виходу 0 ...\n\
             {\"thought\": \"Tests pass\", \"answer\": \"Виправив add у src/lib.rs (було a - b), тести проходять.\"}\n",
        );
    }
    if plan {
        s.push_str("\nThe task is complex: in the first thought write a short numbered plan, then follow it.\n");
    }
    s.push_str(
        "\nExample:\nUser: Скільки буде 17% від 2350? Нагадай мені завтра оплатити рахунок.\n\
         {\"thought\": \"Need arithmetic\", \"tool\": \"calc\", \"args\": {\"expr\": \"2350*17/100\"}}\n\
         Observation (calc): 2350*17/100 = 399.5\n\
         {\"thought\": \"Now add the reminder\", \"tool\": \"task_add\", \"args\": {\"title\": \"Оплатити рахунок\", \"due\": \"завтра\"}}\n\
         Observation (task_add): додано #1 Оплатити рахунок (термін ...)\n\
         {\"thought\": \"Both done\", \"answer\": \"17% від 2350 — це 399.5. Нагадування «Оплатити рахунок» додано на завтра.\"}\n",
    );
    if !context.is_empty() {
        s.push('\n');
        s.push_str(context);
    }
    s
}

impl AgentRun {
    pub fn new(id: String, system: String, task: &str) -> Self {
        AgentRun {
            id,
            task: task.to_string(),
            messages: vec![("system".into(), system), ("user".into(), task.to_string())],
            steps: vec![],
            pending: None,
            tokens: 0,
            error: None,
        }
    }

    fn observe(&mut self, tool: &str, obs: String) {
        if let Some(s) = self.steps.last_mut() {
            s.observation = Some(obs.clone());
        }
        self.messages.push((
            "user".into(),
            format!("Observation ({tool}):\n{}", clip(&obs, MAX_OBSERVATION)),
        ));
    }

    /// Фінальна відповідь, або пояснення, чому її немає.
    pub fn answer(&self, status: AgentStatus) -> String {
        if let Some(a) = self.steps.iter().rev().find_map(|s| s.answer.clone()) {
            return a;
        }
        match status {
            AgentStatus::NeedsConfirmation => "Потрібне ваше підтвердження, щоб продовжити.".into(),
            AgentStatus::StepLimit => format!(
                "Не вдалося завершити завдання: вичерпано ліміт кроків ({}). Останній результат: {}",
                self.steps.len(),
                self.steps
                    .iter()
                    .rev()
                    .find_map(|s| s.observation.clone())
                    .unwrap_or_else(|| "немає".into())
            ),
            AgentStatus::TimeLimit => "Вичерпано ліміт часу на завдання.".into(),
            AgentStatus::Error => format!(
                "Помилка агента: {}",
                self.error.clone().unwrap_or_else(|| "невідома".into())
            ),
            AgentStatus::Answered => String::new(),
        }
    }

    /// Продовжує після рішення користувача щодо небезпечної дії.
    pub fn resolve_pending(&mut self, env: &mut ToolEnv, approve: bool) -> Result<()> {
        let (tool, args, _) = self
            .pending
            .take()
            .ok_or_else(|| anyhow::anyhow!("немає дії, що чекає підтвердження"))?;
        let (obs, ok) = if approve {
            match run_tool(env, &tool, &args, true) {
                Ok(ToolOutcome::Done(s)) => (s, true),
                Ok(ToolOutcome::NeedsConfirm(d)) => {
                    (format!("Error: still needs confirmation: {d}"), false)
                }
                Err(e) => (format!("Error: {e:#}"), false),
            }
        } else {
            (
                "The user DENIED this action. Do not retry it; continue without it or explain in the answer."
                    .to_string(),
                false,
            )
        };
        if let Some(s) = self.steps.last_mut() {
            s.ok = ok;
        }
        self.observe(&tool, obs);
        Ok(())
    }

    /// Головний цикл: кроки моделі й виконання інструментів.
    pub fn drive(&mut self, llm: &mut dyn Llm, env: &mut ToolEnv, limits: &Limits) -> AgentStatus {
        let t0 = Instant::now();
        loop {
            if self.steps.len() >= limits.max_steps {
                return AgentStatus::StepLimit;
            }
            if t0.elapsed() > limits.max_time {
                return AgentStatus::TimeLimit;
            }
            let ts = Instant::now();
            let (raw, tokens) = match llm.step(&self.messages) {
                Ok(r) => r,
                Err(e) => {
                    self.error = Some(format!("{e:#}"));
                    return AgentStatus::Error;
                }
            };
            self.tokens += tokens;
            self.messages.push(("assistant".into(), raw.clone()));
            let mut step = AgentStep {
                n: self.steps.len() + 1,
                thought: String::new(),
                tool: None,
                args: None,
                observation: None,
                ok: false,
                answer: None,
                raw: raw.clone(),
                tokens,
                millis: 0,
            };
            let parsed: Option<Value> = serde_json::from_str(&raw).ok();
            let v = parsed.unwrap_or(Value::Null);
            step.thought = v
                .get("thought")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let answer = v.get("answer").filter(|a| !a.is_null()).map(|a| match a {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            });
            let tool = v.get("tool").and_then(Value::as_str).map(str::to_string);
            if let (Some(a), None) = (&answer, &tool) {
                step.answer = Some(a.clone());
                step.ok = true;
                step.millis = ts.elapsed().as_millis();
                self.steps.push(step);
                return AgentStatus::Answered;
            }
            let Some(tool) = tool else {
                step.millis = ts.elapsed().as_millis();
                self.steps.push(step);
                self.observe(
                    "format",
                    "Error: the reply must be a JSON object with \"tool\" and \"args\", or with \"answer\".".into(),
                );
                continue;
            };
            let args = match v.get("args") {
                Some(a @ Value::Object(_)) => a.clone(),
                None | Some(Value::Null) => Value::Object(Default::default()),
                Some(other) => serde_json::json!({ "value": other }),
            };
            step.tool = Some(tool.clone());
            step.args = Some(args.clone());
            let res = run_tool(env, &tool, &args, limits.auto_approve);
            step.millis = ts.elapsed().as_millis();
            self.steps.push(step);
            match res {
                Ok(ToolOutcome::Done(obs)) => {
                    self.steps.last_mut().unwrap().ok = true;
                    self.observe(&tool, obs);
                }
                Ok(ToolOutcome::NeedsConfirm(desc)) => {
                    self.pending = Some((tool, args, desc));
                    return AgentStatus::NeedsConfirmation;
                }
                Err(e) => self.observe(&tool, format!("Error: {e:#}")),
            }
        }
    }

    pub fn pending_action(&self) -> Option<PendingAction> {
        self.pending.as_ref().map(|(tool, args, d)| PendingAction {
            run_id: self.id.clone(),
            tool: tool.clone(),
            args: args.clone(),
            description: d.clone(),
        })
    }
}

// ---------------------------------------------------------------- constrained decoding

/// Семплінг лише серед токенів, які лишають текст валідним префіксом JSON.
/// Повертає токен і новий стан граматики; None — жоден токен не підходить.
pub fn sample_constrained(
    logits: &[f32],
    s: &Sampling,
    rng: &mut Rng,
    g: &JsonGrammar,
    vocab: &[Vec<u8>],
) -> Option<(u32, JsonGrammar)> {
    let n = logits.len().min(vocab.len());
    if n == 0 {
        return None;
    }
    let need = if s.temperature <= 0.0 {
        1
    } else {
        s.top_k.max(1)
    };
    let cmp = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
    let mut idx: Vec<u32> = (0..n as u32).collect();
    let mut found: Vec<(u32, JsonGrammar)> = Vec::with_capacity(need);
    let (mut start, mut window) = (0usize, 256usize.min(n));
    // Переглядаємо кандидатів від найімовірніших, вікнами: зазвичай вистачає першого.
    while found.len() < need && start < n {
        let rest = &mut idx[start..];
        let w = window.min(rest.len());
        if w < rest.len() {
            rest.select_nth_unstable_by(w - 1, cmp);
        }
        rest[..w].sort_by(cmp);
        for &t in &rest[..w] {
            if let Some(g2) = g.accepts(&vocab[t as usize]) {
                found.push((t, g2));
                if found.len() >= need {
                    break;
                }
            }
        }
        start += w;
        window = window.saturating_mul(8);
    }
    if found.is_empty() {
        return None;
    }
    if s.temperature <= 0.0 || found.len() == 1 {
        return found.into_iter().next();
    }
    let m = logits[found[0].0 as usize];
    let mut p: Vec<f32> = found
        .iter()
        .map(|(t, _)| ((logits[*t as usize] - m) / s.temperature).exp())
        .collect();
    let sum: f32 = p.iter().sum();
    let mut cum = 0.0;
    let mut cut = p.len();
    for (i, v) in p.iter_mut().enumerate() {
        *v /= sum;
        cum += *v;
        if cum >= s.top_p {
            cut = i + 1;
            break;
        }
    }
    let total: f32 = p[..cut].iter().sum();
    let mut r = rng.uniform() * total;
    let mut pick = cut - 1;
    for (i, v) in p[..cut].iter().enumerate() {
        r -= v;
        if r <= 0.0 {
            pick = i;
            break;
        }
    }
    found.into_iter().nth(pick)
}

/// Генерує один JSON-об'єкт: `prefix` уже «написаний» за модель, далі — з граматикою.
/// `next_logits(None)` повертає логіти після промпту, `next_logits(Some(t))` — після токена t.
pub fn generate_json(
    mut next_logits: impl FnMut(Option<u32>) -> Vec<f32>,
    vocab: &[Vec<u8>],
    sampling: &Sampling,
    rng: &mut Rng,
    prefix: &str,
    max_tokens: usize,
) -> (String, usize) {
    let mut g = JsonGrammar::new();
    let mut out = prefix.as_bytes().to_vec();
    assert!(g.feed_all(&out), "префікс має бути валідним JSON");
    let mut logits = next_logits(None);
    let mut n = 0;
    while n < max_tokens && !g.is_done() {
        let Some((t, g2)) = sample_constrained(&logits, sampling, rng, &g, vocab) else {
            break;
        };
        g = g2;
        out.extend_from_slice(&vocab[t as usize]);
        n += 1;
        if g.is_done() {
            break;
        }
        logits = next_logits(Some(t));
    }
    if !g.is_done() {
        out.extend(g.closing_suffix());
    }
    (String::from_utf8_lossy(&out).into_owned(), n)
}

/// Крок агента на готовій HF-моделі з кешем K/V між кроками.
pub struct HfLlm<'a> {
    pub model: &'a HfModel,
    pub tok: &'a HfTokenizer,
    pub state: &'a mut HfState,
    pub rng: &'a mut Rng,
    pub vocab: &'a [Vec<u8>],
    pub sampling: Sampling,
    pub max_tokens: usize,
    /// LoRA-адаптер користувача для цієї моделі (None — базова модель).
    pub lora: Option<&'a crate::hf_lora::HfLora>,
}

impl Llm for HfLlm<'_> {
    fn step(&mut self, messages: &[(String, String)]) -> Result<(String, usize)> {
        let max_ctx = self.model.cfg.max_ctx;
        // Якщо не влазить у контекст, скорочуємо найстаріші результати інструментів.
        let mut msgs = messages.to_vec();
        let ids = loop {
            let text = self.tok.render(&msgs)? + STEP_PREFIX;
            let ids = self.tok.encode(&text)?;
            if ids.len() + self.max_tokens <= max_ctx {
                break ids;
            }
            let Some(m) = msgs.iter_mut().skip(2).find(|m| {
                m.0 == "user" && m.1.starts_with("Observation") && !m.1.ends_with("[скорочено]")
            }) else {
                anyhow::bail!("завдання не влазить у контекст моделі ({max_ctx} токенів)");
            };
            let head: String = m.1.chars().take(120).collect();
            m.1 = format!("{head} …[скорочено]");
        };
        let lcp = self
            .state
            .tokens
            .iter()
            .zip(&ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(ids.len() - 1);
        self.state.truncate(lcp, self.model.kv_dim());
        let (model, state, lora) = (self.model, &mut *self.state, self.lora);
        let ids_tail = &ids[lcp..];
        let stop_at = max_ctx;
        let (text, n) = generate_json(
            |t| match t {
                None => model.feed_lora(state, ids_tail, lora),
                Some(t) if state.pos() < stop_at => model.feed_lora(state, &[t], lora),
                Some(_) => vec![f32::NEG_INFINITY; model.cfg.vocab],
            },
            self.vocab,
            &self.sampling,
            self.rng,
            STEP_PREFIX,
            self.max_tokens,
        );
        Ok((text, n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::MemoryStore;
    use chrono::Local;
    use std::path::Path;
    use std::time::Duration;

    struct Script(Vec<&'static str>);

    impl Llm for Script {
        fn step(&mut self, _m: &[(String, String)]) -> Result<(String, usize)> {
            anyhow::ensure!(!self.0.is_empty(), "сценарій закінчився");
            Ok((self.0.remove(0).to_string(), 1))
        }
    }

    fn env<'a>(dir: &Path, mem: &'a mut MemoryStore) -> ToolEnv<'a> {
        ToolEnv {
            memory: mem,
            web: None,
            sandbox: dir.join("files"),
            tasks_path: dir.join("tasks.json"),
            now: Local::now(),
            code: None,
        }
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("kerno-agent-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn react_loop_calls_tools_then_answers() {
        let dir = tmp("loop");
        let mut mem = MemoryStore::new(64);
        let mut e = env(&dir, &mut mem);
        let mut llm = Script(vec![
            r#"{"thought": "calc", "tool": "calc", "args": {"expr": "2350*17/100"}}"#,
            r#"{"thought": "oops", "tool": "nope", "args": {}}"#,
            r#"not json"#,
            r#"{"thought": "done", "answer": "399.5"}"#,
        ]);
        let mut run = AgentRun::new("r1".into(), "sys".into(), "task");
        let st = run.drive(&mut llm, &mut e, &Limits::default());
        assert_eq!(st, AgentStatus::Answered);
        assert_eq!(run.answer(st), "399.5");
        assert_eq!(run.steps.len(), 4);
        assert!(run.steps[0].ok);
        assert_eq!(
            run.steps[0].observation.as_deref(),
            Some("2350*17/100 = 399.5")
        );
        assert!(
            !run.steps[1].ok
                && run.steps[1]
                    .observation
                    .as_ref()
                    .unwrap()
                    .contains("невідомий")
        );
        assert!(run.steps[2]
            .observation
            .as_ref()
            .unwrap()
            .contains("must be a JSON"));
        // system, user, а далі пари assistant/observation і фінальна відповідь
        assert_eq!(run.messages.len(), 2 + 3 * 2 + 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn step_limit_and_confirmation() {
        let dir = tmp("confirm");
        let mut mem = MemoryStore::new(64);
        let mut e = env(&dir, &mut mem);
        let call = r#"{"thought": "t", "tool": "now", "args": {}}"#;
        let mut llm = Script(vec![call; 10]);
        let mut run = AgentRun::new("r".into(), "s".into(), "t");
        let lim = Limits {
            max_steps: 3,
            ..Default::default()
        };
        assert_eq!(run.drive(&mut llm, &mut e, &lim), AgentStatus::StepLimit);
        assert_eq!(run.steps.len(), 3);

        std::fs::create_dir_all(dir.join("files")).unwrap();
        std::fs::write(dir.join("files/a.md"), "old").unwrap();
        let mut llm = Script(vec![
            r#"{"thought": "w", "tool": "write_file", "args": {"path": "a.md", "content": "new"}}"#,
            r#"{"thought": "ok", "answer": "готово"}"#,
            r#"{"thought": "w", "tool": "delete_file", "args": {"path": "a.md"}}"#,
            r#"{"thought": "ok", "answer": "не видалено"}"#,
        ]);
        let mut run = AgentRun::new("r2".into(), "s".into(), "t");
        assert_eq!(
            run.drive(&mut llm, &mut e, &Limits::default()),
            AgentStatus::NeedsConfirmation
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("files/a.md")).unwrap(),
            "old"
        );
        assert!(run
            .pending_action()
            .unwrap()
            .description
            .contains("Перезаписати"));
        run.resolve_pending(&mut e, true).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.join("files/a.md")).unwrap(),
            "new"
        );
        assert_eq!(
            run.drive(&mut llm, &mut e, &Limits::default()),
            AgentStatus::Answered
        );
        assert_eq!(run.answer(AgentStatus::Answered), "готово");

        let mut run = AgentRun::new("r3".into(), "s".into(), "t");
        assert_eq!(
            run.drive(&mut llm, &mut e, &Limits::default()),
            AgentStatus::NeedsConfirmation
        );
        run.resolve_pending(&mut e, false).unwrap();
        assert!(dir.join("files/a.md").exists());
        assert!(run.messages.last().unwrap().1.contains("DENIED"));
        assert_eq!(
            run.drive(&mut llm, &mut e, &Limits::default()),
            AgentStatus::Answered
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Сценарій розробника: тест падає → пошук → правка з підтвердженням → тести зелені.
    #[test]
    fn code_fix_loop_on_real_cargo_project() {
        let dir = tmp("code");
        let proj = dir.join("calc");
        std::fs::create_dir_all(proj.join("src")).unwrap();
        std::fs::write(
            proj.join("Cargo.toml"),
            "[package]\nname = \"calc\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n",
        )
        .unwrap();
        std::fs::write(
            proj.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n\n#[test]\nfn test_add() {\n    assert_eq!(add(2, 2), 4);\n}\n",
        )
        .unwrap();
        let code = super::code::CodeConfig::new(&proj, &[], Duration::from_secs(120)).unwrap();
        let mut mem = MemoryStore::new(64);
        let mut e = env(&dir, &mut mem);
        e.code = Some(&code);
        let mut llm = Script(vec![
            r#"{"thought": "run tests", "tool": "run", "args": {"command": "cargo test --offline"}}"#,
            r#"{"thought": "find", "tool": "code_search", "args": {"pattern": "fn add"}}"#,
            r#"{"thought": "read", "tool": "code_read", "args": {"path": "src/lib.rs", "start": 1, "end": 3}}"#,
            r#"{"thought": "fix", "tool": "code_edit", "args": {"path": "src/lib.rs", "old": "    a - b", "new": "    a + b"}}"#,
            r#"{"thought": "check", "tool": "run", "args": {"command": "cargo test --offline"}}"#,
            r#"{"thought": "ok", "answer": "Виправлено"}"#,
        ]);
        let mut run = AgentRun::new("c".into(), "s".into(), "fix test");
        let lim = Limits::default();
        assert_eq!(
            run.drive(&mut llm, &mut e, &lim),
            AgentStatus::NeedsConfirmation
        );
        let obs = |i: usize, run: &AgentRun| run.steps[i].observation.clone().unwrap_or_default();
        assert!(obs(0, &run).contains("код виходу 101"), "{}", obs(0, &run));
        assert!(obs(0, &run).contains("test_add"), "{}", obs(0, &run));
        assert_eq!(
            obs(1, &run),
            "src/lib.rs:1: pub fn add(a: i32, b: i32) -> i32 {"
        );
        let p = run.pending_action().unwrap();
        assert!(p.description.contains("-     a - b") && p.description.contains("+     a + b"));
        run.resolve_pending(&mut e, true).unwrap();
        assert_eq!(run.drive(&mut llm, &mut e, &lim), AgentStatus::Answered);
        assert!(obs(4, &run).contains("код виходу 0"), "{}", obs(4, &run));
        assert!(std::fs::read_to_string(proj.join("src/lib.rs"))
            .unwrap()
            .contains("a + b"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Навіть випадкові логіти з граматикою дають валідний JSON.
    #[test]
    fn constrained_generation_always_valid_json() {
        let pieces: Vec<&str> = vec![
            "{", "}", "\"", "thought", "\": \"", "tool", "answer", ":", ",", " ", "\n", "a", "б",
            "1", "0", ".", "e", "-", "[", "]", "true", "nul", "l", "\\", "n", "u", "\"}", "x\"",
            "calc", "\": ", "{\"", "<eos>",
        ];
        let mut vocab: Vec<Vec<u8>> = pieces.iter().map(|p| p.as_bytes().to_vec()).collect();
        vocab.push(vec![]); // спецтокен: ніколи не обирається
        let mut rng = Rng::new(7);
        for seed in 0..200u64 {
            let mut r = Rng::new(seed);
            let s = Sampling {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 8,
                repetition_penalty: 1.0,
            };
            let (text, _) = generate_json(
                |_| (0..vocab.len()).map(|_| r.normal() * 3.0).collect(),
                &vocab,
                &s,
                &mut rng,
                STEP_PREFIX,
                40,
            );
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert!(v.get("thought").is_some(), "{text}");
        }
    }
}
