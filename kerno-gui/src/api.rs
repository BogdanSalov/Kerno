//! HTTP-клієнт до сервера Kerno. Усі запити блокуючі й виконуються у фонових потоках,
//! результат повертається в UI через канал.

use std::io::{BufRead, BufReader};
use std::sync::mpsc::Sender;
use std::time::Duration;

use serde_json::{json, Value};

/// Відповіді фонових запитів.
pub enum Event {
    Progress { chat: String, idx: usize, event: Value },
    Chat { chat: String, idx: usize, res: Result<Value, String> },
    /// Відповідь агента (нове завдання або продовження після підтвердження).
    Agent { chat: String, idx: usize, res: Result<Value, String> },
    Tasks(Result<Value, String>),
    /// Дія із задачами з бічної панелі (додати, виконати).
    TaskAction(Result<Value, String>),
    SessionEnd { chat: String, res: Result<Value, String> },
    MemoryCleared(Result<Value, String>),
    Facts(Result<Value, String>),
    Adapters(String, String, Result<Value, String>),
    Info(Result<Value, String>),
    Feedback { chat: String, idx: usize, what: Feedback, res: Result<Value, String> },
    Rollback(Result<Value, String>),
    Health(Result<String, String>),
    TestConn(String, Result<String, String>),
    /// Перевірка workspace чату на сервері.
    Workspace { chat: String, res: Result<Value, String> },
    /// Список моделей сервера.
    Models(Result<Value, String>),
    /// Результат перемикання моделі.
    ModelSelected { name: String, res: Result<Value, String> },
}

#[derive(Clone)]
pub enum Feedback {
    Rating(i8),
    Correction(String),
}

#[derive(Clone)]
pub struct Client {
    base: String,
    agent: ureq::Agent,
    timeout: Duration,
}

impl Client {
    pub fn new(base: &str, timeout_secs: u64) -> Self {
        let timeout = Duration::from_secs(timeout_secs.max(1));
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .http_status_as_error(false)
            .build()
            .into();
        Self { base: normalize_base(base), agent, timeout }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    fn handle(resp: Result<ureq::http::Response<ureq::Body>, ureq::Error>) -> Result<Value, String> {
        let mut resp = resp.map_err(|e| format!("немає з'єднання з сервером: {e}"))?;
        let status = resp.status();
        let text = resp.body_mut().read_to_string().map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        if !status.is_success() {
            let msg = v.get("error").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| {
                if text.trim().is_empty() { status.to_string() } else { format!("{status}: {}", text.trim()) }
            });
            return Err(msg);
        }
        Ok(v)
    }

    pub fn get(&self, path: &str) -> Result<Value, String> {
        Self::handle(self.agent.get(&self.url(path)).call())
    }

    pub fn delete(&self, path: &str) -> Result<Value, String> {
        Self::handle(self.agent.delete(&self.url(path)).call())
    }

    pub fn post(&self, path: &str, body: &Value) -> Result<Value, String> {
        Self::handle(self.agent.post(&self.url(path)).send_json(body))
    }

    pub fn health(&self) -> Result<String, String> {
        let mut resp = self.agent.get(&self.url("/health")).call().map_err(|e| format!("немає з'єднання: {e}"))?;
        let text = resp.body_mut().read_to_string().map_err(|e| e.to_string())?;
        if resp.status().is_success() { Ok(text.trim().to_string()) } else { Err(format!("{}: {}", resp.status(), text.trim())) }
    }

    fn stream_reply(&self, path: &str, body: &Value, mut update: impl FnMut(Value)) -> Result<Value, String> {
        let response = self.agent.post(&self.url(path))
            .header("Accept", "application/x-ndjson")
            .config()
            // Progress streams can outlast ordinary requests. A live server sends heartbeats.
            .timeout_global(None)
            .timeout_resolve(Some(self.timeout))
            .timeout_connect(Some(self.timeout))
            .timeout_send_request(Some(self.timeout))
            .timeout_send_body(Some(self.timeout))
            .timeout_recv_response(Some(self.timeout))
            .timeout_per_read(Some(self.timeout))
            .build()
            .send_json(body);
        let mut response = response.map_err(|e| match e {
            ureq::Error::Timeout(_) => format!("Сервер не почав відповідати за {} с.", self.timeout.as_secs()),
            _ => format!("немає з’єднання з сервером: {e}"),
        })?;
        if !response.status().is_success()
            || response.headers().get("content-type").and_then(|v| v.to_str().ok()) != Some("application/x-ndjson")
        {
            return Self::handle(Ok(response));
        }
        for line in BufReader::new(response.body_mut().as_reader()).lines() {
            let line = line.map_err(|e| {
                let timed_out = e.kind() == std::io::ErrorKind::TimedOut
                    || matches!(e.get_ref().and_then(|inner| inner.downcast_ref::<ureq::Error>()), Some(ureq::Error::Timeout(_)));
                if timed_out {
                    format!("Сервер не надсилав оновлень протягом {} с.", self.timeout.as_secs())
                } else {
                    e.to_string()
                }
            })?;
            let event: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            match event["kind"].as_str() {
                Some("heartbeat") => {}
                Some("result") => return Ok(event["result"].clone()),
                Some("error") => return Err(event["text"].as_str().unwrap_or("Помилка сервера").to_string()),
                _ => update(event),
            }
        }
        Err("З’єднання завершилося до отримання відповіді.".into())
    }

    pub fn set_workspace(&self, user: &str, path: &str) -> Result<Value, String> {
        let path = if path.trim().is_empty() { Value::Null } else { Value::String(path.trim().to_string()) };
        self.post("/api/workspace", &json!({ "user_id": user, "path": path }))
    }

    pub fn tool(&self, user: &str, tool: &str, args: Value) -> Result<Value, String> {
        self.post("/api/agent/tool", &json!({ "user_id": user, "tool": tool, "args": args }))
    }

    pub fn tasks(&self, user: &str) -> Result<Value, String> {
        self.get(&format!("/api/tasks?user_id={}", encode(user)))
    }

    pub fn end_session(&self, user: &str) -> Result<Value, String> {
        self.post("/api/session/end", &json!({ "user_id": user }))
    }

    pub fn facts(&self, user: &str) -> Result<Value, String> {
        self.get(&format!("/api/memory?user_id={}", encode(user)))
    }

    pub fn clear_memory(&self, user: &str) -> Result<Value, String> {
        self.delete(&format!("/api/memory?user_id={}", encode(user)))
    }

    pub fn adapters(&self, user: &str, model: &str) -> Result<Value, String> {
        self.get(&format!("/api/adapters?user_id={}&model={}", encode(user), encode(model)))
    }

    pub fn rollback(&self, user: &str, model: &str) -> Result<Value, String> {
        self.post("/api/adapters/rollback", &json!({ "user_id": user, "version": null, "model": model }))
    }

    pub fn models(&self) -> Result<Value, String> {
        self.get("/api/models")
    }

    pub fn select_model(&self, name: &str) -> Result<Value, String> {
        self.post("/api/models/select", &json!({ "name": name }))
    }

    pub fn info(&self) -> Result<Value, String> {
        self.get("/api/info")
    }

    pub fn feedback(&self, user: &str, turn_id: &str, what: &Feedback) -> Result<Value, String> {
        let body = match what {
            Feedback::Rating(r) => json!({ "user_id": user, "turn_id": turn_id, "rating": r }),
            Feedback::Correction(c) => json!({ "user_id": user, "turn_id": turn_id, "correction": c }),
        };
        self.post("/api/feedback", &body)
    }
}

/// Запуск запиту у фоновому потоці; після відповіді UI перемальовується.
pub fn spawn_reply(
    tx: &Sender<Event>,
    ctx: &egui::Context,
    client: Client,
    chat: String,
    idx: usize,
    path: &'static str,
    body: Value,
) {
    let updates = tx.clone();
    let repaint = ctx.clone();
    spawn(tx, ctx, move || {
        let res = client.stream_reply(path, &body, |event| {
            let _ = updates.send(Event::Progress { chat: chat.clone(), idx, event });
            repaint.request_repaint();
        });
        if path == "/api/chat" {
            Event::Chat { chat, idx, res }
        } else {
            Event::Agent { chat, idx, res }
        }
    });
}

pub fn spawn(tx: &Sender<Event>, ctx: &egui::Context, f: impl FnOnce() -> Event + Send + 'static) {
    let tx = tx.clone();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let _ = tx.send(f());
        ctx.request_repaint();
    });
}

/// «localhost:8080» → «http://localhost:8080», без кінцевого «/».
pub fn normalize_base(s: &str) -> String {
    let s = s.trim().trim_end_matches('/');
    if s.starts_with("http://") || s.starts_with("https://") { s.to_string() } else { format!("http://{s}") }
}

fn encode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

// ---------- Форматування діагностики (як у веб-чаті) ----------

fn f(v: &Value, k: &str) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

fn kind_name(v: &Value) -> &'static str {
    if v.get("kind").and_then(Value::as_str) == Some("Semantic") { "семантична" } else { "епізодична" }
}

pub fn kb(b: f64) -> String {
    format!("{:.1} КБ", b / 1024.0)
}

/// Рядки «Як модель обробила запит» з відповіді /api/chat.
/// «Модель: X (розмова)» — яка модель відповіла (None — гібрид Kerno).
pub fn model_line(r: &Value) -> Option<String> {
    let m = r["model"].as_str()?;
    let role = match r["role"].as_str() {
        Some("code") => " · код",
        Some("chat") => " · розмова",
        _ => "",
    };
    let lora = r["adapter"].as_u64().map(|v| format!(" · LoRA v{v}")).unwrap_or_default();
    Some(format!("Модель: {m}{role}{lora}"))
}

pub fn diagnostics(r: &Value) -> Vec<String> {
    let mut out = Vec::new();
    out.extend(model_line(r));
    out.extend(web_diagnostics(&r["web"]));
    let route = &r["route"];
    let complex = route["complexity"].as_str() == Some("Complex");
    let reasons: Vec<&str> = route["reasons"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    out.push(format!(
        "Роутер: {} (бал {}{})",
        if complex { "складний: режим міркування, без early exit" } else { "простий: early exit увімкнено" },
        route["score"].as_i64().unwrap_or(0),
        if reasons.is_empty() { String::new() } else { format!(": {}", reasons.join("; ")) }
    ));

    let recalled = r["recalled"].as_array().cloned().unwrap_or_default();
    out.push(if recalled.is_empty() {
        "Із пам'яті нічого релевантного".into()
    } else {
        let items: Vec<String> = recalled
            .iter()
            .map(|x| format!("«{}» ({:.2}, {})", x["text"].as_str().unwrap_or(""), f(x, "score"), kind_name(x)))
            .collect();
        format!("Згадано з пам'яті: {}", items.join(", "))
    });

    if let Some(w) = r["memory_writes"].as_array().filter(|a| !a.is_empty()) {
        let items: Vec<String> = w
            .iter()
            .map(|x| {
                let fact = x["fact"].as_str().unwrap_or("");
                let o = &x["outcome"];
                let what = match o.as_str() {
                    Some("Added") => "нове".to_string(),
                    Some("Duplicate") => "вже було".to_string(),
                    Some(other) => other.to_string(),
                    None => format!("замінило «{}»", o["Replaced"]["old"].as_str().unwrap_or("")),
                };
                format!("«{fact}» — {what}")
            })
            .collect();
        out.push(format!("Записано в пам'ять: {}", items.join(", ")));
    }

    let s = &r["stats"];
    let gen = s["generated_tokens"].as_u64().unwrap_or(0);
    out.push(if s["speculative"].as_bool() == Some(false) {
        format!("Speculative decoding вимкнено: draft вгадував надто рідко, генерація напряму ({gen} токенів)")
    } else {
        format!(
            "Speculative decoding: {gen} токенів за {} перевірок великою моделлю ({:.2} ток/прохід, прийнято {:.0}% пропозицій draft)",
            s["verify_passes"].as_u64().unwrap_or(0),
            f(s, "tokens_per_target_pass"),
            f(s, "draft_acceptance") * 100.0
        )
    });
    out.push(format!("Early exit: {} токенів вийшли на середньому шарі", s["early_exits"].as_u64().unwrap_or(0)));
    let experts: Vec<String> = s["experts_used"].as_array().map(|a| a.iter().map(|x| x.to_string()).collect()).unwrap_or_default();
    out.push(format!("MoE: задіяно експертів по шарах {}", experts.join(" ")));
    out.push(format!(
        "Стан (робоча пам'ять): {} на {} токенах контексту · {} мс",
        kb(f(s, "state_bytes")),
        s["context_tokens"].as_u64().unwrap_or(0),
        s["millis"].as_u64().unwrap_or(0)
    ));
    if let Some(a) = r["adapter"].as_u64() {
        out.push(format!("LoRA-адаптер: v{a}"));
    }
    out
}

pub fn web_diagnostics(web: &Value) -> Vec<String> {
    let Some(hits) = web["hits"].as_array() else { return Vec::new() };
    let mut result = vec![format!("Вебпошук · {} джерел", hits.len())];
    for hit in hits {
        if let Some(url) = hit["url"].as_str() {
            result.push(format!("{} · {url}", hit["title"].as_str().unwrap_or("Джерело")));
        }
    }
    if let Some(error) = web["errors"].as_array().and_then(|list| list.first()).and_then(Value::as_str) {
        result.push(error.to_string());
    }
    result
}

/// Кроки агента для показу: думка, виклик інструмента, результат.
pub fn agent_steps(r: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for s in r["steps"].as_array().into_iter().flatten() {
        let mut line = format!("{}.", s["n"].as_u64().unwrap_or(0));
        if let Some(t) = s["thought"].as_str().filter(|t| !t.is_empty()) {
            line.push_str(&format!(" 💭 {t}"));
        }
        if let Some(tool) = s["tool"].as_str() {
            let ok = s["ok"].as_bool().unwrap_or(false);
            line.push_str(&format!("\n   {} {tool} {}", if ok { "🔧" } else { "⚠" }, s["args"]));
            match s["observation"].as_str() {
                Some(o) => line.push_str(&format!("\n   → {}", clip(o, 600).replace('\n', "\n     "))),
                None => line.push_str("\n   ⏸ чекає підтвердження"),
            }
        } else if s["answer"].is_null() {
            line.push_str(&format!("\n   ⚠ ні інструмента, ні відповіді: {}", s["raw"].as_str().unwrap_or("")));
        } else {
            line.push_str("\n   ✅ відповідь");
        }
        out.push(line);
    }
    out
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n).collect::<String>()) }
}

/// Текст відповіді агента з позначкою, якщо він не завершив завдання.
pub fn agent_answer(r: &Value) -> String {
    let a = r["answer"].as_str().unwrap_or("").to_string();
    let tag = match r["status"].as_str() {
        Some("StepLimit") => " [ліміт кроків]",
        Some("TimeLimit") => " [ліміт часу]",
        Some("Error") => " [помилка]",
        _ => "",
    };
    let a = if a.is_empty() { "(порожня відповідь)".to_string() } else { a };
    format!("{a}{tag}")
}

/// Текст системного повідомлення після «Завершити сесію».
pub fn session_end_text(j: &Value) -> String {
    let r = &j["consolidation"];
    let n = |k: &str| r[k].as_u64().unwrap_or(0);
    let lora = j["lora"].as_str().unwrap_or("—");
    format!(
        "Сесію завершено. Консолідація: у семантичну пам'ять {}, злито {}, забуто {}, залишилось фактів {}. Стан діалогу скинуто. Донавчання LoRA: {lora}.",
        n("promoted"),
        n("merged"),
        n("forgotten"),
        n("total")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn heartbeats_keep_a_stream_open_past_the_request_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            // This response uses Connection: close, so no second HTTP request is handled.
            let length = {
                let mut request = BufReader::new(&mut stream);
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    assert_ne!(request.read_line(&mut line).unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                request.read_exact(&mut body).unwrap();
                length
            };
            assert_ne!(length, 0);

            let heartbeat = "{\"kind\":\"heartbeat\"}\n";
            let result = "{\"kind\":\"result\",\"result\":{\"reply\":\"done\"}}\n";
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                heartbeat.len() * 4 + result.len()).unwrap();
            for _ in 0..4 {
                stream.write_all(heartbeat.as_bytes()).unwrap();
                std::thread::sleep(Duration::from_millis(350));
            }
            stream.write_all(result.as_bytes()).unwrap();
        });
        let client = Client::new(&format!("http://{address}"), 1);
        let reply = client.stream_reply("/api/agent", &json!({"message": "test"}), |_| {
            panic!("heartbeats should not update the UI");
        }).unwrap();
        assert_eq!(reply["reply"], "done");
        server.join().unwrap();
    }
}
