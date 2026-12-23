//! HTTP-клієнт до сервера Kerno. Усі запити блокуючі й виконуються у фонових потоках,
//! результат повертається в UI через канал.

use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};

/// Відповіді фонових запитів.
pub enum Event {
    /// Сервер вирішив, хто виконає повідомлення; `body` — готовий запит.
    Routed { chat: String, idx: usize, body: Value, res: Result<Route, String> },
    /// Репозиторій GitHub відкрито як проєкт; `task` — що зробити далі.
    RepoOpened { chat: String, idx: usize, task: Option<String>, res: Result<Value, String> },
    Progress { chat: String, idx: usize, event: Value },
    Chat { chat: String, idx: usize, res: Result<Value, String> },
    /// Відповідь агента (нове завдання або продовження після підтвердження).
    Agent { chat: String, idx: usize, res: Result<Value, String> },
    /// Правки агента скасовано (або причина, чому ні).
    Undone { chat: String, idx: usize, res: Result<Value, String> },
    /// «Стоп» надіслано (помилка — лише якщо сервер недоступний).
    AgentStop { chat: String, idx: usize, res: Result<Value, String> },
    Files(Result<Value, String>),
    /// Вибрано у системному вікні (порожньо — вікно закрили).
    FilesChosen(Vec<std::path::PathBuf>),
    /// Файл надіслано: ім'я, під яким його збережено на сервері.
    FileSent { name: String, res: Result<String, String> },
    FileRemoved(Result<Value, String>),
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
    /// `server` — адреса, яку перевіряли; `signed` — вона ж із ключем, якщо пристрій щойно зареєстровано.
    Health { server: String, signed: Option<String>, res: Result<String, String> },
    TestConn { server: String, signed: Option<String>, res: Result<String, String> },
    /// Перевірка workspace чату на сервері.
    Workspace { chat: String, res: Result<Value, String> },
    /// Проєкти на сервері.
    Projects(Result<Value, String>),
    ProjectCreated { chat: String, res: Result<Value, String> },
    ProjectUpdated(Result<Value, String>),
    /// Список моделей сервера.
    Models(Result<Value, String>),
    /// Результат перемикання моделі.
    ModelSelected { name: String, res: Result<Value, String> },
}

/// Що робити з повідомленням.
pub enum Route {
    Chat,
    Agent(Value),
    /// Відкрити репозиторій GitHub, а потім виконати `task`.
    Repo { url: String, task: Option<String> },
}

#[derive(Clone)]
pub enum Feedback {
    Rating(i8),
    Correction(String),
}

enum StreamError {
    /// Зв'язок обірвався; сервер від цього роботу не зупиняє.
    Lost(String),
    /// Сервер відповів помилкою.
    Server(String),
}

impl StreamError {
    fn text(self) -> String {
        match self {
            Self::Lost(text) | Self::Server(text) => text,
        }
    }
}

const NO_CONNECTION: &str = "немає з'єднання з сервером";

#[derive(Clone)]
pub struct Client {
    base: String,
    agent: ureq::Agent,
    timeout: Duration,
}

impl Client {
    pub fn new(base: &str, timeout_secs: u64) -> Self {
        let timeout = Duration::from_secs(timeout_secs.max(1));
        let (base, code) = split_code(&normalize_base(base));
        let mut config = ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .http_status_as_error(false);
        if let Some(value) = code.and_then(|c| ureq::http::HeaderValue::try_from(format!("Bearer {c}")).ok()) {
            config = config.middleware(move |mut request: ureq::http::Request<ureq::SendBody>, next: ureq::middleware::MiddlewareNext| {
                request.headers_mut().insert("Authorization", value.clone());
                next.handle(request)
            });
        }
        Self { base, agent: config.build().into(), timeout }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base, path)
    }

    fn handle(resp: Result<ureq::http::Response<ureq::Body>, ureq::Error>) -> Result<Value, String> {
        let mut resp = resp.map_err(|e| format!("{NO_CONNECTION}: {e}"))?;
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

    /// Перевіряє з'єднання. Якщо в адресі ще код доступу, спершу обмінює його на ключ цього пристрою
    /// і повертає адресу з ключем.
    pub fn sign_in_and_check(server: &str, timeout_secs: u64) -> (Option<String>, Result<String, String>) {
        match sign_in(server, timeout_secs) {
            Ok(signed) => {
                let res = Self::new(signed.as_deref().unwrap_or(server), timeout_secs).health();
                (signed, res)
            }
            Err(e) => (None, Err(e)),
        }
    }

    pub fn health(&self) -> Result<String, String> {
        let mut resp = self.agent.get(&self.url("/health")).call().map_err(|e| format!("немає з'єднання: {e}"))?;
        let text = resp.body_mut().read_to_string().map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("{}: {}", resp.status(), text.trim()));
        }
        // /health відкритий для всіх, а сервер в іншому місці мережі може вимагати код доступу.
        self.get("/api/info")?;
        Ok(text.trim().to_string())
    }

    /// Потік подій; без `body` — GET, щоб приєднатися до завдання, яке вже виконується.
    /// Після `cancel` потік закривається на найближчій події (сервер шле їх щонайменше раз на секунду).
    fn stream(
        &self,
        path: &str,
        body: Option<&Value>,
        cancel: Option<&AtomicBool>,
        mut update: impl FnMut(Value),
    ) -> Result<Value, StreamError> {
        // Progress streams can outlast ordinary requests. A live server sends heartbeats.
        macro_rules! patient {
            ($request:expr) => {
                $request.header("Accept", "application/x-ndjson")
                    .config()
                    .timeout_global(None)
                    .timeout_resolve(Some(self.timeout))
                    .timeout_connect(Some(self.timeout))
                    .timeout_send_request(Some(self.timeout))
                    .timeout_send_body(Some(self.timeout))
                    .timeout_recv_response(Some(self.timeout))
                    .timeout_per_read(Some(self.timeout))
                    .build()
            };
        }
        let url = self.url(path);
        let response = match body {
            Some(body) => patient!(self.agent.post(&url)).send_json(body),
            None => patient!(self.agent.get(&url)).call(),
        };
        let mut response = response.map_err(|e| StreamError::Lost(match e {
            ureq::Error::Timeout(_) => format!("Сервер не почав відповідати за {} с.", self.timeout.as_secs()),
            _ => format!("немає з’єднання з сервером: {e}"),
        }))?;
        if !response.status().is_success()
            || response.headers().get("content-type").and_then(|v| v.to_str().ok()) != Some("application/x-ndjson")
        {
            return Self::handle(Ok(response)).map_err(StreamError::Server);
        }
        for line in BufReader::new(response.body_mut().as_reader()).lines() {
            let line = line.map_err(|e| {
                let timed_out = e.kind() == std::io::ErrorKind::TimedOut
                    || matches!(e.get_ref().and_then(|inner| inner.downcast_ref::<ureq::Error>()), Some(ureq::Error::Timeout(_)));
                StreamError::Lost(if timed_out {
                    format!("Сервер не надсилав оновлень протягом {} с.", self.timeout.as_secs())
                } else {
                    e.to_string()
                })
            })?;
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Err(StreamError::Server("Зупинено".into()));
            }
            let event: Value = serde_json::from_str(&line).map_err(|e| StreamError::Lost(e.to_string()))?;
            match event["kind"].as_str() {
                Some("heartbeat") => {}
                Some("result") => return Ok(event["result"].clone()),
                Some("error") => return Err(StreamError::Server(event["text"].as_str().unwrap_or("Помилка сервера").to_string())),
                _ => update(event),
            }
        }
        Err(StreamError::Lost("З’єднання завершилося до отримання відповіді.".into()))
    }

    /// Запускає завдання агента чи відповідь чату (`start`) або приєднується до них після перезапуску програми.
    /// Обрив зв'язку не є помилкою: сервер працює далі, тож клієнт підключається знову.
    /// `cancel` є лише у відповіді чату: завдання агента після «Стоп» ще надсилає підсумок.
    fn run_job(
        &self,
        user: &str,
        request_id: &str,
        cancel: Option<&AtomicBool>,
        start: Option<(&str, &Value)>,
        mut update: impl FnMut(Value),
    ) -> Result<Value, String> {
        let mut started = start.is_none();
        let mut lost = None;
        if let Some((path, body)) = start {
            let mut body = body.clone();
            body["request_id"] = request_id.into();
            match self.stream(path, Some(&body), cancel, |event| {
                started |= event["kind"] == "job";
                update(event);
            }) {
                Err(StreamError::Lost(error)) => lost = Some(error),
                other => return other.map_err(StreamError::text),
            }
        }
        let path = format!("/api/agent/job?user_id={}", encode(user));
        let mut delay = 1;
        loop {
            if lost.is_some() {
                update(json!({"kind":"stage", "text":if cancel.is_some() {
                    "Зв’язок втрачено. Підключаюся знову, щоб забрати відповідь…"
                } else {
                    "Зв’язок втрачено, завдання триває на сервері. Підключаюся знову…"
                }}));
                for _ in 0..delay * 10 {
                    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                        return Err("Зупинено".into());
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                delay = (delay * 2).min(15);
            }
            // Без з'єднання чекаємо далі; відповідь сервера з іншим завданням означає кінець.
            let job = match self.agent.get(&self.url(&path)).call() {
                Err(error) => {
                    lost = Some(format!("немає з’єднання з сервером: {error}"));
                    continue;
                }
                response => Self::handle(response)?,
            };
            if job["state"] == "saved" && started && cancel.is_none() {
                return Ok(job["result"].clone());
            }
            if job["request_id"].as_str() != Some(request_id) {
                return Err(lost.unwrap_or_else(|| if cancel.is_some() { "цієї відповіді вже немає на сервері" } else { "завдання більше немає на сервері" }.into()));
            }
            match job["state"].as_str() {
                Some("done") => return Ok(job["result"].clone()),
                Some("error") => return Err(job["error"].as_str().unwrap_or("Помилка сервера").to_string()),
                _ => {}
            }
            delay = 1;
            match self.stream(&path, None, cancel, &mut update) {
                Err(StreamError::Lost(error)) => lost = Some(error),
                other => return other.map_err(StreamError::text),
            }
        }
    }

    /// Кому сервер віддає повідомлення.
    pub fn route(&self, body: &Value) -> Result<Route, String> {
        match self.post("/api/dispatch", body) {
            Ok(route) => Ok(match route["repo"]["url"].as_str() {
                Some(url) => Route::Repo { url: url.into(), task: route["repo"]["task"].as_str().map(str::to_owned) },
                None if route["agent"] == true => Route::Agent(route["helper"].clone()),
                None => Route::Chat,
            }),
            // Старіший сервер ще не вміє розподіляти повідомлення.
            Err(error) if error.starts_with("404") => Ok(Route::Chat),
            Err(error) => Err(error),
        }
    }

    pub fn stop_agent(&self, user: &str) -> Result<Value, String> {
        self.post("/api/agent/stop", &json!({ "user_id": user }))
    }

    pub fn undo(&self, user: &str, run_id: &str) -> Result<Value, String> {
        self.post("/api/agent/undo", &json!({ "user_id": user, "run_id": run_id }))
    }

    pub fn set_workspace(&self, user: &str, path: &str) -> Result<Value, String> {
        let path = if path.trim().is_empty() { Value::Null } else { Value::String(path.trim().to_string()) };
        self.post("/api/workspace", &json!({ "user_id": user, "path": path }))
    }

    pub fn projects(&self) -> Result<Value, String> {
        self.get("/api/projects")
    }

    /// Створює проєкт за назвою або відкриває репозиторій GitHub за посиланням. Теку вибирає сервер.
    pub fn create_project(&self, name: &str, cancel: Option<&AtomicBool>, update: impl FnMut(&str)) -> Result<Value, String> {
        self.follow_project("/api/projects", json!({ "name": name, "progress": true }), cancel, update)
    }

    /// Завантажує нові коміти проєкту з GitHub.
    pub fn update_project(&self, workspace: &str) -> Result<Value, String> {
        self.follow_project("/api/projects/update", json!({ "workspace": workspace, "progress": true }), None, |_| {})
    }

    /// Завантаження може тривати хвилини, тож сервер щосекунди повідомляє, скільки готово. Воно належить серверу:
    /// після обриву зв'язку той самий запит приєднується до нього.
    fn follow_project(&self, path: &str, body: Value, cancel: Option<&AtomicBool>, mut update: impl FnMut(&str)) -> Result<Value, String> {
        let mut lost = 0;
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Зупинено".into());
            }
            match self.post(path, &body) {
                Ok(v) if v["pending"] == true => {
                    lost = 0;
                    update(v["message"].as_str().unwrap_or_default());
                }
                Err(e) if e.starts_with(NO_CONNECTION) && lost < 5 => {
                    lost += 1;
                    std::thread::sleep(Duration::from_secs(2));
                }
                other => return other,
            }
        }
    }

    pub fn tool(&self, user: &str, tool: &str, args: Value) -> Result<Value, String> {
        self.post("/api/agent/tool", &json!({ "user_id": user, "tool": tool, "args": args }))
    }

    pub fn tasks(&self, user: &str) -> Result<Value, String> {
        self.get(&format!("/api/tasks?user_id={}", encode(user)))
    }

    pub fn files(&self, user: &str) -> Result<Value, String> {
        self.get(&format!("/api/files?user_id={}", encode(user)))
    }

    pub fn upload(&self, user: &str, name: &str, bytes: &[u8]) -> Result<Value, String> {
        let url = self.url(&format!("/api/files?user_id={}&name={}", encode(user), encode(name)));
        Self::handle(self.agent.post(&url).header("Content-Type", "application/octet-stream").send(bytes))
    }

    pub fn remove_file(&self, user: &str, name: &str) -> Result<Value, String> {
        self.delete(&format!("/api/files?user_id={}&name={}", encode(user), encode(name)))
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

/// Завдання агента або відповідь чату (тоді є `cancel`) у фоновому потоці: нові (`start` — шлях і тіло запиту)
/// або ті, що вже виконуються.
#[allow(clippy::too_many_arguments)]
pub fn spawn_job(
    tx: &Sender<Event>,
    ctx: &egui::Context,
    client: Client,
    user: String,
    chat: String,
    idx: usize,
    request_id: String,
    cancel: Option<Arc<AtomicBool>>,
    start: Option<(&'static str, Value)>,
) {
    let updates = tx.clone();
    let repaint = ctx.clone();
    spawn(tx, ctx, move || {
        let start = start.as_ref().map(|(path, body)| (*path, body));
        let res = client.run_job(&user, &request_id, cancel.as_deref(), start, |event| {
            let _ = updates.send(Event::Progress { chat: chat.clone(), idx, event });
            repaint.request_repaint();
        });
        if cancel.is_some() { Event::Chat { chat, idx, res } } else { Event::Agent { chat, idx, res } }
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

/// Довжина ключа пристрою; код доступу завжди коротший.
const KEY_LEN: usize = 32;

fn sign_in(server: &str, timeout_secs: u64) -> Result<Option<String>, String> {
    let (base, code) = split_code(&normalize_base(server));
    if !code.is_some_and(|c| c.chars().filter(char::is_ascii_alphanumeric).count() < KEY_LEN) {
        return Ok(None);
    }
    let client = Client::new(server, timeout_secs);
    let name = format!("Програма для ПК · {}", gethostname::gethostname().to_string_lossy());
    let mut resp = client.agent.post(&client.url("/api/devices")).send_json(json!({ "name": name })).map_err(|e| format!("немає з'єднання: {e}"))?;
    if !matches!(resp.status().as_u16(), 200 | 401 | 429) {
        // Старіший сервер приймає лише сам код, а серверу лише для цього комп'ютера код не потрібен.
        return Ok(None);
    }
    let ok = resp.status().is_success();
    let v: Value = resp.body_mut().read_json().map_err(|e| e.to_string())?;
    match v["token"].as_str() {
        Some(key) if ok => Ok(Some(format!("{base}/?token={key}"))),
        _ => Err(v["error"].as_str().unwrap_or("сервер не прийняв код доступу").to_string()),
    }
}

/// Чи працює сервер на цьому ж комп'ютері.
pub fn is_local(base: &str) -> bool {
    let address = base.split_once("://").map_or(base, |(_, rest)| rest).split('/').next().unwrap_or_default();
    let host = address.rsplit_once(':').map_or(address, |(host, _)| host).trim_matches(['[', ']']);
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// «localhost:8080» → «http://localhost:8080», «kerno.example.com» → «https://kerno.example.com», без кінцевого «/».
pub fn normalize_base(s: &str) -> String {
    let s = s.trim().trim_end_matches('/');
    if s.starts_with("http://") || s.starts_with("https://") {
        s.to_string()
    } else if is_public_name(s) {
        format!("https://{s}")
    } else {
        format!("http://{s}")
    }
}

/// Домен без порту: такий сервер відкрито в інтернет, а там Kerno працює лише через HTTPS.
fn is_public_name(address: &str) -> bool {
    let host = address.split(['/', '?']).next().unwrap_or_default();
    host.contains('.') && !host.contains(':') && host.parse::<std::net::IpAddr>().is_err()
        && ![".local", ".lan", ".home", ".internal", ".home.arpa"].iter().any(|s| host.ends_with(s))
}

/// `http://192.168.1.10:8080/?token=XXXX-XXXX` (посилання, яке показує сервер) → адреса й код доступу.
fn split_code(base: &str) -> (String, Option<String>) {
    let Some((address, query)) = base.split_once('?') else { return (base.to_string(), None) };
    let code = query.split('&').find_map(|p| p.strip_prefix("token=")).filter(|c| !c.is_empty());
    (address.trim_end_matches('/').to_string(), code.map(String::from))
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

/// Попередження про обірвану відповідь (старіший сервер їх не надсилає).
pub fn warnings(r: &Value) -> Vec<String> {
    r["warnings"].as_array().into_iter().flatten().filter_map(|w| w.as_str().map(String::from)).collect()
}

/// Підсумок перевірки коду у відповіді.
pub fn notes(r: &Value) -> Vec<String> {
    r["notes"].as_array().into_iter().flatten().filter_map(|n| n.as_str().map(String::from)).collect()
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
    if let Some(tokens) = s["prefill_tokens"].as_u64() {
        out.push(format!(
            "Читання запиту: {tokens} ток. за {:.1} с · генерація: {:.1} с",
            f(s, "prefill_millis") / 1000.0,
            f(s, "generation_millis") / 1000.0
        ));
    }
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

/// «3,0 ток/с · 80 токенів · 27 с» для відповіді сервера або події під час генерації (у ній часу ще немає).
/// Порожньо, якщо модель нічого не писала або сервер старіший і швидкості не повідомляє.
pub fn speed_line(s: &Value) -> String {
    let Some(speed) = s["tokens_per_second"].as_f64() else { return String::new() };
    let tokens = s["generated_tokens"].as_u64().or(s["tokens"].as_u64()).unwrap_or(0);
    let speed = if speed < 100.0 { format!("{speed:.1}").replace('.', ",") } else { format!("{speed:.0}") };
    let mut line = format!("{speed} ток/с · {tokens} {}", crate::text::plural(tokens, "токен", "токени", "токенів"));
    if let Some(millis) = s["millis"].as_f64() {
        line += &format!(" · {}", crate::text::duration((millis / 1000.0).round() as u64));
    }
    line
}

pub fn web_diagnostics(web: &Value) -> Vec<String> {
    let Some(hits) = web["hits"].as_array() else { return Vec::new() };
    let mut result = vec![format!("Вебпошук · {} джерел", hits.len())];
    for (i, hit) in hits.iter().enumerate() {
        if let Some(url) = hit["url"].as_str() {
            result.push(format!("[{}] {} · {url}", i + 1, hit["title"].as_str().unwrap_or("Джерело")));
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
            let mark = if ok { "🔧" } else { "⚠" };
            let args = &s["args"];
            line.push_str(&match tool {
                "plan" => format!("\n   {mark} план"),
                "plan_step" => format!("\n   {mark} крок плану {} з {}", args["done"], args["of"]),
                "verify" => format!("\n   {mark} перевірка змін: {}", args["command"].as_str().unwrap_or("")),
                _ => format!("\n   {mark} {tool} {args}"),
            });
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

/// План великого завдання з кроків агента: (пункт, чи виконано).
pub fn agent_plan(r: &Value) -> Vec<(String, bool)> {
    let steps = || r["steps"].as_array().into_iter().flatten();
    let plan: Vec<&str> = steps().find(|s| s["tool"] == "plan")
        .and_then(|s| s["args"]["steps"].as_array()).into_iter().flatten().filter_map(Value::as_str).collect();
    if plan.len() < 2 {
        return Vec::new();
    }
    let done = if r["status"] == "Answered" { plan.len() } else { steps().filter(|s| s["tool"] == "plan_step").count() };
    plan.into_iter().enumerate().map(|(i, text)| (text.to_string(), i < done)).collect()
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
        Some("Stopped") => " [зупинено]",
        Some("ChecksFailed") => " [тести не проходять]",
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
    fn speed_is_shown_while_writing_and_after() {
        assert_eq!(speed_line(&json!({"kind":"text", "tokens":12, "tokens_per_second":2.96})), "3,0 ток/с · 12 токенів");
        assert_eq!(speed_line(&json!({"generated_tokens":81, "tokens_per_second":3.04, "millis":27_300})), "3,0 ток/с · 81 токен · 27 с");
        assert_eq!(speed_line(&json!({"tokens":1, "tokens_per_second":null})), "");
        assert_eq!(speed_line(&json!({"generated_tokens":80, "millis":27_300})), "");
    }

    #[test]
    fn a_repository_is_followed_until_it_is_ready() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for body in [json!({"pending":true, "message":"45%"}), json!({"name":"app", "workspace":"app", "message":"Завантажено"})] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = BufReader::new(&mut stream);
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    request.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                request.read_exact(&mut vec![0; length]).unwrap();
                let body = body.to_string();
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        let mut seen = Vec::new();
        let project = Client::new(&address.to_string(), 5).create_project("https://github.com/acme/app", None, |text| seen.push(text.to_owned())).unwrap();
        assert_eq!((project["workspace"].as_str(), seen), (Some("app"), vec!["45%".to_owned()]));
        server.join().unwrap();
    }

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
        let reply = client.run_job("u~c", "key-1", Some(&AtomicBool::new(false)), Some(("/api/chat", &json!({"message": "test"}))), |_| {
            panic!("heartbeats should not update the UI");
        }).unwrap();
        assert_eq!(reply["reply"], "done");
        server.join().unwrap();
    }

    #[test]
    fn code_is_exchanged_for_a_device_key_once() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let key = "K".repeat(KEY_LEN);
        let body = format!(r#"{{"token":"{key}"}}"#);
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&mut stream);
            let (mut line, mut length) = (String::new(), 0);
            reader.read_line(&mut line).unwrap();
            assert!(line.starts_with("POST /api/devices "), "{line}");
            while line != "\r\n" {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length: ") {
                    length = n.trim().parse().unwrap();
                }
            }
            std::io::Read::read_exact(&mut reader, &mut vec![0; length]).unwrap();
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        });
        let signed = sign_in(&format!("{address}/?token=ABCD-2345"), 5).unwrap().unwrap();
        server.join().unwrap();
        assert_eq!(signed, format!("http://{address}/?token={key}"));
        // Із ключем чи без коду реєструватися не треба: запитів більше немає.
        assert_eq!(sign_in(&signed, 5), Ok(None));
        assert_eq!(sign_in(&address.to_string(), 5), Ok(None));
    }

    #[test]
    fn domains_use_https() {
        assert_eq!(normalize_base(" kerno.example.com/?token=ABCD-2345"), "https://kerno.example.com/?token=ABCD-2345");
        assert_eq!(normalize_base("kerno.example.com:8080"), "http://kerno.example.com:8080");
        assert_eq!(normalize_base("192.168.1.10"), "http://192.168.1.10");
        assert_eq!(normalize_base("laptop.local"), "http://laptop.local");
    }

    #[test]
    fn access_code_from_the_address_is_sent_as_a_header() {
        assert_eq!(split_code("http://h:1"), ("http://h:1".into(), None));
        assert_eq!(split_code("http://h:1/?token="), ("http://h:1".into(), None));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut head = String::new();
            for line in BufReader::new(&mut stream).lines() {
                let line = line.unwrap();
                if line.is_empty() {
                    break;
                }
                head += &format!("{}\n", line.to_ascii_lowercase());
            }
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}").unwrap();
            head
        });
        Client::new(&format!("{address}/?token=ABCD-2345"), 5).get("/api/info").unwrap();
        let head = server.join().unwrap();
        assert!(head.starts_with("get /api/info http"), "{head}");
        assert!(head.contains("authorization: bearer abcd-2345\n"), "{head}");
    }

    #[test]
    fn agent_task_is_followed_after_a_lost_connection() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut key = String::new();
            for turn in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = BufReader::new(&mut stream);
                let (mut first, mut length) = (String::new(), 0);
                request.read_line(&mut first).unwrap();
                loop {
                    let mut line = String::new();
                    request.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                request.read_exact(&mut body).unwrap();
                let (kind, body) = match turn {
                    0 => {
                        assert!(first.starts_with("POST /api/agent "), "{first}");
                        let sent: Value = serde_json::from_slice(&body).unwrap();
                        key = sent["request_id"].as_str().unwrap().to_owned();
                        ("application/x-ndjson", format!("{}\n", json!({"kind":"job", "request_id":key})))
                    }
                    1 => {
                        assert!(first.starts_with("GET /api/agent/job?user_id=u~c "), "{first}");
                        ("application/json", json!({"state":"active", "request_id":key}).to_string())
                    }
                    _ => ("application/x-ndjson", "{\"kind\":\"result\",\"result\":{\"answer\":\"done\"}}\n".to_owned()),
                };
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        let client = Client::new(&format!("http://{address}"), 5);
        let mut lost = false;
        let reply = client.run_job("u~c", "key-1", None, Some(("/api/agent", &json!({"message": "test"}))), |event| {
            lost |= event["kind"] == "stage";
        }).unwrap();
        assert_eq!(reply["answer"], "done");
        assert!(lost);
        server.join().unwrap();
    }

    #[test]
    fn local_servers() {
        assert!(is_local("http://127.0.0.1:8080") && is_local("http://localhost") && is_local("http://[::1]:8080"));
        assert!(!is_local("http://192.168.1.10:8080/?token=A") && !is_local("https://localhost.example.com"));
    }
}
