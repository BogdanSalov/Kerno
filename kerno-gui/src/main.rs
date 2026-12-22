//! Kerno GUI — десктоп-чат для сервера Kerno без браузера (egui/eframe).
//!
//!   cargo run --release -p kerno-gui
//!   cargo run --release -p kerno-gui -- --server http://192.168.1.10:8080
//!
//! Адреса сервера й користувач задаються в «Налаштуваннях» і зберігаються між запусками.
//! Чати (ліворуч) теж зберігаються: у кожного своя історія, режим агента й workspace для коду,
//! а довготривала пам'ять, задачі й LoRA-адаптери спільні для всіх чатів користувача.

mod api;

use std::sync::mpsc::{channel, Receiver, Sender};

use api::{Client, Event, Feedback};
use eframe::egui;
use egui::{Color32, Key, Modifiers, RichText};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const SETTINGS_KEY: &str = "kerno-gui-settings";

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    server: String,
    user: String,
    timeout_secs: u64,
    dark: bool,
    /// Режим агента для нових чатів.
    agent: bool,
    /// Масштаб інтерфейсу (1.0 — звичайний).
    zoom: f32,
    show_side: bool,
    show_chats: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { server: "http://127.0.0.1:8080".into(), user: "default".into(), timeout_secs: 300, dark: true, agent: false, zoom: 1.0, show_side: true, show_chats: true }
    }
}

#[derive(Serialize, Deserialize)]
enum Msg {
    User(String),
    Sys(String),
    Bot(Bot),
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Bot {
    text: String,
    pending: bool,
    #[serde(skip)]
    live_status: String,
    error: bool,
    turn_id: Option<String>,
    diag: Vec<String>,
    rating: i8,
    #[serde(skip)]
    fix_open: bool,
    #[serde(skip)]
    fix_text: String,
    fix_saved: bool,
    #[serde(skip)]
    fix_focus: bool,
    /// Відповідь агента: кроки й дія, що чекає підтвердження (run_id, опис).
    steps: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    step_logs: Vec<(u64, String)>,
    confirm: Option<(String, String)>,
    #[serde(skip)]
    confirm_busy: bool,
    /// Ключ завдання агента, доки воно виконується: за ним програма знайде його після перезапуску.
    request_id: Option<String>,
    /// Завдання зупинилося, але його можна продовжити (run_id).
    resume: Option<String>,
    #[serde(skip)]
    stopping: bool,
}

/// Окремий чат: своя історія, свій стан діалогу на сервері (`user~id`), свій workspace.
#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Chat {
    id: String,
    title: String,
    /// Назву задав користувач (тоді вона не береться з першого повідомлення).
    titled: bool,
    log: Vec<Msg>,
    agent: bool,
    #[serde(default = "default_agent_profile")]
    agent_profile: String,
    /// Тека проєкту коду для агента (шлях на машині сервера); порожньо — без неї.
    workspace: String,
    #[serde(default)]
    max_ctx: Option<usize>,
    #[serde(skip)]
    input: String,
    #[serde(skip)]
    busy: bool,
    /// Результат перевірки workspace сервером: Ok(шлях) або Err(помилка).
    #[serde(skip)]
    ws_status: Option<Result<String, String>>,
    #[serde(skip)]
    ws_edit: Option<String>,
}

fn default_agent_profile() -> String {
    "general".into()
}

impl Default for Chat {
    fn default() -> Self {
        Self {
            id: new_chat_id(),
            title: "Новий чат".into(),
            titled: false,
            log: Vec::new(),
            agent: false,
            agent_profile: default_agent_profile(),
            workspace: String::new(),
            max_ctx: None,
            input: String::new(),
            busy: false,
            ws_status: None,
            ws_edit: None,
        }
    }
}

fn new_chat_id() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    format!("c{:x}", t.as_millis())
}

/// Назва чату з першого повідомлення.
fn title_from(text: &str) -> String {
    let line = text.lines().next().unwrap_or("").trim();
    let mut t: String = line.chars().take(40).collect();
    if line.chars().count() > 40 {
        t.push('…');
    }
    if t.is_empty() { "Новий чат".into() } else { t }
}

#[derive(PartialEq)]
enum Conn {
    Unknown,
    Ok,
    Err(String),
}

struct App {
    settings: Settings,
    /// Чернетка налаштувань у вікні (застосовується кнопкою «Зберегти»).
    draft: Settings,
    show_settings: bool,
    client: Client,
    tx: Sender<Event>,
    rx: Receiver<Event>,
    chats: Vec<Chat>,
    /// Індекс відкритого чату.
    current: usize,
    /// Чат, який перейменовують у списку (id, нова назва).
    renaming: Option<(String, String)>,
    /// Чат, який хочуть видалити (чекає підтвердження).
    deleting: Option<String>,
    chat_filter: String,
    /// Що востаннє записано у chats.json (щоб не писати однакове).
    saved_chats: String,
    last_save: std::time::Instant,
    conn: Conn,
    facts: Option<Value>,
    adapters: Option<Value>,
    info: Option<Value>,
    /// Відповідь /api/models (None — сервер старий або недоступний).
    models: Option<Value>,
    /// Модель, яка зараз завантажується.
    model_loading: Option<String>,
    tasks: Option<Value>,
    task_title: String,
    task_due: String,
    reminded: bool,
    user_edit: String,
    initial_send: Option<String>,
    /// Модель для наступних повідомлень: "auto", "chat", "code" або ім'я моделі.
    msg_model: String,
    search_web: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, cli: Cli) -> Self {
        let mut settings: Settings = cc.storage.and_then(|s| eframe::get_value(s, SETTINGS_KEY)).unwrap_or_default();
        if let Some(s) = cli.server {
            settings.server = s;
        }
        if let Some(u) = cli.user {
            settings.user = u;
        }
        settings.server = api::normalize_base(&settings.server);
        cc.egui_ctx.set_visuals(if settings.dark { egui::Visuals::dark() } else { egui::Visuals::light() });
        cc.egui_ctx.all_styles_mut(|s| {
            s.text_styles.iter_mut().for_each(|(_, f)| f.size *= 1.1);
        });
        let mut chats: Vec<Chat> = chats_path()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        for c in &mut chats {
            // Відповідь, яку чекали під час минулого закриття програми, вже не прийде.
            // Завдання агента триває на сервері: до нього приєднаємося нижче.
            for m in &mut c.log {
                if let Msg::Bot(b) = m {
                    if b.request_id.is_some() {
                        b.confirm_busy = true;
                        c.busy = true;
                    } else if b.pending {
                        b.pending = false;
                        b.error = true;
                        b.text = "Відповідь не отримано: програму закрили раніше.".into();
                    }
                }
            }
        }
        if chats.is_empty() {
            chats.push(Chat { agent: settings.agent, log: vec![Msg::Sys(WELCOME.into())], ..Default::default() });
        }
        cc.egui_ctx.set_zoom_factor(settings.zoom.clamp(0.6, 2.0));
        let (tx, rx) = channel();
        let mut app = Self {
            client: Client::new(&settings.server, settings.timeout_secs),
            draft: settings.clone(),
            user_edit: settings.user.clone(),
            settings,
            show_settings: false,
            tx,
            rx,
            chats,
            current: 0,
            renaming: None,
            deleting: None,
            chat_filter: String::new(),
            saved_chats: String::new(),
            last_save: std::time::Instant::now(),
            conn: Conn::Unknown,
            facts: None,
            adapters: None,
            info: None,
            models: None,
            model_loading: None,
            tasks: None,
            task_title: String::new(),
            task_due: String::new(),
            reminded: false,
            initial_send: cli.send,
            msg_model: "auto".into(),
            search_web: false,
        };
        app.rejoin_agents(&cc.egui_ctx);
        app.refresh_all(&cc.egui_ctx);
        app
    }

    fn user(&self) -> String {
        let u = self.settings.user.trim();
        if u.is_empty() { "default".into() } else { u.to_string() }
    }

    /// Ключ сесії чату на сервері: пам'ять спільна з іншими чатами, стан діалогу — свій.
    fn chat_key(&self, chat_id: &str) -> String {
        format!("{}~{chat_id}", self.user())
    }

    fn cur(&mut self) -> &mut Chat {
        if self.current >= self.chats.len() {
            self.current = self.chats.len().saturating_sub(1);
        }
        &mut self.chats[self.current]
    }

    fn chat_by_id(&mut self, id: &str) -> Option<&mut Chat> {
        self.chats.iter_mut().find(|c| c.id == id)
    }

    /// Системне повідомлення у відкритий чат.
    fn sys(&mut self, text: impl Into<String>) {
        self.cur().log.push(Msg::Sys(text.into()));
    }

    fn new_chat(&mut self) {
        // Порожній відкритий чат не множимо.
        if self.cur().log.iter().all(|m| matches!(m, Msg::Sys(_))) && !self.cur().titled {
            return;
        }
        let ws = self.cur().workspace.clone();
        let agent = self.cur().agent;
        self.chats.insert(0, Chat { agent, workspace: ws, ..Default::default() });
        self.current = 0;
    }

    fn delete_chat(&mut self, ctx: &egui::Context, id: &str) {
        let Some(pos) = self.chats.iter().position(|c| c.id == id) else { return };
        // Перед видаленням — «сон» пам'яті для цього чату (факти лишаються спільними).
        let (c, key) = (self.client.clone(), self.chat_key(id));
        api::spawn(&self.tx, ctx, move || Event::SessionEnd { chat: String::new(), res: c.end_session(&key) });
        self.chats.remove(pos);
        if self.chats.is_empty() {
            self.chats.push(Chat { agent: self.settings.agent, ..Default::default() });
        }
        if self.current > pos || self.current >= self.chats.len() {
            self.current = self.current.saturating_sub(1);
        }
    }

    fn refresh_all(&mut self, ctx: &egui::Context) {
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || Event::Health(c.health()));
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || Event::Info(c.info()));
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || Event::Models(c.models()));
        self.refresh_user(ctx);
    }

    fn refresh_user(&mut self, ctx: &egui::Context) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::Facts(c.facts(&u)));
        self.refresh_adapters(ctx);
        self.refresh_tasks(ctx);
    }

    fn refresh_adapters(&self, ctx: &egui::Context) {
        let (c, user, model) = (self.client.clone(), self.user(), self.msg_model.clone());
        api::spawn(&self.tx, ctx, move || {
            let result = c.adapters(&user, &model);
            Event::Adapters(user, model, result)
        });
    }

    fn refresh_tasks(&mut self, ctx: &egui::Context) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::Tasks(c.tasks(&u)));
    }

    fn agent_available(&self) -> bool {
        self.info.as_ref().is_some_and(|i| i["agent"]["available"].as_bool() == Some(true))
    }

    fn web_available(&self) -> bool {
        self.info.as_ref().is_some_and(|info| info["web_available"].as_bool() == Some(true))
    }

    fn send(&mut self, ctx: &egui::Context, text: String) {
        let text = text.trim().to_string();
        if text.is_empty() || self.cur().busy {
            return;
        }
        let agent = self.cur().agent && self.agent_available();
        let web_search = self.search_web && self.web_available();
        let chat = self.cur();
        if !chat.titled && !chat.log.iter().any(|m| matches!(m, Msg::User(_))) {
            chat.title = title_from(&text);
        }
        chat.log.push(Msg::User(text.clone()));
        chat.log.push(Msg::Bot(Bot { text: "…".into(), pending: true, ..Default::default() }));
        let idx = chat.log.len() - 1;
        chat.busy = true;
        let (id, ws) = (chat.id.clone(), chat.workspace.clone());
        let max_ctx = chat.max_ctx;
        let profile = chat.agent_profile.clone();
        // Свіжий чат — угору списку.
        let cur = self.current;
        if cur != 0 {
            let c = self.chats.remove(cur);
            self.chats.insert(0, c);
            self.current = 0;
        }
        let model = if agent && self.msg_model == "(вбудована)" { "auto" } else { &self.msg_model };
        let (c, key, m) = (self.client.clone(), self.chat_key(&id), model.to_owned());
        if agent {
            let body = serde_json::json!({
                "user_id":key, "message":text, "workspace":ws, "model":m, "max_ctx":max_ctx, "profile":profile, "web_search":web_search
            });
            self.run_agent(ctx, id, idx, "/api/agent", body);
        } else {
            api::spawn_reply(&self.tx, ctx, c, id, idx, "/api/chat", serde_json::json!({
                "user_id":key, "message":text, "model":m, "max_ctx":max_ctx, "web_search":web_search
            }));
        }
    }

    /// Запускає завдання агента й запам'ятовує його ключ, щоб не загубити після закриття програми.
    fn run_agent(&mut self, ctx: &egui::Context, chat_id: String, idx: usize, path: &'static str, body: Value) {
        let request_id = format!("{}-{idx}", new_chat_id());
        let key = self.chat_key(&chat_id);
        let Some(chat) = self.chat_by_id(&chat_id) else { return };
        chat.busy = true;
        if let Some(Msg::Bot(b)) = chat.log.get_mut(idx) {
            b.request_id = Some(request_id.clone());
            b.live_status.clear();
            b.stopping = false;
        }
        api::spawn_agent(&self.tx, ctx, self.client.clone(), key, chat_id, idx, request_id, Some((path, body)));
    }

    /// Після запуску програми повертається до завдань, які сервер виконував без неї.
    fn rejoin_agents(&self, ctx: &egui::Context) {
        for chat in &self.chats {
            for (idx, message) in chat.log.iter().enumerate() {
                let Msg::Bot(Bot { request_id: Some(request_id), .. }) = message else { continue };
                api::spawn_agent(&self.tx, ctx, self.client.clone(), self.chat_key(&chat.id), chat.id.clone(), idx, request_id.clone(), None);
            }
        }
    }

    fn check_workspace(&mut self, ctx: &egui::Context) {
        let chat = self.cur();
        let (id, ws) = (chat.id.clone(), chat.workspace.clone());
        chat.ws_status = None;
        let (c, key) = (self.client.clone(), self.chat_key(&id));
        api::spawn(&self.tx, ctx, move || Event::Workspace { chat: id, res: c.set_workspace(&key, &ws) });
    }

    fn handle(&mut self, ctx: &egui::Context, ev: Event) {
        match ev {
            Event::Progress { chat, idx, event } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                let Some(Msg::Bot(b)) = ch.log.get_mut(idx) else { return };
                let text = event["text"].as_str().unwrap_or_default();
                match event["kind"].as_str() {
                    Some("text") => {
                        b.text = text.to_string();
                        b.live_status.clear();
                    }
                    Some("thought" | "stage") => b.live_status = text.to_string(),
                    Some("step") => {
                        let step = &event["step"];
                        let n = step["n"].as_u64().unwrap_or(0) as usize;
                        let view = serde_json::json!({"steps":[step]});
                        if let Some(line) = api::agent_steps(&view).pop() {
                            if n == b.steps.len() + 1 {
                                b.steps.push(line);
                            } else if let Some(old) = n.checked_sub(1).and_then(|i| b.steps.get_mut(i)) {
                                *old = line;
                            }
                        }
                    }
                    _ => {}
                }
            }
            Event::Chat { chat, idx, res } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                ch.busy = false;
                if let Some(Msg::Bot(b)) = ch.log.get_mut(idx) {
                    b.pending = false;
                    match res {
                        Ok(r) => {
                            let t = r["reply"].as_str().unwrap_or("");
                            b.text = if t.is_empty() { "(порожня відповідь)".into() } else { t.to_string() };
                            b.turn_id = r["turn_id"].as_str().map(str::to_string);
                            b.diag = api::diagnostics(&r);
                        }
                        Err(e) => {
                            b.text = format!("Помилка: {e}");
                            b.error = true;
                        }
                    }
                }
                self.refresh_user(ctx);
            }
            Event::Agent { chat, idx, res } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                ch.busy = false;
                if let Some(Msg::Bot(b)) = ch.log.get_mut(idx) {
                    b.pending = false;
                    b.confirm_busy = false;
                    b.request_id = None;
                    b.stopping = false;
                    match res {
                        Ok(r) => {
                            b.text = api::agent_answer(&r);
                            b.error = false;
                            b.diag = api::model_line(&r).into_iter().collect();
                            b.diag.extend(api::web_diagnostics(&r["web"]));
                            b.steps = api::agent_steps(&r);
                            b.step_logs = r["steps"].as_array().into_iter().flatten()
                                .filter_map(|s| Some((s["n"].as_u64()?, s["full_log"].as_str()?.to_owned())))
                                .collect();
                            b.turn_id = r["turn_id"].as_str().map(str::to_string);
                            b.resume = (r["resumable"] == true).then(|| r["run_id"].as_str().unwrap_or_default().to_string());
                            b.confirm = r["pending"].as_object().map(|p| {
                                (
                                    p.get("run_id").and_then(Value::as_str).unwrap_or("").to_string(),
                                    p.get("description").and_then(Value::as_str).unwrap_or("").to_string(),
                                )
                            });
                        }
                        Err(e) => {
                            b.text = format!("Помилка: {e}");
                            b.error = true;
                            b.confirm = None;
                            b.resume = None;
                        }
                    }
                }
                self.refresh_user(ctx);
            }
            Event::AgentStop { chat, idx, res } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                if let (Some(Msg::Bot(b)), Err(e)) = (ch.log.get_mut(idx), res) {
                    b.stopping = false;
                    b.live_status = format!("Не вдалося зупинити: {e}");
                }
            }
            Event::Tasks(r) => {
                if let (Ok(t), false) = (&r, self.reminded) {
                    self.reminded = true;
                    let items: Vec<String> = t["reminders"]
                        .as_array()
                        .map(|a| a.iter().map(|k| format!("{} (до {})", k["title"].as_str().unwrap_or(""), k["due"].as_str().unwrap_or(""))).collect())
                        .unwrap_or_default();
                    if !items.is_empty() {
                        self.sys(format!("Нагадування: {}", items.join("; ")));
                    }
                }
                self.tasks = r.ok();
            }
            Event::TaskAction(r) => {
                if let Err(e) = r {
                    self.sys(format!("Задачі: {e}"));
                }
                self.refresh_tasks(ctx);
            }
            Event::SessionEnd { chat, res } => {
                let text = match res {
                    Ok(j) => api::session_end_text(&j),
                    Err(e) => format!("Помилка: {e}"),
                };
                if let Some(ch) = self.chat_by_id(&chat) {
                    ch.log.push(Msg::Sys(text));
                }
                self.refresh_user(ctx);
            }
            Event::Workspace { chat, res } => {
                if let Some(ch) = self.chat_by_id(&chat) {
                    ch.ws_status = Some(match res {
                        Ok(v) => Ok(v["workspace"].as_str().unwrap_or("").to_string()),
                        Err(e) => Err(e),
                    });
                }
            }
            Event::MemoryCleared(res) => {
                self.sys(match res {
                    Ok(_) => "Пам'ять користувача стерто (для всіх чатів).".to_string(),
                    Err(e) => format!("Помилка: {e}"),
                });
                self.refresh_user(ctx);
            }
            Event::Facts(r) => self.facts = r.ok(),
            Event::Adapters(user, model, result) => {
                if self.user() == user && self.msg_model == model {
                    self.adapters = result.ok();
                }
            }
            Event::Models(r) => self.models = r.ok(),
            Event::ModelSelected { name, res } => {
                self.model_loading = None;
                match res {
                    Ok(r) => {
                        let secs = r["millis"].as_f64().unwrap_or(0.0) / 1000.0;
                        self.sys(format!("Модель «{name}» завантажено за {secs:.1} с. Стан діалогу почнеться з нуля."));
                        self.info = Some(r["info"].clone());
                    }
                    Err(e) => self.sys(format!("Не вдалося завантажити модель «{name}»: {e}. Працює попередня.")),
                }
                self.refresh_all(ctx);
            }
            Event::Info(r) => {
                if r.is_ok() {
                    self.conn = Conn::Ok;
                }
                self.info = r.ok();
            }
            Event::Health(r) => {
                self.conn = match r {
                    Ok(_) => Conn::Ok,
                    Err(e) => Conn::Err(e),
                };
            }
            Event::Feedback { chat, idx, what, res } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                if let Err(e) = res {
                    ch.log.push(Msg::Sys(format!("Не вдалося зберегти оцінку: {e}")));
                    return;
                }
                if let Some(Msg::Bot(b)) = ch.log.get_mut(idx) {
                    match what {
                        Feedback::Rating(r) => b.rating = r,
                        Feedback::Correction(_) => {
                            b.fix_saved = true;
                            b.fix_open = false;
                        }
                    }
                }
            }
            Event::TestConn(addr, r) => self.sys(match r {
                Ok(t) => format!("З'єднання з {addr} є (health: {t})."),
                Err(e) => format!("Немає з'єднання з {addr}: {e}"),
            }),
            Event::Rollback(res) => {
                self.sys(match res {
                    Ok(r) => format!(
                        "Адаптер відкочено. Активна: {}.",
                        r["active"].as_u64().map(|v| format!("v{v}")).unwrap_or_else(|| "базова модель".into())
                    ),
                    Err(e) => format!("Помилка: {e}"),
                });
                self.refresh_user(ctx);
            }
        }
    }

    fn end_session(&mut self, ctx: &egui::Context) {
        let id = self.cur().id.clone();
        let (c, key) = (self.client.clone(), self.chat_key(&id));
        api::spawn(&self.tx, ctx, move || Event::SessionEnd { chat: id, res: c.end_session(&key) });
    }

    fn clear_memory(&mut self, ctx: &egui::Context) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::MemoryCleared(c.clear_memory(&u)));
    }

    fn send_feedback(&mut self, ctx: &egui::Context, idx: usize, turn_id: String, what: Feedback) {
        let chat = self.cur().id.clone();
        let (c, key) = (self.client.clone(), self.chat_key(&chat));
        api::spawn(&self.tx, ctx, move || {
            let res = c.feedback(&key, &turn_id, &what);
            Event::Feedback { chat, idx, what, res }
        });
    }

    fn apply_settings(&mut self, ctx: &egui::Context) {
        self.draft.server = api::normalize_base(&self.draft.server);
        let server_changed = self.draft.server != self.settings.server || self.draft.timeout_secs != self.settings.timeout_secs;
        let user_changed = self.draft.user.trim() != self.settings.user.trim();
        self.settings = self.draft.clone();
        self.user_edit = self.settings.user.clone();
        ctx.set_visuals(if self.settings.dark { egui::Visuals::dark() } else { egui::Visuals::light() });
        ctx.set_zoom_factor(self.settings.zoom.clamp(0.6, 2.0));
        if server_changed {
            self.client = Client::new(&self.settings.server, self.settings.timeout_secs);
            self.conn = Conn::Unknown;
            self.info = None;
            self.facts = None;
            self.adapters = None;
            self.sys(format!("Сервер: {}", self.settings.server));
            self.refresh_all(ctx);
        } else if user_changed {
            self.refresh_user(ctx);
        }
    }

    // ---------- UI ----------

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.horizontal(|ui| {
            ui.heading("Kerno");
            let (dot, tip) = match &self.conn {
                Conn::Ok => (Color32::from_rgb(60, 190, 90), format!("Підключено: {}", self.settings.server)),
                Conn::Unknown => (Color32::GRAY, "Перевірка з'єднання…".to_string()),
                Conn::Err(e) => (Color32::from_rgb(220, 70, 60), e.clone()),
            };
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
            ui.painter().circle_filled(rect.center(), 5.0, dot);
            resp.on_hover_text(tip);
            ui.label(RichText::new(&self.settings.server).weak());
            ui.separator();
            ui.label("Користувач");
            let r = ui.add(egui::TextEdit::singleline(&mut self.user_edit).desired_width(110.0));
            if r.lost_focus() && self.user_edit.trim() != self.settings.user.trim() {
                self.settings.user = self.user_edit.trim().to_string();
                self.draft.user = self.settings.user.clone();
                self.refresh_user(&ctx);
            }
            ui.separator();
            if ui.button("Завершити сесію").on_hover_text("Консолідація пам'яті та скидання стану діалогу в цьому чаті").clicked() {
                self.end_session(&ctx);
            }
            if ui.button("Стерти пам'ять").on_hover_text("Стерти довготривалу пам'ять користувача (спільна для всіх чатів)").clicked() {
                self.clear_memory(&ctx);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("⚙ Налаштування").clicked() {
                    self.draft = self.settings.clone();
                    self.show_settings = !self.show_settings;
                }
                if ui.button("⟳").on_hover_text("Оновити стан сервера, пам'ять і адаптери").clicked() {
                    self.refresh_all(&ctx);
                }
            });
        });
        ui.horizontal(|ui| {
            if ui.selectable_label(self.settings.show_chats, "☰ Чати").on_hover_text("Показати або сховати список чатів").clicked() {
                self.settings.show_chats = !self.settings.show_chats;
            }
            ui.separator();
            self.model_picker(ui);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.selectable_label(self.settings.show_side, "Панель").on_hover_text("Задачі, пам'ять, адаптери, модель").clicked() {
                    self.settings.show_side = !self.settings.show_side;
                }
            });
        });
    }

    fn select_model(&mut self, ctx: &egui::Context, name: String) {
        if self.model_loading.is_some() {
            return;
        }
        self.model_loading = Some(name.clone());
        self.sys(format!("Завантаження моделі «{name}»…"));
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || {
            let res = c.select_model(&name);
            Event::ModelSelected { name, res }
        });
    }

    fn model_picker(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.label("Модель");
        let Some(m) = &self.models else {
            ui.label(RichText::new("—").weak()).on_hover_text("Сервер не віддає список моделей (/api/models)");
            return;
        };
        if let Some(name) = &self.model_loading {
            ui.spinner();
            ui.label(RichText::new(format!("{name}…")).weak());
            return;
        }
        let active = m["active"].as_str().unwrap_or("").to_string();
        let list = m["models"].as_array().cloned().unwrap_or_default();
        let mut chosen: Option<String> = None;
        let dir_hint = match m["models_dir"].as_str() {
            Some(d) => format!("Тека моделей на сервері: {d}"),
            None => "Тека моделей не задана: додайте models_dir у kerno.toml поруч із сервером".to_string(),
        };
        let r = egui::ComboBox::from_id_salt("model")
            .selected_text(if active.is_empty() { "—".to_string() } else { active.clone() })
            .width(170.0)
            .show_ui(ui, |ui| {
                for e in &list {
                    let name = e["name"].as_str().unwrap_or("").to_string();
                    let size = e["size_bytes"].as_f64().unwrap_or(0.0);
                    let desc = e["description"].as_str().unwrap_or("");
                    let label = if size > 0.0 { format!("{name}  ({})", human_size(size)) } else { name.clone() };
                    let resp = ui.selectable_label(name == active, label).on_hover_text(desc);
                    if resp.clicked() && name != active {
                        chosen = Some(name);
                    }
                }
            });
        r.response.on_hover_text(dir_hint);
        if let Some(name) = chosen {
            self.select_model(&ctx, name);
        }
        if ui.small_button("⟳").on_hover_text("Пересканувати теку моделей").clicked() {
            let c = self.client.clone();
            api::spawn(&self.tx, &ctx, move || Event::Models(c.models()));
        }
    }

    /// Пише чати в chats.json, якщо вони змінилися.
    fn save_chats(&mut self) {
        self.last_save = std::time::Instant::now();
        let Some(path) = chats_path() else { return };
        let Ok(json) = serde_json::to_string(&self.chats) else { return };
        if json == self.saved_chats {
            return;
        }
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, &json).and_then(|_| std::fs::rename(&tmp, &path)).is_ok() {
            self.saved_chats = json;
        }
    }

    fn chats_panel(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        if ui.add_sized([ui.available_width(), 30.0], egui::Button::new(RichText::new("+ Новий чат").strong())).on_hover_text("Ctrl+N").clicked() {
            self.new_chat();
        }
        ui.add_space(4.0);
        ui.add(egui::TextEdit::singleline(&mut self.chat_filter).hint_text("🔍 Пошук чатів").desired_width(f32::INFINITY));
        ui.add_space(4.0);
        let filter = self.chat_filter.trim().to_lowercase();
        let mut open: Option<usize> = None;
        let mut rename_done = false;
        let mut cancel_rename = false;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for (i, chat) in self.chats.iter().enumerate() {
                if !filter.is_empty()
                    && !chat.title.to_lowercase().contains(&filter)
                    && !chat.log.iter().any(|m| matches!(m, Msg::User(t) if t.to_lowercase().contains(&filter)))
                {
                    continue;
                }
                if let Some((rid, name)) = &mut self.renaming {
                    if *rid == chat.id {
                        let r = ui.add(egui::TextEdit::singleline(name).desired_width(f32::INFINITY).id_salt("rename"));
                        if !r.has_focus() && !r.lost_focus() && !ui.ctx().memory(|m| m.focused().is_some()) {
                            r.request_focus();
                        }
                        if r.lost_focus() || ui.input(|i| i.key_pressed(Key::Enter)) {
                            rename_done = true;
                        }
                        if ui.input(|i| i.key_pressed(Key::Escape)) {
                            cancel_rename = true;
                        }
                        continue;
                    }
                }
                let mut label = String::new();
                if chat.agent {
                    label.push_str("🛠 ");
                }
                label.push_str(&chat.title);
                let resp = ui
                    .with_layout(egui::Layout::top_down_justified(egui::Align::Min), |ui| {
                        ui.add(egui::Button::selectable(i == self.current, RichText::new(label)).truncate().min_size(egui::vec2(0.0, 26.0)))
                    })
                    .inner
                    .on_hover_text(if chat.workspace.is_empty() { chat.title.clone() } else { format!("{}\n📁 {}", chat.title, chat.workspace) });
                if resp.clicked() {
                    open = Some(i);
                }
                if resp.double_clicked() {
                    self.renaming = Some((chat.id.clone(), chat.title.clone()));
                }
                resp.context_menu(|ui| {
                    if ui.button("Перейменувати").clicked() {
                        self.renaming = Some((chat.id.clone(), chat.title.clone()));
                        ui.close();
                    }
                    if ui.button("Копіювати як текст").clicked() {
                        ctx.copy_text(chat_as_text(chat));
                        ui.close();
                    }
                    if ui.button("Видалити…").clicked() {
                        self.deleting = Some(chat.id.clone());
                        ui.close();
                    }
                });
            }
        });
        if cancel_rename {
            self.renaming = None;
        }
        if rename_done {
            if let Some((id, name)) = self.renaming.take() {
                let name = name.trim().to_string();
                if let Some(c) = self.chat_by_id(&id) {
                    if !name.is_empty() {
                        c.title = name;
                        c.titled = true;
                    }
                }
            }
        }
        if let Some(i) = open {
            self.current = i;
        }
    }

    fn delete_dialog(&mut self, ctx: &egui::Context, id: &str) {
        let title = self.chats.iter().find(|c| c.id == id).map(|c| c.title.clone()).unwrap_or_default();
        let mut close = false;
        let mut delete = false;
        egui::Window::new("Видалити чат?").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, -60.0]).show(ctx, |ui| {
            ui.label(format!("Чат «{title}» буде видалено з цієї програми. Довготривала пам'ять про вас лишиться."));
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                delete = ui.button(RichText::new("Видалити").color(Color32::from_rgb(230, 90, 80))).clicked();
                close = ui.button("Скасувати").clicked();
            });
        });
        if delete {
            self.delete_chat(ctx, id);
        }
        if delete || close {
            self.deleting = None;
        }
    }

    /// Рядок над діалогом: назва чату, режим агента й workspace.
    fn chat_header(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let avail = self.agent_available();
        let profiles: Vec<_> = self.info.as_ref()
            .and_then(|info| info["agent"]["profiles"].as_array())
            .into_iter().flatten()
            .filter_map(|profile| Some((profile["id"].as_str()?, profile["label"].as_str()?)))
            .collect();
        let recent: Vec<String> = {
            let mut v: Vec<String> = self.chats.iter().map(|c| c.workspace.clone()).filter(|w| !w.is_empty()).collect();
            v.sort();
            v.dedup();
            v
        };
        let mut check = false;
        let chat = &mut self.chats[self.current];
        let recent: Vec<String> = recent.into_iter().filter(|w| *w != chat.workspace).collect();
        ui.horizontal_wrapped(|ui| {
            ui.add(egui::Label::new(RichText::new(&chat.title).strong().size(16.0)).truncate());
            if ui.small_button("✏").on_hover_text("Перейменувати чат").clicked() {
                self.renaming = Some((chat.id.clone(), chat.title.clone()));
                self.settings.show_chats = true;
            }
            ui.separator();
            ui.add_enabled(avail, egui::Checkbox::new(&mut chat.agent, "🛠 Агент")).on_hover_text(if avail {
                "Агент думає по кроках і викликає інструменти: калькулятор, дата, задачі, файли, пам'ять, пошук, код"
            } else {
                "Агент працює лише з готовою моделлю Hugging Face: виберіть її в списку «Модель»"
            });
            if chat.agent && !profiles.is_empty() {
                let selected = profiles.iter().find(|(id, _)| *id == chat.agent_profile)
                    .map_or("Загальний", |(_, label)| *label);
                egui::ComboBox::from_id_salt("agent_profile")
                    .selected_text(selected)
                    .show_ui(ui, |ui| {
                        for (id, label) in &profiles {
                            ui.selectable_value(&mut chat.agent_profile, (*id).to_owned(), *label);
                        }
                    });
            }
            ui.label("Контекст HF");
            egui::ComboBox::from_id_salt("chat_context")
                .selected_text(chat.max_ctx.map_or_else(|| "Авто".into(), |n| n.to_string()))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut chat.max_ctx, None, "Авто");
                    for size in [2048, 4096, 8192, 16384, 32768, 65536, 131072] {
                        ui.selectable_value(&mut chat.max_ctx, Some(size), size.to_string());
                    }
                })
                .response
                .on_hover_text("«Авто» бере значення сервера. Вибране число діє до межі чекпойнта.");
            if chat.busy {
                ui.spinner();
            }
        });
        if !chat.agent {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("📁 Workspace");
            let editing = chat.ws_edit.get_or_insert_with(|| chat.workspace.clone());
            let r = ui.add(
                egui::TextEdit::singleline(editing)
                    .hint_text("/шлях/до/проєкту на машині сервера")
                    .desired_width((ui.available_width() - 24.0).clamp(80.0, 420.0)),
            );
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            match &chat.ws_status {
                Some(Ok(p)) if p.is_empty() => {
                    ui.label(RichText::new("без проєкту").weak());
                }
                Some(Ok(p)) => {
                    ui.label(RichText::new("✔").color(Color32::from_rgb(60, 190, 90))).on_hover_text(format!("Агент працює з {p}"));
                }
                Some(Err(e)) => {
                    ui.label(RichText::new("✖").color(Color32::from_rgb(220, 70, 60))).on_hover_text(e.clone());
                }
                None => {}
            }
            if !recent.is_empty() {
                egui::ComboBox::from_id_salt(("ws-recent", &chat.id)).selected_text("недавні").width(80.0).show_ui(ui, |ui| {
                    for w in &recent {
                        if ui.selectable_label(false, w).clicked() {
                            *editing = w.clone();
                            check = true;
                        }
                    }
                });
            }
            if ui.button("Застосувати").clicked() || enter {
                check = true;
            }
            if !chat.workspace.is_empty() && ui.button("Прибрати").on_hover_text("Прибрати workspace з цього чату").clicked() {
                editing.clear();
                check = true;
            }
            if check {
                chat.workspace = editing.trim().to_string();
            }
        });
        if let Some(Err(e)) = &chat.ws_status {
            ui.label(RichText::new(e).small().color(Color32::from_rgb(220, 70, 60)));
        }
        if check {
            self.check_workspace(&ctx);
        }
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.heading("Задачі");
            let mut done_id = None;
            match self.tasks.as_ref().and_then(|t| t["open"].as_array()).filter(|a| !a.is_empty()) {
                Some(open) => {
                    let now = self.tasks.as_ref().and_then(|t| t["now"].as_str()).unwrap_or("").to_string();
                    for t in open {
                        ui.horizontal_wrapped(|ui| {
                            let mut c = false;
                            if ui.checkbox(&mut c, "").on_hover_text("Позначити виконаною").changed() {
                                done_id = t["id"].as_u64();
                            }
                            ui.label(t["title"].as_str().unwrap_or(""));
                            if let Some(d) = t["due"].as_str() {
                                let late = !now.is_empty() && d < now.as_str();
                                let txt = RichText::new(if late { format!("прострочено {d}") } else { format!("до {d}") }).small();
                                ui.label(if late { txt.color(Color32::from_rgb(220, 70, 60)) } else { txt.weak() });
                            }
                        });
                    }
                }
                None => {
                    ui.label(RichText::new("немає відкритих задач").weak());
                }
            }
            let mut add = false;
            ui.horizontal(|ui| {
                let w = ui.available_width();
                let r1 = ui.add(egui::TextEdit::singleline(&mut self.task_title).hint_text("Нова задача").desired_width(w * 0.5));
                let r2 = ui.add(egui::TextEdit::singleline(&mut self.task_due).hint_text("завтра 9:00").desired_width(w * 0.3));
                let enter = (r1.lost_focus() || r2.lost_focus()) && ui.input(|i| i.key_pressed(Key::Enter));
                add = ui.button("+").clicked() || enter;
            });
            if add && !self.task_title.trim().is_empty() {
                let (c, u) = (self.client.clone(), self.user());
                let args = serde_json::json!({ "title": std::mem::take(&mut self.task_title).trim(), "due": std::mem::take(&mut self.task_due).trim() });
                api::spawn(&self.tx, &ctx, move || Event::TaskAction(c.tool(&u, "task_add", args)));
            }
            if let Some(id) = done_id {
                let (c, u) = (self.client.clone(), self.user());
                api::spawn(&self.tx, &ctx, move || Event::TaskAction(c.tool(&u, "task_done", serde_json::json!({ "id": id }))));
            }
            ui.add_space(8.0);
            ui.separator();
            ui.heading("Довготривала пам'ять");
            match self.facts.as_ref().and_then(Value::as_array) {
                Some(a) if !a.is_empty() => {
                    for f in a {
                        ui.horizontal_wrapped(|ui| {
                            let sem = f["kind"].as_str() == Some("Semantic");
                            ui.label(RichText::new(if sem { "сем." } else { "епіз." }).small().strong());
                            ui.label(format!("{} (сила {:.2})", f["text"].as_str().unwrap_or(""), f["strength"].as_f64().unwrap_or(0.0)));
                        });
                    }
                }
                _ => {
                    ui.label(RichText::new("порожньо").weak());
                }
            }
            ui.add_space(8.0);
            ui.separator();
            ui.heading("LoRA-адаптери");
            let mut rollback = false;
            match &self.adapters {
                Some(a) if a["versions"].as_array().is_some_and(|v| !v.is_empty()) => {
                    ui.label(format!(
                        "Активна: {}",
                        a["active"].as_u64().map(|v| format!("v{v}")).unwrap_or_else(|| "базова модель".into())
                    ));
                    for m in a["versions"].as_array().unwrap().iter().rev() {
                        ui.horizontal_wrapped(|ui| {
                            let ok = m["accepted"].as_bool().unwrap_or(false);
                            ui.label(RichText::new(format!("{} v{}", if ok { "✓" } else { "✗" }, m["version"])).small().strong());
                            ui.label(format!("{} прикл. · {}", m["filter"]["used"], m["reason"].as_str().unwrap_or("")));
                        });
                    }
                    rollback = ui.button("Відкотити до попередньої").clicked();
                }
                _ => {
                    ui.label(RichText::new("ще не навчено (потрібна навчена модель і оцінки відповідей)").weak());
                }
            }
            if rollback {
                let (c, u, model) = (self.client.clone(), self.user(), self.msg_model.clone());
                api::spawn(&self.tx, &ctx, move || Event::Rollback(c.rollback(&u, &model)));
            }
            ui.add_space(8.0);
            ui.separator();
            ui.heading("Модель");
            if let Some(a) = self.models.as_ref().and_then(|m| m["active"].as_str()) {
                ui.label(RichText::new(a).strong());
            }
            if let Some(code) = self.models.as_ref().and_then(|m| m["roles"]["code"].as_str()) {
                ui.label(format!("Для коду: {code}"));
            }
            match &self.info {
                Some(i) => info_ui(ui, i),
                None => {
                    ui.label(RichText::new(match &self.conn {
                        Conn::Err(e) => format!("недоступно: {e}"),
                        _ => "завантаження…".into(),
                    })
                    .weak());
                }
            }
        });
    }

    fn chat_log(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let mut actions: Vec<(usize, String, Feedback)> = Vec::new();
        let mut confirms: Vec<(usize, String, bool)> = Vec::new();
        let mut resumes: Vec<(usize, String)> = Vec::new();
        let mut stop = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
            let width = ui.available_width();
            let chat = &mut self.chats[self.current];
            if !chat.log.iter().any(|m| !matches!(m, Msg::Sys(_))) {
                ui.add_space(40.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new(if chat.agent { "Агент готовий до роботи" } else { "Почніть розмову" }).heading().weak());
                    ui.label(RichText::new(if chat.agent {
                        "Агент думає по кроках і викликає інструменти. Задайте workspace вище, щоб він працював з вашим кодом."
                    } else {
                        "Enter — надіслати, Shift+Enter — новий рядок, Ctrl+N — новий чат."
                    }).weak());
                });
                ui.add_space(20.0);
            }
            for (idx, m) in chat.log.iter_mut().enumerate() {
                match m {
                    Msg::User(t) => {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                            bubble(ui, ui.visuals().selection.bg_fill.gamma_multiply(0.6), width * 0.75, |ui| {
                                ui.add(egui::Label::new(RichText::new(t.as_str()).color(Color32::WHITE)).wrap().selectable(true));
                            });
                        });
                    }
                    Msg::Sys(t) => {
                        ui.vertical_centered(|ui| {
                            ui.add(egui::Label::new(RichText::new(t.as_str()).italics().weak()).wrap());
                        });
                    }
                    Msg::Bot(b) => {
                        let fill = ui.visuals().faint_bg_color;
                        bubble(ui, fill, width * 0.85, |ui| {
                            if b.pending || b.confirm_busy {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    let label = if b.live_status.is_empty() { "Готується відповідь…" } else { &b.live_status };
                                    ui.add(egui::Label::new(label).wrap().selectable(true));
                                });
                                if b.request_id.is_some() {
                                    let label = if b.stopping { "Зупиняється…" } else { "Стоп" };
                                    if ui.add_enabled(!b.stopping, egui::Button::new(label))
                                        .on_hover_text("Зупинити завдання. Виконані кроки збережуться").clicked()
                                    {
                                        b.stopping = true;
                                        stop = Some(idx);
                                    }
                                }
                            }
                            if b.error {
                                ui.add(egui::Label::new(RichText::new(b.text.as_str()).color(Color32::from_rgb(230, 90, 80))).wrap().selectable(true));
                            } else {
                                rich_text(ui, &b.text, idx);
                            }
                            if !b.steps.is_empty() {
                                egui::CollapsingHeader::new(format!("Кроки агента ({})", b.steps.len())).id_salt(("steps", idx)).default_open(b.steps.len() <= 3).show(ui, |ui| {
                                    for line in &b.steps {
                                        ui.add(egui::Label::new(RichText::new(line.as_str()).small()).wrap().selectable(true));
                                    }
                                });
                            }
                            for (step, log) in &b.step_logs {
                                egui::CollapsingHeader::new(format!("Лог або diff кроку {step}"))
                                    .id_salt(("agent-log", idx, step))
                                    .show(ui, |ui| {
                                        egui::ScrollArea::vertical()
                                            .id_salt(("agent-log-scroll", idx, step))
                                            .max_height(240.0)
                                            .show(ui, |ui| {
                                                ui.add(egui::Label::new(RichText::new(log).monospace()).wrap().selectable(true));
                                            });
                                    });
                            }
                            if b.pending || b.confirm_busy {
                                return;
                            }
                            if let Some((run_id, desc)) = &b.confirm {
                                egui::Frame::new().stroke(egui::Stroke::new(1.0, Color32::from_rgb(217, 164, 0))).corner_radius(8.0).inner_margin(8).show(ui, |ui| {
                                    ui.label("⚠ Підтвердити дію агента?");
                                    egui::ScrollArea::vertical()
                                        .id_salt(("confirmation", idx))
                                        .max_height(240.0)
                                        .show(ui, |ui| {
                                            ui.add(egui::Label::new(RichText::new(desc).monospace()).wrap().selectable(true));
                                        });
                                    ui.horizontal(|ui| {
                                        if b.confirm_busy {
                                            ui.spinner();
                                            ui.label("агент продовжує…");
                                        } else {
                                            if ui.button(RichText::new("Дозволити").strong()).clicked() {
                                                confirms.push((idx, run_id.clone(), true));
                                            }
                                            if ui.button("Відхилити").clicked() {
                                                confirms.push((idx, run_id.clone(), false));
                                            }
                                        }
                                    });
                                });
                            }
                            if let Some(run_id) = &b.resume {
                                if ui.add_enabled(!chat.busy, egui::Button::new(RichText::new("Продовжити").strong()))
                                    .on_hover_text("Продовжити з останнього кроку з новим лімітом часу й кроків").clicked()
                                {
                                    resumes.push((idx, run_id.clone()));
                                }
                            }
                            let Some(turn) = b.turn_id.clone() else { return };
                            ui.horizontal_wrapped(|ui| {
                                if ui.small_button("Копіювати").on_hover_text("Копіювати відповідь").clicked() {
                                    ui.ctx().copy_text(b.text.clone());
                                }
                                if ui.selectable_label(b.rating == 1, "👍").on_hover_text("Добра відповідь: використати для донавчання").clicked() {
                                    actions.push((idx, turn.clone(), Feedback::Rating(1)));
                                }
                                if ui.selectable_label(b.rating == -1, "👎").on_hover_text("Погана відповідь: не вчитися на ній").clicked() {
                                    actions.push((idx, turn.clone(), Feedback::Rating(-1)));
                                }
                                if b.fix_saved {
                                    ui.label(RichText::new("Виправлення збережено, модель врахує його під час донавчання.").weak());
                                } else if ui.button("Виправити").clicked() {
                                    b.fix_open = !b.fix_open;
                                    b.fix_focus = b.fix_open;
                                }
                            });
                            if b.fix_open && !b.fix_saved {
                                ui.horizontal(|ui| {
                                    let r = ui.add(
                                        egui::TextEdit::singleline(&mut b.fix_text)
                                            .hint_text("Як мала б звучати відповідь… (Enter — зберегти)")
                                            .desired_width((ui.available_width() - 90.0).max(40.0)),
                                    );
                                    if std::mem::take(&mut b.fix_focus) {
                                        r.request_focus();
                                    }
                                    let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                                    if (ui.button("Зберегти").clicked() || enter) && !b.fix_text.trim().is_empty() {
                                        actions.push((idx, turn.clone(), Feedback::Correction(b.fix_text.trim().to_string())));
                                    }
                                });
                            }
                            if b.diag.is_empty() {
                                return;
                            }
                            egui::CollapsingHeader::new("Як модель обробила запит").id_salt(("diag", idx)).show(ui, |ui| {
                                for line in &b.diag {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("•");
                                        ui.add(egui::Label::new(line.as_str()).wrap());
                                    });
                                }
                            });
                        });
                    }
                }
                ui.add_space(6.0);
            }
        });
        for (idx, turn, what) in actions {
            self.send_feedback(&ctx, idx, turn, what);
        }
        for (idx, run_id, approve) in confirms {
            let chat = self.cur();
            if let Some(Msg::Bot(b)) = chat.log.get_mut(idx) {
                b.confirm_busy = true;
            }
            let id = chat.id.clone();
            let body = serde_json::json!({"user_id":self.chat_key(&id), "run_id":run_id, "approve":approve});
            self.run_agent(&ctx, id, idx, "/api/agent/confirm", body);
        }
        for (idx, run_id) in resumes {
            let chat = self.cur();
            if let Some(Msg::Bot(b)) = chat.log.get_mut(idx) {
                b.confirm_busy = true;
                b.text.clear();
            }
            let id = chat.id.clone();
            let body = serde_json::json!({"user_id":self.chat_key(&id), "run_id":run_id});
            self.run_agent(&ctx, id, idx, "/api/agent/resume", body);
        }
        if let Some(idx) = stop {
            let id = self.cur().id.clone();
            let (c, key) = (self.client.clone(), self.chat_key(&id));
            api::spawn(&self.tx, &ctx, move || Event::AgentStop { chat: id, idx, res: c.stop_agent(&key) });
        }
    }

    fn input_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let id = egui::Id::unique("kerno-input");
        let busy = self.cur().busy;
        // Enter — надіслати, Shift+Enter — новий рядок.
        let enter = ui.memory(|m| m.has_focus(id)) && ui.input_mut(|i| !i.modifiers.shift && i.consume_key(Modifiers::NONE, Key::Enter));
        let mut send = false;
        let hint = if self.cur().agent {
            "Повідомлення або посилання на GitHub issue в першому рядку…"
        } else {
            "Напишіть повідомлення… (Enter — надіслати, Shift+Enter — новий рядок)"
        };
        self.message_model_picker(ui);
        ui.add_enabled(self.web_available(), egui::Checkbox::new(&mut self.search_web, "Пошук в інтернеті"))
            .on_disabled_hover_text("Увімкніть вебпошук на сервері через --web або [web] enabled = true");
        ui.horizontal(|ui| {
            let btn_w = 110.0;
            let r = ui.add(
                egui::TextEdit::multiline(&mut self.chats[self.current].input)
                    .id(id)
                    .hint_text(hint)
                    .desired_rows(2)
                    .desired_width(ui.available_width() - btn_w - 8.0),
            );
            let b = ui.add_enabled(!busy, egui::Button::new(RichText::new("Надіслати").strong()).min_size(egui::vec2(btn_w, 36.0)));
            send = enter || b.clicked();
            if send {
                r.request_focus();
            }
        });
        if send && !busy {
            let text = std::mem::take(&mut self.cur().input);
            self.send(&ctx, text);
        }
    }

    /// Вибір моделі для наступних повідомлень: автоматично (сервер дивиться, чи запит про код),
    /// розмовна, модель для коду або будь-яка готова модель з теки моделей.
    fn message_model_picker(&mut self, ui: &mut egui::Ui) {
        let Some(m) = &self.models else { return };
        let roles = &m["roles"];
        let (chat, code) = (roles["chat"].as_str(), roles["code"].as_str());
        let hf: Vec<String> = m["models"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter(|x| x["kind"].as_str() == Some("hf"))
                    .filter_map(|x| x["name"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        if chat.is_none() && code.is_none() && hf.is_empty() {
            return;
        }
        let agent = self.chats[self.current].agent;
        let loaded: Vec<&str> = roles["loaded"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        let mark = |n: &str| if loaded.contains(&n) { format!("{n} ●") } else { n.to_string() };
        let label = |v: &str| match v {
            "auto" => "Авто: за змістом запиту".to_string(),
            "(вбудована)" => "Гібрид Kerno".to_string(),
            "chat" => format!("Розмова: {}", chat.unwrap_or("основна модель")),
            "code" => format!("Код: {}", code.unwrap_or("основна модель")),
            n => n.to_string(),
        };
        let mut choice = self.msg_model.clone();
        if agent && choice == "(вбудована)" {
            choice = "auto".into();
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("Модель повідомлення:").weak());
            egui::ComboBox::from_id_salt("msg-model")
                .selected_text(label(&choice))
                .width(280.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut choice, "auto".into(), label("auto"))
                        .on_hover_text("Diff, код, «виправ тест» і агент з робочою текою коду — модель для коду, решта — розмовна");
                    if !agent {
                        ui.selectable_value(&mut choice, "(вбудована)".into(), "Гібрид Kerno");
                    }
                    ui.selectable_value(&mut choice, "chat".into(), label("chat"));
                    if code.is_some() {
                        ui.selectable_value(&mut choice, "code".into(), label("code"));
                    }
                    ui.separator();
                    for n in &hf {
                        ui.selectable_value(&mut choice, n.clone(), mark(n));
                    }
                });
            if !loaded.is_empty() {
                ui.label(RichText::new(format!("у пам'яті: {}", loaded.join(", "))).weak().small())
                    .on_hover_text("Якщо RAM не вистачає на дві моделі, інша вивантажується і завантажиться знову за потреби (~5–15 с)");
            }
        });
        if self.msg_model != choice {
            self.msg_model = choice;
            self.adapters = None;
            self.refresh_adapters(ui.ctx());
        }
    }

    fn settings_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_settings;
        let mut save = false;
        let mut test = false;
        egui::Window::new("Налаштування").open(&mut open).collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, -80.0]).show(ctx, |ui| {
            egui::Grid::new("settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Адреса сервера");
                ui.add(egui::TextEdit::singleline(&mut self.draft.server).desired_width(260.0).hint_text("http://127.0.0.1:8080"));
                ui.end_row();
                ui.label("Користувач (user_id)");
                ui.add(egui::TextEdit::singleline(&mut self.draft.user).desired_width(260.0));
                ui.end_row();
                ui.label("Тайм-аут з’єднання, с")
                    .on_hover_text("Для чату й агента це час очікування на оновлення. Для інших запитів це загальний ліміт.");
                ui.add(egui::DragValue::new(&mut self.draft.timeout_secs).range(5..=3600));
                ui.end_row();
                ui.label("Тема");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut self.draft.dark, true, "темна");
                    ui.radio_value(&mut self.draft.dark, false, "світла");
                });
                ui.end_row();
                ui.label("Масштаб");
                ui.add(egui::Slider::new(&mut self.draft.zoom, 0.7..=1.6).step_by(0.05).custom_formatter(|v, _| format!("{:.0}%", v * 100.0)));
                ui.end_row();
                ui.label("Нові чати");
                ui.checkbox(&mut self.draft.agent, "у режимі агента");
                ui.end_row();
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                save = ui.button("Зберегти").clicked();
                test = ui.button("Перевірити з'єднання").clicked();
            });
        });
        if test {
            let c = Client::new(&self.draft.server, self.draft.timeout_secs.min(10));
            let addr = api::normalize_base(&self.draft.server);
            api::spawn(&self.tx, ctx, move || Event::TestConn(addr, c.health()));
        }
        if save {
            self.apply_settings(ctx);
            open = false;
        }
        self.show_settings = open;
    }
}

/// Текст відповіді з блоками коду ``` (моноширинний шрифт і кнопка «копіювати»).
fn rich_text(ui: &mut egui::Ui, text: &str, idx: usize) {
    for (n, (is_code, lang, part)) in split_code(text).into_iter().enumerate() {
        if !is_code {
            let t = part.trim_matches('\n');
            if !t.is_empty() {
                ui.add(egui::Label::new(t).wrap().selectable(true));
            }
            continue;
        }
        egui::Frame::new()
            .fill(ui.visuals().extreme_bg_color)
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(if lang.is_empty() { "код" } else { lang.as_str() }).small().weak());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Копіювати").on_hover_text("Копіювати код").clicked() {
                            ui.ctx().copy_text(part.clone());
                        }
                    });
                });
                egui::ScrollArea::both()
                    .id_salt(("code", idx, n))
                    .max_width(ui.available_width())
                    .max_height(240.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(RichText::new(part.as_str()).monospace()).extend().selectable(true));
                    });
            });
    }
}

/// Ділить текст на звичайні шматки й блоки коду: (це код, мова, вміст).
fn split_code(text: &str) -> Vec<(bool, String, String)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        out.push((false, String::new(), rest[..start].to_string()));
        let after = &rest[start + 3..];
        let (lang, body) = match after.find('\n') {
            Some(nl) => (after[..nl].trim().to_string(), &after[nl + 1..]),
            None => (String::new(), after),
        };
        match body.find("```") {
            Some(end) => {
                out.push((true, lang, body[..end].trim_end_matches('\n').to_string()));
                rest = &body[end + 3..];
            }
            None => {
                out.push((true, lang, body.trim_end_matches('\n').to_string()));
                rest = "";
            }
        }
    }
    if !rest.is_empty() {
        out.push((false, String::new(), rest.to_string()));
    }
    out
}

/// Файл з чатами: ~/.local/share/kerno-gui/chats.json (Linux).
fn chats_path() -> Option<std::path::PathBuf> {
    eframe::storage_dir("kerno-gui").map(|d| d.join("chats.json"))
}

fn chat_as_text(chat: &Chat) -> String {
    let mut s = format!("# {}\n\n", chat.title);
    for m in &chat.log {
        match m {
            Msg::User(t) => s.push_str(&format!("**Ви:** {t}\n\n")),
            Msg::Bot(b) if !b.pending => s.push_str(&format!("**Kerno:** {}\n\n", b.text)),
            Msg::Sys(t) => s.push_str(&format!("_{t}_\n\n")),
            _ => {}
        }
    }
    s
}

const WELCOME: &str = "Це десктоп-чат для сервера Kerno. Чати ліворуч зберігаються між запусками; пам'ять про вас спільна для всіх чатів. Під кожною відповіддю — діагностика: роутер, пам'ять, speculative decoding, early exit, MoE.";

fn bubble(ui: &mut egui::Ui, fill: Color32, max_w: f32, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new().fill(fill).corner_radius(10.0).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
        ui.set_width((max_w - 24.0).max(0.0));
        add(ui);
    });
}

fn info_ui(ui: &mut egui::Ui, i: &Value) {
    if let Some(h) = i["hf"].as_object() {
        let c = &h["config"];
        let n = |v: &Value| v.as_u64().unwrap_or(0);
        egui::Grid::new("hf-info").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
            let mut row = |k: &str, v: String| {
                ui.label(RichText::new(k).weak());
                ui.label(v);
                ui.end_row();
            };
            row("Тип", "готова модель Hugging Face".into());
            row("Архітектура", c["architecture"].as_str().unwrap_or("?").to_string());
            row("Ваги", if c["bitnet"].as_bool() == Some(true) { "тернарні (BitNet b1.58)".into() } else { "звичайні".into() });
            row("Параметрів", fmt_num(n(&h["total_params"])));
            row("Розмір ваг", human_size(n(&h["weight_bytes"]) as f64));
            row("Шарів / прихований", format!("{} / {}", n(&c["layers"]), n(&c["hidden"])));
            row("Словник", fmt_num(n(&c["vocab"])));
            row("Максимум контексту моделі", fmt_num(n(&c["max_ctx"])));
            if h["default_context"].is_number() {
                row("Контекст в «Авто»", fmt_num(n(&h["default_context"])));
            }
            row("Температура", format!("{:.2}", h["sampling"]["temperature"].as_f64().unwrap_or(0.0)));
        });
        return;
    }
    let num = |k: &str| i[k].as_u64().unwrap_or(0);
    let trained = i["trained"].as_bool().unwrap_or(false);
    egui::Grid::new("info").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
        let mut row = |k: &str, v: String| {
            ui.label(RichText::new(k).weak());
            ui.label(v);
            ui.end_row();
        };
        row("Ваги", if trained { "навчена".into() } else { "випадкові".into() });
        row("Точність", i["target_precision"].as_str().unwrap_or("?").to_string());
        row("Draft", i["draft_kind"].as_str().unwrap_or("?").to_string());
        row("Токенізатор", format!("{} (словник {})", i["tokenizer"].as_str().unwrap_or("?"), num("vocab")));
        row("Параметрів", fmt_num(num("total_params")));
        row("Активних на токен", fmt_num(num("active_params_per_token")));
        row("Розмір ваг", format!("{} (f32: {})", api::kb(num("weight_bytes") as f64), api::kb(num("weight_bytes_f32") as f64)));
        row("Draft-ваги", api::kb(num("draft_weight_bytes") as f64));
    });
    if let Some(rows) = i["state_vs_transformer"].as_array().filter(|a| !a.is_empty()) {
        ui.add_space(4.0);
        ui.label(RichText::new("Стан гібрида проти KV-кешу Transformer").strong());
        egui::Grid::new("svt").num_columns(3).striped(true).show(ui, |ui| {
            ui.label("контекст");
            ui.label("гібрид");
            ui.label("Transformer");
            ui.end_row();
            for r in rows {
                ui.label(fmt_num(r[0].as_u64().unwrap_or(0)));
                ui.label(api::kb(r[1].as_f64().unwrap_or(0.0)));
                ui.label(api::kb(r[2].as_f64().unwrap_or(0.0)));
                ui.end_row();
            }
        });
    }
}

fn human_size(b: f64) -> String {
    if b >= 1e9 {
        format!("{:.1} ГБ", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} МБ", b / 1e6)
    } else {
        format!("{:.0} КБ", b / 1e3)
    }
}

fn fmt_num(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(ev) = self.rx.try_recv() {
            self.handle(ctx, ev);
        }
        if let Some(t) = self.initial_send.take() {
            self.send(ctx, t);
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::N)) {
            self.new_chat();
        }
        if self.last_save.elapsed() > std::time::Duration::from_secs(2) {
            self.save_chats();
        }
        // Щоб зміни потрапили на диск і без дій користувача.
        ctx.request_repaint_after(std::time::Duration::from_secs(3));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("top").show(ui, |ui| {
            ui.add_space(4.0);
            self.top_bar(ui);
            ui.add_space(4.0);
        });
        let screen_width = ui.available_width();
        if self.settings.show_chats && screen_width >= 600.0 {
            egui::Panel::left("chats").resizable(true).default_size(230.0).min_size(170.0).show(ui, |ui| {
                ui.add_space(6.0);
                self.chats_panel(ui);
            });
        }
        if self.settings.show_side && screen_width >= 850.0 {
            egui::Panel::right("side").resizable(true).default_size(300.0).min_size(220.0).show(ui, |ui| {
                ui.add_space(6.0);
                self.side_panel(ui);
            });
        }
        egui::Panel::bottom("input").show(ui, |ui| {
            ui.add_space(6.0);
            self.input_bar(ui);
            ui.add_space(6.0);
        });
        egui::Panel::top("chat-head").show(ui, |ui| {
            ui.add_space(4.0);
            self.chat_header(ui);
            ui.add_space(4.0);
        });
        egui::CentralPanel::default().show(ui, |ui| self.chat_log(ui));
        if let Some(id) = self.deleting.clone() {
            self.delete_dialog(&ctx, &id);
        }
        if self.show_settings {
            self.settings_window(&ctx);
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, SETTINGS_KEY, &self.settings);
        self.save_chats();
    }

    fn auto_save_interval(&self) -> std::time::Duration {
        std::time::Duration::from_secs(10)
    }
}

#[derive(Default)]
struct Cli {
    server: Option<String>,
    user: Option<String>,
    send: Option<String>,
}

fn parse_cli() -> Cli {
    let mut cli = Cli { server: std::env::var("KERNO_SERVER").ok(), ..Default::default() };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--server" | "-s" => cli.server = it.next(),
            "--user" | "-u" => cli.user = it.next(),
            "--send" => cli.send = it.next(),
            "-h" | "--help" => {
                println!(
                    "kerno-gui — десктоп-чат для сервера Kerno\n\n  --server URL   адреса сервера (або змінна KERNO_SERVER), напр. http://127.0.0.1:8080\n  --user ID      користувач\n  --send TEXT    надіслати повідомлення одразу після запуску\n\nАдресу також можна змінити в «⚙ Налаштування»; вона зберігається між запусками."
                );
                std::process::exit(0);
            }
            other => eprintln!("невідомий аргумент: {other}"),
        }
    }
    cli
}

fn main() -> eframe::Result {
    let cli = parse_cli();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title("Kerno — чат").with_inner_size([1100.0, 720.0]).with_min_inner_size([640.0, 420.0]),
        ..Default::default()
    };
    eframe::run_native("kerno-gui", options, Box::new(move |cc| Ok(Box::new(App::new(cc, cli)))))
}

#[cfg(test)]
mod tests {
    #[test]
    fn long_messages_and_code_do_not_expand_bubble() {
        let ctx = egui::Context::default();
        for width in [280.0, 600.0, 1000.0] {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 800.0))),
                ..Default::default()
            };
            let mut bubble_width = 0.0;
            let mut output = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let response = egui::Frame::new().show(ui, |ui| {
                        bubble(ui, egui::Color32::GRAY, width * 0.75, |ui| {
                            rich_text(ui, &format!("{}\n\n```bash\n{}\n```", "long-command".repeat(200), "arg".repeat(800)), 0);
                        });
                    });
                    bubble_width = response.response.rect.width();
                });
            });
            output.textures_delta.clear();
            assert!(bubble_width <= width * 0.75 + 1.0, "width {width}: bubble {bubble_width}");
        }
    }

    use super::*;

    #[test]
    fn code_blocks() {
        let p = split_code("Ось:\n```rust\nfn main() {}\n```\nГотово");
        assert_eq!(p.len(), 3);
        assert!(!p[0].0 && p[0].2 == "Ось:\n");
        assert_eq!((p[1].0, p[1].1.as_str(), p[1].2.as_str()), (true, "rust", "fn main() {}"));
        assert_eq!(p[2].2, "\nГотово");
        // Незакритий блок теж код.
        let p = split_code("```\nx = 1");
        assert_eq!(p.last().map(|x| (x.0, x.2.as_str())), Some((true, "x = 1")));
        assert_eq!(split_code("без коду").len(), 1);
    }

    #[test]
    fn titles() {
        assert_eq!(title_from("Привіт\nдругий рядок"), "Привіт");
        assert!(title_from(&"а".repeat(60)).ends_with('…'));
        assert_eq!(title_from("  "), "Новий чат");
    }
}
