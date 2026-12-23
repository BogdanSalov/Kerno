//! Kerno GUI — десктоп-чат для сервера Kerno без браузера (egui/eframe).
//!
//!   cargo run --release -p kerno-gui
//!   cargo run --release -p kerno-gui -- --server http://192.168.1.10:8080
//!
//! Адреса сервера й користувач задаються в «Налаштуваннях» і зберігаються між запусками.
//! Чати (ліворуч) теж зберігаються: у кожного своя історія, режим агента й workspace для коду,
//! а довготривала пам'ять, задачі й LoRA-адаптери спільні для всіх чатів користувача.

mod api;
mod files;
mod highlight;
#[cfg(test)]
mod test_http;
mod text;
mod theme;
mod view;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use api::{Client, Event, Feedback, Route};
use eframe::egui;
use egui::{Key, Modifiers};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const SETTINGS_KEY: &str = "kerno-gui-settings";
const TITLE: &str = "Kerno — чат";

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    server: String,
    /// Адреса з `--server` і та, на яку її замінено після реєстрації: ярлик із кодом не має
    /// реєструвати пристрій під час кожного запуску.
    signed: Option<(String, String)>,
    user: String,
    timeout_secs: u64,
    dark: bool,
    /// Масштаб інтерфейсу (1.0 — звичайний).
    zoom: f32,
    show_chats: bool,
    /// Права панель. На вузькому вікні обидві панелі відкриваються поверх чату.
    side_open: bool,
    side_tab: SideTab,
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
enum SideTab {
    Tasks,
    Files,
    Memory,
    Model,
}

impl Default for Settings {
    fn default() -> Self {
        Self { server: "http://127.0.0.1:8080".into(), signed: None, user: "default".into(), timeout_secs: 300, dark: true, zoom: 1.0, show_chats: true, side_open: false, side_tab: SideTab::Tasks }
    }
}

/// Повідомлення користувача: текст і фото, про які він питає (їхні імена на сервері).
#[derive(Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
#[serde(from = "SavedAsk")]
struct Ask {
    text: String,
    photos: Vec<String>,
}

/// У чатах, збережених до появи фото, замість повідомлення лежить самий текст.
#[derive(Deserialize)]
#[serde(untagged)]
enum SavedAsk {
    Text(String),
    Full { text: String, photos: Vec<String> },
}

impl From<SavedAsk> for Ask {
    fn from(saved: SavedAsk) -> Self {
        match saved {
            SavedAsk::Text(text) => text.into(),
            SavedAsk::Full { text, photos } => Ask { text, photos },
        }
    }
}

impl From<String> for Ask {
    fn from(text: String) -> Self {
        Ask { text, photos: Vec::new() }
    }
}

impl Ask {
    /// Як повідомлення показано в чаті.
    fn shown(&self) -> String {
        self.photos.iter().map(|name| format!("📷 {name}\n")).chain([self.text.clone()]).collect()
    }
}

#[derive(Serialize, Deserialize)]
enum Msg {
    User(Ask),
    Sys(String),
    Bot(Box<Bot>),
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Bot {
    text: String,
    pending: bool,
    #[serde(skip)]
    live_status: String,
    /// Швидкість генерації: під час роботи поточна, після неї — підсумок відповіді.
    #[serde(skip_serializing_if = "String::is_empty")]
    speed: String,
    error: bool,
    turn_id: Option<String>,
    diag: Vec<String>,
    /// Попередження сервера: відповідь обірвано або запит не вмістився в контекст.
    warnings: Vec<String>,
    notes: Vec<String>,
    rating: i8,
    #[serde(skip)]
    details: bool,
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
    /// Ключ запиту, доки він виконується: за ним програма знайде його після перезапуску.
    request_id: Option<String>,
    /// Це звичайна відповідь чату, а не робота агента.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    plain: bool,
    /// Завдання зупинилося, але його можна продовжити (run_id).
    resume: Option<String>,
    /// Правки, які можна скасувати: run_id і змінені файли.
    #[serde(skip_serializing_if = "Option::is_none")]
    undo: Option<(String, Vec<String>)>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    undone: bool,
    /// План великого завдання: пункт і чи його виконано.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    plan: Vec<(String, bool)>,
    #[serde(skip)]
    stopping: bool,
    /// Коли почалася поточна робота (секунди Unix); None — нічого не виконується.
    started: Option<u64>,
    /// Скільки секунд уже пішло на відповідь, разом із продовженнями.
    took: u64,
    /// Прапорець, після якого програма не чекає звичайної відповіді. Агент після «Стоп» ще надсилає підсумок.
    #[serde(skip)]
    cancel: Option<Arc<AtomicBool>>,
    /// Повідомлення, які замінює цей запит, доки сервер не підтвердив, що забув їх.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    replaces: Vec<String>,
}

impl Bot {
    fn running(&self) -> bool {
        self.pending || self.confirm_busy
    }

    fn elapsed(&self) -> u64 {
        self.took + self.started.map_or(0, |at| now().saturating_sub(at))
    }

    fn finish(&mut self) {
        self.took = self.elapsed();
        self.started = None;
        self.pending = false;
        self.confirm_busy = false;
        self.request_id = None;
        self.cancel = None;
    }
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
    /// Проєкт для агента: назва або, для тек поза workspace_root, шлях на сервері. Порожньо — без проєкту.
    workspace: String,
    #[serde(default)]
    max_ctx: Option<usize>,
    pinned: bool,
    /// Є відповідь, яку ще не відкривали.
    unread: bool,
    /// Коли в чат писали востаннє (секунди Unix).
    updated: u64,
    /// Повідомлення, що чекають, доки завершиться поточна відповідь.
    queue: Vec<Ask>,
    /// Чернетка в полі вводу.
    input: String,
    /// Фото, додані до наступного повідомлення.
    photos: Vec<String>,
    /// Повідомлення, яке зараз виправляють у полі вводу.
    #[serde(skip)]
    editing: Option<Editing>,
    #[serde(skip)]
    busy: bool,
    /// Результат перевірки workspace сервером: Ok(шлях) або Err(помилка).
    #[serde(skip)]
    ws_status: Option<Result<String, String>>,
}

impl Default for Chat {
    fn default() -> Self {
        Self {
            id: new_chat_id(),
            title: "Новий чат".into(),
            titled: false,
            log: Vec::new(),
            workspace: String::new(),
            max_ctx: None,
            pinned: false,
            unread: false,
            updated: 0,
            queue: Vec::new(),
            input: String::new(),
            photos: Vec::new(),
            editing: None,
            busy: false,
            ws_status: None,
        }
    }
}

struct Editing {
    idx: usize,
    /// Що було в полі вводу до цього.
    draft: String,
    /// Фото, додані до чернетки.
    photos: Vec<String>,
}

#[derive(Clone)]
struct Project {
    name: String,
    workspace: String,
    /// Завантажено з GitHub, тож можна оновити.
    github: bool,
}

/// Незавершене введення в меню проєктів.
#[derive(Default)]
struct ProjectMenu {
    name: String,
    path: String,
    error: Option<String>,
    creating: bool,
}

/// Назва проєкту з його `workspace`: остання частина шляху.
fn project_name(workspace: &str) -> &str {
    let trimmed = workspace.trim_end_matches(['/', '\\']);
    trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed)
}

/// Стан чату для списку.
#[derive(PartialEq, Clone, Copy)]
enum ChatState {
    Idle,
    Working,
    NeedsYou,
    Unread,
}

impl Chat {
    fn state(&self) -> ChatState {
        if self.busy {
            ChatState::Working
        } else if matches!(self.log.last(), Some(Msg::Bot(b)) if b.confirm.is_some()) {
            ChatState::NeedsYou
        } else if self.unread {
            ChatState::Unread
        } else {
            ChatState::Idle
        }
    }

    fn is_empty(&self) -> bool {
        self.log.iter().all(|m| matches!(m, Msg::Sys(_)))
    }

    /// Час останнього повідомлення. Для старих чатів — час створення, записаний в id.
    fn touched(&self) -> u64 {
        if self.updated > 0 {
            return self.updated;
        }
        self.id.strip_prefix('c').and_then(|hex| u64::from_str_radix(hex, 16).ok()).unwrap_or(0) / 1000
    }

    /// Прибирає повідомлення від `idx` до кінця й повертає тексти, які має забути сервер, найдавніший першим.
    fn cut(&mut self, idx: usize) -> Vec<String> {
        let mut texts = Vec::new();
        for message in self.log.drain(idx..) {
            match message {
                Msg::User(ask) => texts.push(ask.text),
                Msg::Bot(b) => {
                    // Помилкового запиту в історії сервера немає, а попередню заміну він міг ще й не отримати.
                    let asked = texts.pop().filter(|_| !b.error);
                    texts.extend(b.replaces);
                    texts.extend(asked);
                }
                Msg::Sys(_) => {}
            }
        }
        texts
    }

    fn last_user_text(&self) -> Option<&str> {
        self.log.iter().rev().find_map(|m| if let Msg::User(ask) = m { Some(ask.text.as_str()) } else { None })
    }
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs()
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

/// Вікно поверх чату; одночасно відкрите лише одне.
enum Dialog {
    Settings,
    Rename { id: String, name: String },
    DeleteChat(String),
    ClearMemory,
    RemoveFile(String),
    Undo { idx: usize, run_id: String, files: Vec<String> },
}

/// Панель, що виїхала поверх чату на вузькому вікні.
#[derive(PartialEq, Clone, Copy)]
enum Drawer {
    Chats,
    Side,
}

/// Коротке сповіщення внизу вікна. Помилка лишається, доки її не закриють.
struct Toast {
    text: String,
    error: bool,
    until: Option<Instant>,
}

struct App {
    settings: Settings,
    /// Чернетка налаштувань у вікні (застосовується кнопкою «Зберегти»).
    draft: Settings,
    dialog: Option<Dialog>,
    drawer: Option<Drawer>,
    toasts: Vec<Toast>,
    /// Ширина вікна в попередньому кадрі: від неї залежить, де відкривати панелі.
    width: f32,
    client: Client,
    tx: Sender<Event>,
    rx: Receiver<Event>,
    chats: Vec<Chat>,
    /// Індекс відкритого чату.
    current: usize,
    chat_filter: String,
    focus_filter: bool,
    focus_input: bool,
    /// Що востаннє записано у chats.json (щоб не писати однакове).
    saved_chats: String,
    last_save: Instant,
    conn: Conn,
    /// Коли востаннє перевіряли з'єднання.
    last_check: Instant,
    checking: bool,
    test_result: Option<Result<String, String>>,
    /// Вікно просить уваги: відповідь прийшла, поки воно було не у фокусі.
    attention: bool,
    facts: Option<Value>,
    adapters: Option<Value>,
    info: Option<Value>,
    /// Відповідь /api/models (None — сервер старий або недоступний).
    models: Option<Value>,
    /// Проєкти з /api/projects.
    projects: Vec<Project>,
    /// Проєкт саме оновлюється з GitHub.
    updating: bool,
    /// Поля й помилка меню проєктів, доки воно відкрите.
    project_menu: Option<ProjectMenu>,
    /// Модель, яка зараз завантажується.
    model_loading: Option<String>,
    tasks: Option<Value>,
    files: files::Files,
    task_title: String,
    task_due: String,
    reminded: bool,
    initial_send: Option<String>,
    /// Модель для наступних повідомлень: "auto", "chat", "code" або ім'я моделі.
    msg_model: String,
    search_web: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, cli: Cli) -> Self {
        let mut settings: Settings = cc.storage.and_then(|s| eframe::get_value(s, SETTINGS_KEY)).unwrap_or_default();
        if let Some(s) = cli.server {
            let s = api::normalize_base(&s);
            settings.server = match &settings.signed {
                Some((from, to)) if *from == s => to.clone(),
                _ => s,
            };
        }
        if let Some(u) = cli.user {
            settings.user = u;
        }
        settings.server = api::normalize_base(&settings.server);
        theme::setup(&cc.egui_ctx);
        theme::apply(&cc.egui_ctx, settings.dark);
        let mut chats: Vec<Chat> = chats_path()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        for c in &mut chats {
            // Те, що має ключ, сервер робив і без програми: приєднаємося нижче.
            // Без ключа запит ще не дійшов до моделі.
            for m in &mut c.log {
                if let Msg::Bot(b) = m {
                    if b.request_id.is_some() {
                        if b.plain {
                            b.cancel = Some(Arc::default());
                        } else {
                            b.confirm_busy = true;
                        }
                        b.started.get_or_insert_with(now);
                        c.busy = true;
                    } else if b.pending {
                        b.finish();
                        b.error = true;
                        b.text = "Відповідь не отримано: програму закрили раніше.".into();
                    }
                }
            }
        }
        if chats.is_empty() {
            chats.push(Chat::default());
        }
        cc.egui_ctx.set_zoom_factor(settings.zoom.clamp(0.6, 2.0));
        let (tx, rx) = channel();
        let mut app = Self {
            client: Client::new(&settings.server, settings.timeout_secs),
            draft: settings.clone(),
            settings,
            dialog: None,
            drawer: None,
            toasts: Vec::new(),
            width: 1100.0,
            tx,
            rx,
            chats,
            current: 0,
            chat_filter: String::new(),
            focus_filter: false,
            focus_input: true,
            saved_chats: String::new(),
            last_save: Instant::now(),
            conn: Conn::Unknown,
            last_check: Instant::now(),
            checking: false,
            test_result: None,
            attention: false,
            facts: None,
            adapters: None,
            info: None,
            models: None,
            projects: Vec::new(),
            updating: false,
            project_menu: None,
            model_loading: None,
            tasks: None,
            files: Default::default(),
            task_title: String::new(),
            task_due: String::new(),
            reminded: false,
            initial_send: cli.send,
            msg_model: "auto".into(),
            search_web: false,
        };
        app.rejoin_jobs(&cc.egui_ctx);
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

    fn notify(&mut self, text: impl Into<String>) {
        self.toasts.push(Toast { text: text.into(), error: false, until: Some(Instant::now() + Duration::from_secs(7)) });
    }

    /// Сповіщення, яке не зникне само.
    fn alert(&mut self, text: impl Into<String>) {
        self.toasts.push(Toast { text: text.into(), error: true, until: None });
    }

    fn new_chat(&mut self) {
        // Порожній відкритий чат не множимо.
        self.focus_input = true;
        self.drawer = None;
        if self.cur().is_empty() && !self.cur().titled {
            return;
        }
        let ws = self.cur().workspace.clone();
        self.chats.insert(0, Chat { workspace: ws, updated: now(), ..Default::default() });
        self.current = 0;
    }

    fn delete_chat(&mut self, ctx: &egui::Context, id: &str) {
        let Some(pos) = self.chats.iter().position(|c| c.id == id) else { return };
        // Перед видаленням — «сон» пам'яті для цього чату (факти лишаються спільними).
        let (c, key) = (self.client.clone(), self.chat_key(id));
        api::spawn(&self.tx, ctx, move || Event::SessionEnd { chat: String::new(), res: c.end_session(&key) });
        self.chats.remove(pos);
        if self.chats.is_empty() {
            self.chats.push(Chat::default());
        }
        if self.current > pos || self.current >= self.chats.len() {
            self.current = self.current.saturating_sub(1);
        }
    }

    fn refresh_all(&mut self, ctx: &egui::Context) {
        self.check_connection(ctx);
        self.refresh_data(ctx);
    }

    fn check_connection(&mut self, ctx: &egui::Context) {
        self.last_check = Instant::now();
        self.checking = true;
        let (server, timeout) = (self.settings.server.clone(), self.settings.timeout_secs.min(10));
        api::spawn(&self.tx, ctx, move || {
            let (signed, res) = Client::sign_in_and_check(&server, timeout);
            Event::Health { server, signed, res }
        });
    }

    fn refresh_data(&mut self, ctx: &egui::Context) {
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || Event::Info(c.info()));
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || Event::Models(c.models()));
        self.refresh_projects(ctx);
        self.refresh_user(ctx);
    }

    fn refresh_projects(&self, ctx: &egui::Context) {
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || Event::Projects(c.projects()));
    }

    fn create_project(&mut self, ctx: &egui::Context, name: String) {
        let (c, chat) = (self.client.clone(), self.cur().id.clone());
        api::spawn(&self.tx, ctx, move || Event::ProjectCreated { chat, res: c.create_project(&name, None, |_| {}) });
    }

    fn update_project(&mut self, ctx: &egui::Context, workspace: String) {
        self.updating = true;
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || Event::ProjectUpdated(c.update_project(&workspace)));
    }

    fn refresh_user(&mut self, ctx: &egui::Context) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::Facts(c.facts(&u)));
        self.refresh_adapters(ctx);
        self.refresh_tasks(ctx);
        self.refresh_files(ctx);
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

    fn web_available(&self) -> bool {
        self.info.as_ref().is_some_and(|info| info["web_available"].as_bool() == Some(true))
    }

    /// Надсилає повідомлення у відкритий чат. Якщо він ще відповідає, ставить у чергу.
    fn send(&mut self, ctx: &egui::Context, text: String) {
        let chat = self.cur();
        let mut text = text.trim().to_string();
        if text.is_empty() && !chat.photos.is_empty() {
            text = "Що на фото?".into();
        }
        if text.is_empty() {
            return;
        }
        let ask = Ask { text, photos: std::mem::take(&mut chat.photos) };
        if chat.busy {
            chat.queue.push(ask);
            return;
        }
        self.ask(ctx, ask);
    }

    fn ask(&mut self, ctx: &egui::Context, ask: Ask) {
        let chat = self.cur();
        let id = chat.id.clone();
        let replaces = match chat.editing.take() {
            Some(editing) => {
                chat.input = editing.draft;
                chat.photos = editing.photos;
                chat.cut(editing.idx)
            }
            None => Vec::new(),
        };
        self.dispatch(ctx, &id, ask, replaces);
    }

    /// Просить іншу відповідь на останнє запитання.
    fn answer_again(&mut self, ctx: &egui::Context, idx: usize) {
        let chat = self.cur();
        let Some(Msg::User(ask)) = idx.checked_sub(1).and_then(|i| chat.log.get(i)) else { return };
        if chat.busy {
            return;
        }
        let (id, ask) = (chat.id.clone(), ask.clone());
        chat.editing = None;
        let replaces = chat.cut(idx - 1);
        let Some((idx, body)) = self.push(&id, ask, replaces) else { return };
        self.routed(ctx, id, idx, body, Ok(Route::Chat));
    }

    /// Показує повідомлення й питає сервер, чи вистачить звичайної відповіді, чи потрібен агент.
    fn dispatch(&mut self, ctx: &egui::Context, chat_id: &str, ask: Ask, replaces: Vec<String>) {
        let Some((idx, body)) = self.push(chat_id, ask, replaces) else { return };
        let (c, id) = (self.client.clone(), chat_id.to_owned());
        api::spawn(&self.tx, ctx, move || {
            let res = c.route(&body);
            Event::Routed { chat: id, idx, body, res }
        });
    }

    /// Додає в чат повідомлення й місце для відповіді; повертає індекс відповіді та тіло запиту.
    fn push(&mut self, chat_id: &str, ask: Ask, mut replaces: Vec<String>) -> Option<(usize, Value)> {
        let web_search = self.search_web && self.web_available();
        let chat = self.chat_by_id(chat_id)?;
        if !chat.titled && chat.is_empty() {
            chat.title = title_from(&ask.text);
        }
        // Попередня заміна могла не дійти до сервера.
        if let Some(Msg::Bot(b)) = chat.log.last_mut() {
            replaces.splice(0..0, std::mem::take(&mut b.replaces));
        }
        chat.log.push(Msg::User(ask.clone()));
        chat.log.push(Msg::Bot(Box::new(Bot { pending: true, started: Some(now()), cancel: Some(Arc::default()), replaces: replaces.clone(), ..Default::default() })));
        let idx = chat.log.len() - 1;
        chat.busy = true;
        chat.updated = now();
        let (id, ws, max_ctx) = (chat.id.clone(), chat.workspace.clone(), chat.max_ctx);
        self.move_to_top(chat_id);
        let body = serde_json::json!({
            "user_id":self.chat_key(&id), "message":ask.text, "photos":ask.photos, "workspace":ws, "model":self.msg_model, "max_ctx":max_ctx, "web_search":web_search, "replaces":replaces
        });
        Some((idx, body))
    }

    fn routed(&mut self, ctx: &egui::Context, chat: String, idx: usize, mut body: Value, res: Result<Route, String>) {
        let Some(Msg::Bot(b)) = self.chat_by_id(&chat).and_then(|c| c.log.get_mut(idx)) else { return };
        let res = if b.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) { Err("Зупинено".into()) } else { res };
        match res {
            Ok(Route::Agent(helper)) => {
                // Завдання агента зупиняє сервер, а не обрив з'єднання.
                b.cancel = None;
                body["helper"] = helper;
                self.run_job(ctx, chat, idx, "/api/agent", body);
            }
            Ok(Route::Repo { url, task }) => {
                let cancel = b.cancel.clone();
                let (c, tx, repaint) = (self.client.clone(), self.tx.clone(), ctx.clone());
                api::spawn(&self.tx, ctx, move || {
                    let res = c.create_project(&url, cancel.as_deref(), |text| {
                        let event = serde_json::json!({ "kind": "stage", "text": text });
                        let _ = tx.send(Event::Progress { chat: chat.clone(), idx, event });
                        repaint.request_repaint();
                    });
                    Event::RepoOpened { chat, idx, task, res }
                });
            }
            Ok(Route::Chat) => {
                b.plain = true;
                self.run_job(ctx, chat, idx, "/api/chat", body);
            }
            Err(error) => self.handle(ctx, Event::Chat { chat, idx, res: Err(error) }),
        }
    }

    /// Свіжий чат — угору списку; відкритий чат лишається відкритим.
    fn move_to_top(&mut self, chat_id: &str) {
        let open = self.cur().id.clone();
        if let Some(pos) = self.chats.iter().position(|c| c.id == chat_id) {
            let chat = self.chats.remove(pos);
            self.chats.insert(0, chat);
        }
        self.current = self.chats.iter().position(|c| c.id == open).unwrap_or(0);
    }

    /// Після відповіді: позначки «нове», привернення уваги й наступне повідомлення з черги.
    fn finished(&mut self, ctx: &egui::Context, chat_id: &str, success: bool) {
        let open = self.cur().id == chat_id;
        let focused = ctx.input(|i| i.focused);
        let Some(chat) = self.chat_by_id(chat_id) else { return };
        chat.busy = false;
        chat.unread = !open || !focused;
        // Після помилки або запиту дозволу черга чекає на користувача.
        let next = (success && !chat.queue.is_empty()).then(|| chat.queue.remove(0));
        match next {
            Some(ask) => self.dispatch(ctx, chat_id, ask, Vec::new()),
            None if !focused => {
                self.attention = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Title("● Kerno — є відповідь".into()));
                ctx.send_viewport_cmd(egui::ViewportCommand::RequestUserAttention(egui::UserAttentionType::Informational));
            }
            None => {}
        }
        self.refresh_user(ctx);
    }

    /// Зупиняє те, що виконується у відкритому чаті.
    fn stop(&mut self, ctx: &egui::Context) {
        let chat = self.cur();
        let id = chat.id.clone();
        let Some((idx, b)) = chat.log.iter_mut().enumerate().rev().find_map(|(idx, m)| match m {
            Msg::Bot(b) if b.running() => Some((idx, b)),
            _ => None,
        }) else { return };
        b.stopping = true;
        if let Some(cancel) = &b.cancel {
            cancel.store(true, Ordering::Relaxed);
            // Без ключа сервер ще не почав: досить не надсилати запит.
            if b.request_id.is_none() {
                return;
            }
        }
        let (c, key) = (self.client.clone(), self.chat_key(&id));
        api::spawn(&self.tx, ctx, move || Event::AgentStop { chat: id, idx, res: c.stop_agent(&key) });
    }

    /// Надсилає ще раз запит, на який прийшла помилка.
    fn retry(&mut self, ctx: &egui::Context, idx: usize) {
        let chat = self.cur();
        if chat.busy {
            return;
        }
        let Some(Msg::User(ask)) = idx.checked_sub(1).and_then(|i| chat.log.get(i)) else { return };
        let (id, ask) = (chat.id.clone(), ask.clone());
        let replaces = if idx + 1 == chat.log.len() { chat.cut(idx - 1) } else { Vec::new() };
        self.dispatch(ctx, &id, ask, replaces);
    }

    fn confirm_action(&mut self, ctx: &egui::Context, idx: usize, run_id: String, approve: bool) {
        self.continue_agent(ctx, idx, "/api/agent/confirm", serde_json::json!({ "run_id": run_id, "approve": approve }));
    }

    fn resume_agent(&mut self, ctx: &egui::Context, idx: usize, run_id: String) {
        if let Some(Msg::Bot(b)) = self.cur().log.get_mut(idx) {
            b.text.clear();
        }
        self.continue_agent(ctx, idx, "/api/agent/resume", serde_json::json!({ "run_id": run_id }));
    }

    fn undo_agent(&mut self, ctx: &egui::Context, idx: usize, run_id: String) {
        let chat = self.cur().id.clone();
        let (c, key) = (self.client.clone(), self.chat_key(&chat));
        api::spawn(&self.tx, ctx, move || Event::Undone { chat, idx, res: c.undo(&key, &run_id) });
    }

    fn continue_agent(&mut self, ctx: &egui::Context, idx: usize, path: &'static str, mut body: Value) {
        let chat = self.cur();
        if let Some(Msg::Bot(b)) = chat.log.get_mut(idx) {
            b.confirm_busy = true;
            b.started = Some(now());
        }
        let id = chat.id.clone();
        body["user_id"] = self.chat_key(&id).into();
        self.run_job(ctx, id, idx, path, body);
    }

    /// Запускає завдання агента чи відповідь і запам'ятовує ключ, щоб не загубити їх після закриття програми.
    fn run_job(&mut self, ctx: &egui::Context, chat_id: String, idx: usize, path: &'static str, body: Value) {
        let request_id = format!("{}-{idx}", new_chat_id());
        let key = self.chat_key(&chat_id);
        let Some(chat) = self.chat_by_id(&chat_id) else { return };
        chat.busy = true;
        let mut cancel = None;
        if let Some(Msg::Bot(b)) = chat.log.get_mut(idx) {
            cancel = b.cancel.clone();
            b.request_id = Some(request_id.clone());
            b.live_status.clear();
            b.speed.clear();
            b.stopping = false;
        }
        api::spawn_job(&self.tx, ctx, self.client.clone(), key, chat_id, idx, request_id, cancel, Some((path, body)));
    }

    /// Після запуску програми повертається до завдань, які сервер виконував без неї.
    fn rejoin_jobs(&self, ctx: &egui::Context) {
        for chat in &self.chats {
            for (idx, message) in chat.log.iter().enumerate() {
                let Msg::Bot(bot) = message else { continue };
                let Bot { request_id: Some(request_id), cancel, .. } = &**bot else { continue };
                api::spawn_job(&self.tx, ctx, self.client.clone(), self.chat_key(&chat.id), chat.id.clone(), idx, request_id.clone(), cancel.clone(), None);
            }
        }
    }

    fn choose_project(&mut self, ctx: &egui::Context, chat_id: &str, workspace: String) {
        let Some(chat) = self.chat_by_id(chat_id) else { return };
        chat.workspace = workspace;
        chat.ws_status = None;
        let (id, ws) = (chat.id.clone(), chat.workspace.clone());
        let (c, key) = (self.client.clone(), self.chat_key(&id));
        api::spawn(&self.tx, ctx, move || Event::Workspace { chat: id, res: c.set_workspace(&key, &ws) });
    }

    fn handle(&mut self, ctx: &egui::Context, ev: Event) {
        match ev {
            Event::Routed { chat, idx, body, res } => self.routed(ctx, chat, idx, body, res),
            Event::Progress { chat, idx, event } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                let Some(Msg::Bot(b)) = ch.log.get_mut(idx) else { return };
                let text = event["text"].as_str().unwrap_or_default();
                if matches!(event["kind"].as_str(), Some("text" | "thought" | "stage")) {
                    b.speed = api::speed_line(&event);
                }
                if matches!(event["kind"].as_str(), Some("text" | "step")) {
                    // Модель уже відповідає, отже, сервер забув замінене.
                    b.replaces.clear();
                }
                match event["kind"].as_str() {
                    Some("text") => {
                        b.text = text.to_string();
                        b.live_status.clear();
                    }
                    Some("thought" | "stage") => b.live_status = text.to_string(),
                    Some("step") => {
                        let step = &event["step"];
                        let n = step["n"].as_u64().unwrap_or(0) as usize;
                        if step["tool"] == "plan" {
                            b.plan = api::agent_plan(&serde_json::json!({"steps":[step]}));
                        } else if let (Some(done), true) = (step["args"]["done"].as_u64(), step["tool"] == "plan_step") {
                            b.plan.iter_mut().take(done as usize).for_each(|item| item.1 = true);
                        }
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
                let mut success = false;
                if let Some(Msg::Bot(b)) = ch.log.get_mut(idx) {
                    b.finish();
                    match res {
                        Ok(r) => {
                            let t = r["reply"].as_str().unwrap_or("");
                            b.text = if t.is_empty() { "(порожня відповідь)".into() } else { t.to_string() };
                            b.turn_id = r["turn_id"].as_str().map(str::to_string);
                            b.speed = api::speed_line(&r["stats"]);
                            // Без turn_id відповіла сама програма, тож про роботу моделі розповідати нічого.
                            b.diag = if b.turn_id.is_some() { api::diagnostics(&r) } else { Vec::new() };
                            b.warnings = api::warnings(&r);
                            b.notes = api::notes(&r);
                            b.replaces.clear();
                            success = true;
                        }
                        // Написане до «Стоп» лишається.
                        Err(_) if b.stopping => b.text = format!("{} [зупинено]", b.text).trim_start().to_string(),
                        Err(e) => {
                            b.text = format!("Помилка: {e}");
                            b.speed.clear();
                            b.error = true;
                        }
                    }
                    b.stopping = false;
                }
                self.finished(ctx, &chat, success);
            }
            Event::Agent { chat, idx, res } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                let mut success = false;
                if let Some(Msg::Bot(b)) = ch.log.get_mut(idx) {
                    b.finish();
                    b.stopping = false;
                    match res {
                        Ok(r) => {
                            b.text = api::agent_answer(&r);
                            b.speed = api::speed_line(&r);
                            b.error = false;
                            b.replaces.clear();
                            b.diag = api::model_line(&r).into_iter().collect();
                            b.diag.extend(api::web_diagnostics(&r["web"]));
                            b.steps = api::agent_steps(&r);
                            b.plan = api::agent_plan(&r);
                            b.undone = r["undone"] == true;
                            let files: Vec<String> = r["changed_files"].as_array().into_iter().flatten()
                                .filter_map(|f| f.as_str().map(str::to_string)).collect();
                            b.undo = (!files.is_empty()).then(|| (r["run_id"].as_str().unwrap_or_default().to_string(), files));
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
                            success = r["status"] == "Answered";
                        }
                        Err(e) => {
                            b.text = format!("Помилка: {e}");
                            b.speed.clear();
                            b.error = true;
                            b.confirm = None;
                            b.resume = None;
                        }
                    }
                }
                self.finished(ctx, &chat, success);
            }
            Event::Undone { chat, idx, res } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                match res {
                    Ok(_) => {
                        if let Some(Msg::Bot(b)) = ch.log.get_mut(idx) {
                            b.undone = true;
                            b.undo = None;
                            b.confirm = None;
                            b.resume = None;
                        }
                        self.notify("Зміни скасовано: файли такі, як були до завдання.");
                    }
                    Err(e) => self.alert(format!("Зміни не скасовано. {e}")),
                }
            }
            Event::AgentStop { chat, idx, res } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                // Звичайної відповіді після «Стоп» програма вже не чекає.
                if let (Some(Msg::Bot(b)), Err(e)) = (ch.log.get_mut(idx).filter(|m| matches!(m, Msg::Bot(b) if !b.plain)), res) {
                    b.stopping = false;
                    b.live_status = format!("Не вдалося зупинити: {e}");
                }
            }
            event @ (Event::Files(_) | Event::FilesChosen(_) | Event::FileSent { .. } | Event::FileRemoved(_)) => self.files_event(ctx, event),
            Event::Tasks(r) => {
                if let (Ok(t), false) = (&r, self.reminded) {
                    self.reminded = true;
                    let items: Vec<String> = t["reminders"]
                        .as_array()
                        .map(|a| a.iter().map(|k| format!("{} (до {})", k["title"].as_str().unwrap_or(""), k["due"].as_str().unwrap_or(""))).collect())
                        .unwrap_or_default();
                    if !items.is_empty() {
                        self.alert(format!("Нагадування: {}", items.join("; ")));
                    }
                }
                self.tasks = r.ok();
            }
            Event::TaskAction(r) => {
                if let Err(e) = r {
                    self.alert(format!("Задачі: {e}"));
                }
                self.refresh_tasks(ctx);
            }
            Event::SessionEnd { chat, res } => {
                // Для видаленого чату підсумок нікому показувати.
                if let Some(ch) = self.chat_by_id(&chat) {
                    match res {
                        Ok(j) => {
                            ch.log.push(Msg::Sys("Сесію завершено, діалог починається з нуля".into()));
                            self.notify(api::session_end_text(&j));
                        }
                        Err(e) => self.alert(format!("Не вдалося завершити сесію: {e}")),
                    }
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
            Event::Projects(res) => match res {
                Ok(v) => {
                    let text = |p: &Value, key: &str| p[key].as_str().unwrap_or_default().to_owned();
                    self.projects = v["projects"].as_array().into_iter().flatten()
                        .map(|p| Project { name: text(p, "name"), workspace: text(p, "workspace"), github: p["repo"].is_string() }).collect();
                }
                Err(e) => {
                    self.projects.clear();
                    if let Some(menu) = &mut self.project_menu {
                        menu.error = Some(format!("Не вдалося отримати список проєктів: {e}"));
                    }
                }
            },
            Event::RepoOpened { chat, idx, task, res } => {
                let res = res.map(|v| {
                    self.choose_project(ctx, &chat, v["workspace"].as_str().unwrap_or_default().into());
                    self.refresh_projects(ctx);
                    // Те, що просили зробити з репозиторієм, виконується вже в новому проєкті.
                    if let (Some(task), Some(chat)) = (task, self.chat_by_id(&chat)) {
                        chat.queue.insert(0, task.into());
                    }
                    serde_json::json!({ "reply": v["message"] })
                });
                self.handle(ctx, Event::Chat { chat, idx, res });
            }
            Event::ProjectUpdated(res) => {
                self.updating = false;
                match res {
                    Ok(v) => self.notify(v["message"].as_str().unwrap_or_default().to_owned()),
                    Err(e) => self.alert(format!("Не вдалося оновити проєкт: {e}")),
                }
            }
            Event::ProjectCreated { chat, res } => match res {
                Ok(v) => {
                    self.choose_project(ctx, &chat, v["workspace"].as_str().unwrap_or_default().into());
                    self.notify(v["message"].as_str().map_or_else(|| format!("Проєкт «{}» створено", v["name"].as_str().unwrap_or_default()), str::to_owned));
                    if self.project_menu.take().is_some() {
                        egui::Popup::close_all(ctx);
                    }
                    self.focus_input = true;
                    self.refresh_projects(ctx);
                }
                Err(e) => match &mut self.project_menu {
                    Some(menu) => (menu.creating, menu.error) = (false, Some(e)),
                    None => self.alert(format!("Проєкт не створено: {e}")),
                },
            },
            Event::MemoryCleared(res) => {
                match res {
                    Ok(_) => self.notify("Пам'ять стерто для всіх чатів."),
                    Err(e) => self.alert(format!("Не вдалося стерти пам'ять: {e}")),
                }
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
                        self.notify(format!("Модель «{name}» завантажено за {secs:.1} с. Стан діалогу почнеться з нуля."));
                        self.info = Some(r["info"].clone());
                    }
                    Err(e) => self.alert(format!("Не вдалося завантажити модель «{name}»: {e}. Працює попередня.")),
                }
                self.refresh_all(ctx);
            }
            Event::Info(r) => {
                if r.is_ok() {
                    self.conn = Conn::Ok;
                }
                self.info = r.ok();
            }
            Event::Health { server, signed, res } => {
                self.checking = false;
                if server != self.settings.server {
                    // Поки тривала перевірка, адресу змінили.
                    return;
                }
                let registered = signed.is_some();
                if let Some(to) = signed {
                    if self.draft.server == server {
                        self.draft.server = to.clone();
                    }
                    self.settings.signed = Some((server, to.clone()));
                    self.settings.server = to;
                    self.client = Client::new(&self.settings.server, self.settings.timeout_secs);
                }
                let before = std::mem::replace(&mut self.conn, match res {
                    Ok(_) => Conn::Ok,
                    Err(e) => Conn::Err(e),
                });
                // Сервер з'явився пізніше за вікно або перезапустився: дочитуємо все, що пропустили.
                let missed = before == Conn::Ok && self.info.is_none();
                if self.conn == Conn::Ok && (matches!(before, Conn::Err(_)) || missed || registered) {
                    self.refresh_data(ctx);
                }
            }
            Event::Feedback { chat, idx, what, res } => {
                let Some(ch) = self.chat_by_id(&chat) else { return };
                if let Err(e) = res {
                    self.alert(format!("Не вдалося зберегти оцінку: {e}"));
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
            Event::TestConn { server, signed, res } => {
                let addr = server.split('?').next().unwrap_or_default().trim_end_matches('/').to_string();
                if let Some(to) = signed.filter(|_| api::normalize_base(&self.draft.server) == server) {
                    self.draft.server = to;
                }
                self.test_result = Some(match res {
                    Ok(_) => Ok(format!("З'єднання з {addr} є.")),
                    Err(e) => Err(format!("{addr}: {e}")),
                });
            }
            Event::Rollback(res) => {
                match res {
                    Ok(r) => self.notify(format!(
                        "Адаптер відкочено. Активна: {}.",
                        r["active"].as_u64().map(|v| format!("v{v}")).unwrap_or_else(|| "базова модель".into())
                    )),
                    Err(e) => self.alert(format!("Не вдалося відкотити адаптер: {e}")),
                }
                self.refresh_user(ctx);
            }
        }
    }

    fn end_session(&mut self, ctx: &egui::Context, id: String) {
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
        theme::apply(ctx, self.settings.dark);
        ctx.set_zoom_factor(self.settings.zoom.clamp(0.6, 2.0));
        if server_changed {
            self.client = Client::new(&self.settings.server, self.settings.timeout_secs);
            self.conn = Conn::Unknown;
            self.info = None;
            self.facts = None;
            self.adapters = None;
            self.models = None;
            self.refresh_all(ctx);
        } else if user_changed {
            self.refresh_user(ctx);
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        let pressed = |key| ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, key));
        if pressed(Key::N) {
            self.new_chat();
        }
        if pressed(Key::B) {
            self.toggle(Drawer::Chats);
        }
        if pressed(Key::J) {
            self.toggle(Drawer::Side);
        }
        if pressed(Key::K) {
            self.focus_filter = true;
            if !self.settings.show_chats || !self.docks(Drawer::Chats) {
                self.settings.show_chats |= self.docks(Drawer::Chats);
                self.drawer = (!self.docks(Drawer::Chats)).then_some(Drawer::Chats);
            }
        }
        if pressed(Key::Comma) {
            self.open_settings();
        }
    }

    /// Чи вистачає ширини, щоб панель стояла поруч із чатом.
    fn docks(&self, panel: Drawer) -> bool {
        self.width >= match panel {
            Drawer::Chats => 720.0,
            Drawer::Side => 1020.0,
        }
    }

    fn toggle(&mut self, panel: Drawer) {
        if self.docks(panel) {
            match panel {
                Drawer::Chats => self.settings.show_chats = !self.settings.show_chats,
                Drawer::Side => self.settings.side_open = !self.settings.side_open,
            }
        } else {
            self.drawer = if self.drawer == Some(panel) { None } else { Some(panel) };
        }
    }

    fn open_settings(&mut self) {
        self.draft = self.settings.clone();
        self.test_result = None;
        self.drawer = None;
        self.dialog = Some(Dialog::Settings);
    }

    fn select_model(&mut self, ctx: &egui::Context, name: String) {
        if self.model_loading.is_some() {
            return;
        }
        self.model_loading = Some(name.clone());
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || {
            let res = c.select_model(&name);
            Event::ModelSelected { name, res }
        });
    }

    fn refresh_models(&self, ctx: &egui::Context) {
        let c = self.client.clone();
        api::spawn(&self.tx, ctx, move || Event::Models(c.models()));
    }

    /// Пише чати в chats.json, якщо вони змінилися.
    fn save_chats(&mut self) {
        self.last_save = Instant::now();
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
}

/// Файл з чатами: ~/.local/share/kerno-gui/chats.json (Linux).
fn chats_path() -> Option<std::path::PathBuf> {
    eframe::storage_dir("kerno-gui").map(|d| d.join("chats.json"))
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(ev) = self.rx.try_recv() {
            self.handle(ctx, ev);
        }
        if let Some(t) = self.initial_send.take() {
            self.send(ctx, t);
        }
        self.shortcuts(ctx);
        let period = if matches!(self.conn, Conn::Err(_)) { 5 } else { 30 };
        if !self.checking && self.last_check.elapsed() > Duration::from_secs(period) {
            self.check_connection(ctx);
        }
        if ctx.input(|i| i.focused) {
            self.cur().unread = false;
            if std::mem::take(&mut self.attention) {
                ctx.send_viewport_cmd(egui::ViewportCommand::Title(TITLE.into()));
            }
        }
        self.toasts.retain(|t| t.until.is_none_or(|at| at > Instant::now()));
        if self.last_save.elapsed() > Duration::from_secs(2) {
            self.save_chats();
        }
        // Щоб зміни потрапили на диск і без дій користувача.
        ctx.request_repaint_after(Duration::from_secs(3));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.show(ui);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, SETTINGS_KEY, &self.settings);
        self.save_chats();
    }

    fn auto_save_interval(&self) -> Duration {
        Duration::from_secs(10)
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

fn window_icon() -> egui::IconData {
    eframe::icon_data::from_png_bytes(include_bytes!("../../assets/icon/kerno-256.png")).expect("вбудована іконка — коректний PNG")
}

fn main() -> eframe::Result {
    let cli = parse_cli();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(TITLE)
            // На Wayland іконку вікна дає kerno-gui.desktop, який система знаходить за app_id.
            .with_app_id("kerno-gui")
            .with_icon(window_icon())
            .with_inner_size([1100.0, 720.0])
            .with_min_inner_size([360.0, 420.0]),
        ..Default::default()
    };
    eframe::run_native("kerno-gui", options, Box::new(move |cc| Ok(Box::new(App::new(cc, cli)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_icon_decodes() {
        let icon = window_icon();
        assert_eq!((icon.width, icon.height), (256, 256));
    }

    #[test]
    fn cut_lists_what_the_server_remembers() {
        let bot = |b: Bot| Msg::Bot(Box::new(b));
        let user = |t: &str| Msg::User(t.to_owned().into());
        let mut chat = Chat {
            log: vec![
                user("а"), bot(Bot::default()),
                user("б"), bot(Bot::default()),
                user("в"), bot(Bot { error: true, replaces: vec!["старе".into()], ..Default::default() }),
                Msg::Sys("межа".into()),
                user("г"), bot(Bot::default()),
            ],
            ..Default::default()
        };
        assert_eq!(chat.cut(2), ["б", "старе", "г"]);
        assert_eq!(chat.log.len(), 2);
    }

    #[test]
    fn chats_saved_before_photos_still_open() {
        let chat: Chat = serde_json::from_str(r#"{"id":"c1","log":[{"User":"привіт"}],"queue":["далі"]}"#).unwrap();
        assert!(matches!(&chat.log[0], Msg::User(ask) if *ask == "привіт".to_owned().into()));
        assert_eq!(chat.queue, ["далі".to_owned().into()]);
        let ask = Ask { text: "Хто це?".into(), photos: vec!["кіт.jpg".into()] };
        let saved = serde_json::to_string(&Msg::User(ask.clone())).unwrap();
        assert!(matches!(serde_json::from_str(&saved).unwrap(), Msg::User(back) if back == ask));
        assert_eq!(ask.shown(), "📷 кіт.jpg\nХто це?");
    }

    #[test]
    fn project_names() {
        assert_eq!(project_name("Мій сайт"), "Мій сайт");
        assert_eq!(project_name("/home/me/code/app/"), "app");
        assert_eq!(project_name(""), "");
    }

    #[test]
    fn titles() {
        assert_eq!(title_from("Привіт\nдругий рядок"), "Привіт");
        assert!(title_from(&"а".repeat(60)).ends_with('…'));
        assert_eq!(title_from("  "), "Новий чат");
    }

    #[test]
    fn chats_saved_by_older_versions_still_open() {
        let old = r#"[{"id":"c19b0c3a5e80","title":"Старий","titled":false,"log":[{"User":"Привіт"},{"Bot":{"text":"Вітаю","steps":[]}}],
            "agent":true,"agent_profile":"general","workspace":"","max_ctx":null}]"#;
        let chats: Vec<Chat> = serde_json::from_str(old).unwrap();
        assert_eq!(chats[0].touched(), 0x19b0c3a5e80 / 1000);
        assert!(chats[0].state() == ChatState::Idle && !chats[0].is_empty());
    }

    #[test]
    fn work_time_includes_earlier_runs() {
        let mut b = Bot { pending: true, took: 100, started: Some(now() - 20), ..Default::default() };
        assert!((120..=122).contains(&b.elapsed()));
        b.finish();
        assert!(!b.running() && b.elapsed() >= 120 && b.started.is_none());
    }
}
