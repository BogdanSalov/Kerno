//! Kerno GUI — десктоп-чат для сервера Kerno без браузера (egui/eframe).
//!
//!   cargo run --release -p kerno-gui
//!   cargo run --release -p kerno-gui -- --server http://192.168.1.10:8080
//!
//! Адреса сервера й користувач задаються в «Налаштуваннях» і зберігаються між запусками.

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
    /// Надсилати повідомлення агенту (кроки з інструментами) замість звичайного чату.
    agent: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { server: "http://127.0.0.1:8080".into(), user: "default".into(), timeout_secs: 300, dark: true, agent: false }
    }
}

enum Msg {
    User(String),
    Sys(String),
    Bot(Bot),
}

#[derive(Default)]
struct Bot {
    text: String,
    pending: bool,
    error: bool,
    turn_id: Option<String>,
    diag: Vec<String>,
    rating: i8,
    fix_open: bool,
    fix_text: String,
    fix_saved: bool,
    fix_focus: bool,
    /// Відповідь агента: кроки й дія, що чекає підтвердження (run_id, опис).
    steps: Vec<String>,
    confirm: Option<(String, String)>,
    confirm_busy: bool,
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
    log: Vec<Msg>,
    input: String,
    busy: bool,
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
        let (tx, rx) = channel();
        let mut app = Self {
            client: Client::new(&settings.server, settings.timeout_secs),
            draft: settings.clone(),
            user_edit: settings.user.clone(),
            settings,
            show_settings: false,
            tx,
            rx,
            log: vec![Msg::Sys(
                "Це десктоп-чат для сервера Kerno. Розкажіть про себе («Мене звати…», «Я живу в…»), завершіть сесію і спитайте «Як мене звати?». Під кожною відповіддю — діагностика: роутер, пам'ять, speculative decoding, early exit, MoE.".into(),
            )],
            input: String::new(),
            busy: false,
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
        };
        app.refresh_all(&cc.egui_ctx);
        app
    }

    fn user(&self) -> String {
        let u = self.settings.user.trim();
        if u.is_empty() { "default".into() } else { u.to_string() }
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
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::Adapters(c.adapters(&u)));
        self.refresh_tasks(ctx);
    }

    fn refresh_tasks(&mut self, ctx: &egui::Context) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::Tasks(c.tasks(&u)));
    }

    fn agent_available(&self) -> bool {
        self.info.as_ref().is_some_and(|i| i["agent"]["available"].as_bool() == Some(true))
    }

    fn send(&mut self, ctx: &egui::Context, text: String) {
        let text = text.trim().to_string();
        if text.is_empty() || self.busy {
            return;
        }
        self.log.push(Msg::User(text.clone()));
        self.log.push(Msg::Bot(Bot { text: "…".into(), pending: true, ..Default::default() }));
        let idx = self.log.len() - 1;
        self.busy = true;
        let (c, u, m) = (self.client.clone(), self.user(), self.msg_model.clone());
        if self.settings.agent && self.agent_available() {
            api::spawn(&self.tx, ctx, move || Event::Agent { idx, res: c.agent(&u, &text, &m) });
        } else {
            api::spawn(&self.tx, ctx, move || Event::Chat { idx, res: c.chat(&u, &text, &m) });
        }
    }

    fn handle(&mut self, ctx: &egui::Context, ev: Event) {
        match ev {
            Event::Chat { idx, res } => {
                self.busy = false;
                if let Some(Msg::Bot(b)) = self.log.get_mut(idx) {
                    b.pending = false;
                    match res {
                        Ok(r) => {
                            let t = r["reply"].as_str().unwrap_or("");
                            b.text = if t.is_empty() { "(порожня відповідь)".into() } else { t.to_string() };
                            b.turn_id = r["turn_id"].as_str().map(str::to_string);
                            b.diag = api::diagnostics(&r);
                            self.conn = Conn::Ok;
                        }
                        Err(e) => {
                            b.text = format!("Помилка: {e}");
                            b.error = true;
                        }
                    }
                }
                self.refresh_user(ctx);
            }
            Event::Agent { idx, res } => {
                self.busy = false;
                if let Some(Msg::Bot(b)) = self.log.get_mut(idx) {
                    b.pending = false;
                    b.confirm_busy = false;
                    match res {
                        Ok(r) => {
                            b.text = api::agent_answer(&r);
                            b.error = false;
                            b.diag = api::model_line(&r).into_iter().collect();
                            b.steps = api::agent_steps(&r);
                            b.turn_id = r["turn_id"].as_str().map(str::to_string);
                            b.confirm = r["pending"].as_object().map(|p| {
                                (
                                    p.get("run_id").and_then(Value::as_str).unwrap_or("").to_string(),
                                    p.get("description").and_then(Value::as_str).unwrap_or("").to_string(),
                                )
                            });
                            self.conn = Conn::Ok;
                        }
                        Err(e) => {
                            b.text = format!("Помилка: {e}");
                            b.error = true;
                            b.confirm = None;
                        }
                    }
                }
                self.refresh_user(ctx);
            }
            Event::Tasks(r) => {
                if let (Ok(t), false) = (&r, self.reminded) {
                    self.reminded = true;
                    let items: Vec<String> = t["reminders"]
                        .as_array()
                        .map(|a| a.iter().map(|k| format!("{} (до {})", k["title"].as_str().unwrap_or(""), k["due"].as_str().unwrap_or(""))).collect())
                        .unwrap_or_default();
                    if !items.is_empty() {
                        self.log.push(Msg::Sys(format!("Нагадування: {}", items.join("; "))));
                    }
                }
                self.tasks = r.ok();
            }
            Event::TaskAction(r) => {
                if let Err(e) = r {
                    self.log.push(Msg::Sys(format!("Задачі: {e}")));
                }
                self.refresh_tasks(ctx);
            }
            Event::SessionEnd(res) => {
                match res {
                    Ok(j) => self.log.push(Msg::Sys(api::session_end_text(&j))),
                    Err(e) => self.log.push(Msg::Sys(format!("Помилка: {e}"))),
                }
                self.refresh_user(ctx);
            }
            Event::MemoryCleared(res) => {
                self.log.push(Msg::Sys(match res {
                    Ok(_) => "Пам'ять користувача стерто.".into(),
                    Err(e) => format!("Помилка: {e}"),
                }));
                self.refresh_user(ctx);
            }
            Event::Facts(r) => self.facts = r.ok(),
            Event::Adapters(r) => self.adapters = r.ok(),
            Event::Models(r) => self.models = r.ok(),
            Event::ModelSelected { name, res } => {
                self.model_loading = None;
                match res {
                    Ok(r) => {
                        let secs = r["millis"].as_f64().unwrap_or(0.0) / 1000.0;
                        self.log.push(Msg::Sys(format!("Модель «{name}» завантажено за {secs:.1} с. Стан діалогу почнеться з нуля.")));
                        self.info = Some(r["info"].clone());
                        if !self.agent_available() {
                            self.settings.agent = false;
                        }
                    }
                    Err(e) => self.log.push(Msg::Sys(format!("Не вдалося завантажити модель «{name}»: {e}. Працює попередня."))),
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
            Event::Feedback { idx, what, res } => {
                if let Err(e) = res {
                    self.log.push(Msg::Sys(format!("Не вдалося зберегти оцінку: {e}")));
                    return;
                }
                if let Some(Msg::Bot(b)) = self.log.get_mut(idx) {
                    match what {
                        Feedback::Rating(r) => b.rating = r,
                        Feedback::Correction(_) => {
                            b.fix_saved = true;
                            b.fix_open = false;
                        }
                    }
                }
            }
            Event::TestConn(addr, r) => self.log.push(Msg::Sys(match r {
                Ok(t) => format!("З'єднання з {addr} є (health: {t})."),
                Err(e) => format!("Немає з'єднання з {addr}: {e}"),
            })),
            Event::Rollback(res) => {
                self.log.push(Msg::Sys(match res {
                    Ok(r) => format!(
                        "Адаптер відкочено. Активна: {}.",
                        r["active"].as_u64().map(|v| format!("v{v}")).unwrap_or_else(|| "базова модель".into())
                    ),
                    Err(e) => format!("Помилка: {e}"),
                }));
                self.refresh_user(ctx);
            }
        }
    }

    fn end_session(&mut self, ctx: &egui::Context) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::SessionEnd(c.end_session(&u)));
    }

    fn clear_memory(&mut self, ctx: &egui::Context) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::MemoryCleared(c.clear_memory(&u)));
    }

    fn send_feedback(&mut self, ctx: &egui::Context, idx: usize, turn_id: String, what: Feedback) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || {
            let res = c.feedback(&u, &turn_id, &what);
            Event::Feedback { idx, what, res }
        });
    }

    fn apply_settings(&mut self, ctx: &egui::Context) {
        self.draft.server = api::normalize_base(&self.draft.server);
        let server_changed = self.draft.server != self.settings.server || self.draft.timeout_secs != self.settings.timeout_secs;
        let user_changed = self.draft.user.trim() != self.settings.user.trim();
        self.settings = self.draft.clone();
        self.user_edit = self.settings.user.clone();
        ctx.set_visuals(if self.settings.dark { egui::Visuals::dark() } else { egui::Visuals::light() });
        if server_changed {
            self.client = Client::new(&self.settings.server, self.settings.timeout_secs);
            self.conn = Conn::Unknown;
            self.info = None;
            self.facts = None;
            self.adapters = None;
            self.log.push(Msg::Sys(format!("Сервер: {}", self.settings.server)));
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
            if ui.button("Завершити сесію").on_hover_text("Консолідація пам'яті та скидання стану діалогу").clicked() {
                self.end_session(&ctx);
            }
            if ui.button("Стерти пам'ять").clicked() {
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
            self.model_picker(ui);
            ui.separator();
            let avail = self.agent_available();
            ui.add_enabled(avail, egui::Checkbox::new(&mut self.settings.agent, "🛠 Агент")).on_hover_text(if avail {
                "Агент думає по кроках і викликає інструменти: калькулятор, дата, задачі, файли, пам'ять, пошук"
            } else {
                "Агент працює лише з готовою моделлю Hugging Face: виберіть її в списку «Модель»"
            });
        });
    }

    fn select_model(&mut self, ctx: &egui::Context, name: String) {
        if self.model_loading.is_some() {
            return;
        }
        self.model_loading = Some(name.clone());
        self.log.push(Msg::Sys(format!("Завантаження моделі «{name}»…")));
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
                let (c, u) = (self.client.clone(), self.user());
                api::spawn(&self.tx, &ctx, move || Event::Rollback(c.rollback(&u)));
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
        egui::ScrollArea::vertical().auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
            let width = ui.available_width();
            for (idx, m) in self.log.iter_mut().enumerate() {
                match m {
                    Msg::User(t) => {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                            bubble(ui, ui.visuals().selection.bg_fill.gamma_multiply(0.6), width * 0.75, |ui| {
                                ui.label(RichText::new(t.as_str()).color(Color32::WHITE));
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
                            if b.pending {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.label("модель думає…");
                                });
                                return;
                            }
                            let text = RichText::new(b.text.as_str());
                            ui.add(egui::Label::new(if b.error { text.color(Color32::from_rgb(230, 90, 80)) } else { text }).selectable(true));
                            if !b.steps.is_empty() {
                                egui::CollapsingHeader::new(format!("Кроки агента ({})", b.steps.len())).id_salt(("steps", idx)).default_open(true).show(ui, |ui| {
                                    for line in &b.steps {
                                        ui.add(egui::Label::new(RichText::new(line.as_str()).small()).wrap().selectable(true));
                                    }
                                });
                            }
                            if let Some((run_id, desc)) = &b.confirm {
                                egui::Frame::new().stroke(egui::Stroke::new(1.0, Color32::from_rgb(217, 164, 0))).corner_radius(8.0).inner_margin(8).show(ui, |ui| {
                                    ui.label(format!("⚠ Агент хоче: {desc}. Дозволити?"));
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
                            let Some(turn) = b.turn_id.clone() else { return };
                            ui.horizontal(|ui| {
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
                                            .desired_width(ui.available_width() - 90.0),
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
            if let Some(Msg::Bot(b)) = self.log.get_mut(idx) {
                b.confirm_busy = true;
            }
            self.busy = true;
            let (c, u) = (self.client.clone(), self.user());
            api::spawn(&self.tx, &ctx, move || Event::Agent { idx, res: c.agent_confirm(&u, &run_id, approve) });
        }
    }

    fn input_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let id = egui::Id::unique("kerno-input");
        // Enter — надіслати, Shift+Enter — новий рядок.
        let enter = ui.memory(|m| m.has_focus(id)) && ui.input_mut(|i| !i.modifiers.shift && i.consume_key(Modifiers::NONE, Key::Enter));
        let mut send = false;
        self.message_model_picker(ui);
        ui.horizontal(|ui| {
            let btn_w = 110.0;
            let r = ui.add(
                egui::TextEdit::multiline(&mut self.input)
                    .id(id)
                    .hint_text("Напишіть повідомлення… (Enter — надіслати, Shift+Enter — новий рядок)")
                    .desired_rows(2)
                    .desired_width(ui.available_width() - btn_w - 8.0),
            );
            let b = ui.add_enabled(!self.busy, egui::Button::new(RichText::new("Надіслати").strong()).min_size(egui::vec2(btn_w, 36.0)));
            send = enter || b.clicked();
            if send {
                r.request_focus();
            }
        });
        if send && !self.busy {
            let text = std::mem::take(&mut self.input);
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
        if code.is_none() && hf.len() < 2 {
            return; // вибирати нема з чого
        }
        let loaded: Vec<&str> = roles["loaded"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        let mark = |n: &str| if loaded.contains(&n) { format!("{n} ●") } else { n.to_string() };
        let label = |v: &str| match v {
            "auto" => "Авто: за змістом запиту".to_string(),
            "chat" => format!("Розмова: {}", chat.unwrap_or("основна модель")),
            "code" => format!("Код: {}", code.unwrap_or("основна модель")),
            n => n.to_string(),
        };
        let mut choice = self.msg_model.clone();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Модель повідомлення:").weak());
            egui::ComboBox::from_id_salt("msg-model")
                .selected_text(label(&choice))
                .width(280.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut choice, "auto".into(), label("auto"))
                        .on_hover_text("Diff, код, «виправ тест» і агент з робочою текою коду — модель для коду, решта — розмовна");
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
        self.msg_model = choice;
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
                ui.label("Тайм-аут запиту, с");
                ui.add(egui::DragValue::new(&mut self.draft.timeout_secs).range(5..=3600));
                ui.end_row();
                ui.label("Тема");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut self.draft.dark, true, "темна");
                    ui.radio_value(&mut self.draft.dark, false, "світла");
                });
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

fn bubble(ui: &mut egui::Ui, fill: Color32, max_w: f32, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new().fill(fill).corner_radius(10.0).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
        ui.set_max_width(max_w);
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
            row("Контекст", fmt_num(n(&c["max_ctx"])));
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
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("top").show(ui, |ui| {
            ui.add_space(4.0);
            self.top_bar(ui);
            ui.add_space(4.0);
        });
        egui::Panel::right("side").resizable(true).default_size(300.0).min_size(220.0).show(ui, |ui| {
            ui.add_space(6.0);
            self.side_panel(ui);
        });
        egui::Panel::bottom("input").show(ui, |ui| {
            ui.add_space(6.0);
            self.input_bar(ui);
            ui.add_space(6.0);
        });
        egui::CentralPanel::default().show(ui, |ui| self.chat_log(ui));
        if self.show_settings {
            self.settings_window(&ctx);
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, SETTINGS_KEY, &self.settings);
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
