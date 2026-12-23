//! Вікно програми: верхній рядок, список чатів, розмова, поле вводу, права панель і діалоги.
//!
//! На широкому вікні панелі стоять поруч із чатом, на вузькому відкриваються поверх нього.

use eframe::egui;
use egui::containers::menu::{MenuButton, MenuConfig};
use egui::{Align, Key, Layout, Modal, Modifiers, PopupCloseBehavior, RichText};
use serde_json::Value;

use crate::api::{self, Client, Event, Feedback};
use crate::text::{diff, duration, fmt_num, human_size, rich_text, Step};
use crate::theme::{dot, palette, quiet, working};
use crate::{now, project_name, App, Ask, Bot, Chat, ChatState, Conn, Dialog, Drawer, Editing, Msg, Project, SideTab};

/// Найбільша ширина розмови: довші рядки важко читати.
const COLUMN: f32 = 820.0;

/// Дія, вибрана в меню чату.
enum ChatAction {
    Rename,
    Pin,
    Copy,
    EndSession,
    Delete,
}

/// Дія під відповіддю.
enum Action {
    Feedback(String, Feedback),
    Confirm(String, bool),
    Resume(String),
    Undo(String, Vec<String>),
    Retry,
    /// Інша відповідь на те саме запитання.
    Again,
    /// Виправити це повідомлення користувача.
    Edit,
}

impl App {
    pub fn show(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.width = ui.available_width();
        let p = palette(ui);
        let side_frame = egui::Frame::new().fill(p.side).inner_margin(10);
        if self.drawer.is_some_and(|d| self.docks(d)) {
            self.drawer = None;
        }
        if self.settings.show_chats && self.docks(Drawer::Chats) {
            egui::Panel::left("chats").resizable(true).default_size(230.0).size_range(180.0..=360.0).frame(side_frame).show(ui, |ui| self.chats_panel(ui));
        }
        if self.settings.side_open && self.docks(Drawer::Side) {
            egui::Panel::right("side").resizable(true).default_size(290.0).size_range(240.0..=440.0).frame(side_frame).show(ui, |ui| self.side_panel(ui));
        }
        egui::Panel::top("top").frame(egui::Frame::new().fill(p.bg).inner_margin(egui::Margin::symmetric(10, 6))).show(ui, |ui| self.header(ui));
        egui::Panel::bottom("input")
            .show_separator_line(false)
            .frame(egui::Frame::new().fill(p.bg).inner_margin(egui::Margin { left: 12, right: 12, top: 4, bottom: 12 }))
            .show(ui, |ui| column(ui, |ui| self.composer(ui)));
        egui::CentralPanel::default().frame(egui::Frame::new().fill(p.bg).inner_margin(egui::Margin { left: 12, right: 12, top: 0, bottom: 0 })).show(ui, |ui| self.chat_log(ui));
        self.dropped_files(&ctx);
        self.show_drawer(&ctx);
        self.show_dialog(&ctx);
        self.show_toasts(&ctx);
    }

    // ---------- Верхній рядок ----------

    fn header(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let mut action = None;
        ui.horizontal(|ui| {
            if quiet(ui, "☰", "Список чатів (Ctrl+B)").clicked() {
                self.toggle(Drawer::Chats);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let open = self.settings.side_open && self.docks(Drawer::Side);
                let tasks = self.open_tasks();
                let label = if tasks > 0 { format!("Панель · {tasks}") } else { "Панель".into() };
                if ui.add(egui::Button::selectable(open, label)).on_hover_text("Задачі, файли, пам'ять і модель (Ctrl+J)").clicked() {
                    self.toggle(Drawer::Side);
                }
                let chat = self.cur();
                MenuButton::from_button(egui::Button::new("…").frame_when_inactive(false)).ui(ui, |ui| action = chat_menu(ui, chat));
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let title = ui.add(egui::Label::new(RichText::new(&self.cur().title).strong()).truncate().sense(egui::Sense::click()));
                    if title.double_clicked() {
                        action = Some(ChatAction::Rename);
                    }
                });
            });
        });
        if let Conn::Err(error) = &self.conn {
            let error = error.clone();
            ui.horizontal_wrapped(|ui| {
                dot(ui, palette(ui).err);
                ui.label(RichText::new(format!("Немає зв'язку з {}. Підключення повториться саме.", self.settings.server)).small()).on_hover_text(error);
                if ui.small_button("Змінити адресу").clicked() {
                    self.open_settings();
                }
            });
        }
        if let Some(action) = action {
            let id = self.cur().id.clone();
            self.chat_action(&ctx, &id, action);
        }
    }

    fn chat_action(&mut self, ctx: &egui::Context, id: &str, action: ChatAction) {
        let Some(chat) = self.chat_by_id(id) else { return };
        match action {
            ChatAction::Rename => self.dialog = Some(Dialog::Rename { id: id.into(), name: chat.title.clone() }),
            ChatAction::Pin => chat.pinned = !chat.pinned,
            ChatAction::Copy => {
                ctx.copy_text(chat_as_text(chat));
                self.notify("Чат скопійовано");
            }
            ChatAction::EndSession => self.end_session(ctx, id.into()),
            ChatAction::Delete => self.dialog = Some(Dialog::DeleteChat(id.into())),
        }
    }

    // ---------- Список чатів ----------

    fn chats_panel(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::Panel::bottom(ui.scope_id().with("server")).show_separator_line(false).frame(egui::Frame::new()).show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let p = palette(ui);
                let (color, tip) = match &self.conn {
                    Conn::Ok => (p.ok, "Підключено".to_string()),
                    Conn::Unknown => (p.muted, "Перевірка з'єднання…".into()),
                    Conn::Err(e) => (p.err, e.clone()),
                };
                dot(ui, color).on_hover_text(tip);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if quiet(ui, "⚙", "Налаштування (Ctrl+,)").clicked() {
                        self.open_settings();
                    }
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        let host = self.settings.server.trim_start_matches("http://").trim_start_matches("https://");
                        ui.add(egui::Label::new(RichText::new(format!("{} · {host}", self.user())).small().weak()).truncate());
                    });
                });
            });
        });
        if ui.add_sized([ui.available_width(), 30.0], egui::Button::new(RichText::new("+ Новий чат").strong())).on_hover_text("Ctrl+N").clicked() {
            self.new_chat();
        }
        let filter = ui.add(egui::TextEdit::singleline(&mut self.chat_filter).hint_text("Пошук чатів").desired_width(f32::INFINITY));
        if std::mem::take(&mut self.focus_filter) {
            filter.request_focus();
        }
        if filter.has_focus() && ui.input(|i| i.key_pressed(Key::Escape)) {
            self.chat_filter.clear();
        }
        let filter = self.chat_filter.trim().to_lowercase();
        let visible = |chat: &Chat| {
            filter.is_empty()
                || chat.title.to_lowercase().contains(&filter)
                || chat.log.iter().any(|m| matches!(m, Msg::User(ask) if ask.text.to_lowercase().contains(&filter)))
        };
        let mut open = None;
        let mut action = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let mut any = false;
            for (group, name) in GROUPS.iter().enumerate() {
                let mut header = false;
                for (i, chat) in self.chats.iter().enumerate().filter(|(_, c)| group_of(c) == group && visible(c)) {
                    if !header {
                        header = true;
                        any = true;
                        ui.add_space(6.0);
                        ui.label(RichText::new(*name).small().weak());
                    }
                    let row = chat_row(ui, chat, i == self.current);
                    if row.clicked() {
                        open = Some(i);
                    }
                    if row.double_clicked() {
                        action = Some((chat.id.clone(), ChatAction::Rename));
                    }
                    row.context_menu(|ui| {
                        if let Some(chosen) = chat_menu(ui, chat) {
                            action = Some((chat.id.clone(), chosen));
                        }
                    });
                }
            }
            if !any {
                ui.add_space(8.0);
                ui.label(RichText::new("Нічого не знайдено").weak());
            }
        });
        if let Some(i) = open {
            self.current = i;
            self.focus_input = true;
            self.drawer = None;
        }
        if let Some((id, action)) = action {
            self.chat_action(&ctx, &id, action);
        }
    }

    // ---------- Розмова ----------

    fn chat_log(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let mut action = None;
        let mut example = None;
        let id = self.cur().id.clone();
        egui::ScrollArea::vertical().id_salt(("log", &id)).auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
            column(ui, |ui| {
                ui.add_space(12.0);
                let chat = &mut self.chats[self.current];
                if chat.is_empty() {
                    example = welcome(ui, chat);
                }
                let busy = chat.busy;
                let last = chat.log.len().saturating_sub(1);
                for (idx, m) in chat.log.iter_mut().enumerate() {
                    match m {
                        Msg::User(ask) => {
                            if user_message(ui, &ask.shown(), !busy) {
                                action = Some((idx, Action::Edit));
                            }
                        }
                        Msg::Sys(t) => {
                            ui.vertical_centered(|ui| ui.add(egui::Label::new(RichText::new(t.as_str()).small().weak()).wrap()));
                        }
                        Msg::Bot(b) => {
                            // Окремий id: блоки з'являються й зникають, а розгорнуте має лишатися розгорнутим.
                            ui.push_id(idx, |ui| {
                                if let Some(chosen) = bot_message(ui, b, idx, busy, idx == last) {
                                    action = Some((idx, chosen));
                                }
                            });
                        }
                    }
                    ui.add_space(10.0);
                }
            });
        });
        if let Some(text) = example {
            self.fill_input(&ctx, text);
        }
        match action {
            Some((idx, Action::Feedback(turn, what))) => self.send_feedback(&ctx, idx, turn, what),
            Some((idx, Action::Confirm(run_id, approve))) => self.confirm_action(&ctx, idx, run_id, approve),
            Some((idx, Action::Resume(run_id))) => self.resume_agent(&ctx, idx, run_id),
            Some((idx, Action::Undo(run_id, files))) => self.dialog = Some(Dialog::Undo { idx, run_id, files }),
            Some((idx, Action::Retry)) => self.retry(&ctx, idx),
            Some((idx, Action::Again)) => self.answer_again(&ctx, idx),
            Some((idx, Action::Edit)) => self.edit(&ctx, idx),
            None => {}
        }
    }

    // ---------- Поле вводу ----------

    fn composer(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let p = palette(ui);
        self.queue(ui);
        self.editing(ui);
        self.photos(ui);
        egui::Frame::new().fill(p.side).stroke(egui::Stroke::new(1.0, p.border)).corner_radius(12.0).inner_margin(egui::Margin::symmetric(10, 8)).show(ui, |ui| {
            let id = input_id();
            let focused = ui.memory(|m| m.has_focus(id));
            let enter = focused && ui.input_mut(|i| !i.modifiers.shift && i.consume_key(Modifiers::NONE, Key::Enter));
            // ↑ у порожньому полі повертає попередній запит.
            if focused && self.cur().input.is_empty() && ui.input(|i| i.key_pressed(Key::ArrowUp)) {
                if let Some(text) = self.cur().last_user_text().map(str::to_string) {
                    self.fill_input(&ctx, text);
                }
            }
            let hint = if self.cur().busy { "Наступне повідомлення піде в чергу…" } else { "Запитання або завдання…" };
            let mut stop = false;
            let mut send = enter;
            ui.horizontal_top(|ui| {
                let size = egui::vec2(88.0, 28.0);
                let width = (ui.available_width() - size.x - ui.spacing().item_spacing.x).max(60.0);
                ui.vertical(|ui| {
                    ui.set_width(width);
                    egui::ScrollArea::vertical().id_salt("composer").max_height(180.0).auto_shrink([false, true]).show(ui, |ui| {
                        let edit = ui.add(
                            egui::TextEdit::multiline(&mut self.chats[self.current].input)
                                .id(id)
                                .hint_text(hint)
                                .desired_rows(1)
                                .desired_width(f32::INFINITY)
                                .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(2, 5))),
                        );
                        if std::mem::take(&mut self.focus_input) || send {
                            edit.request_focus();
                        }
                    });
                });
                let (busy, empty) = (self.cur().busy, self.cur().input.trim().is_empty() && self.cur().photos.is_empty());
                let stopping = matches!(self.cur().log.last(), Some(Msg::Bot(b)) if b.stopping);
                if busy && empty {
                    let label = if stopping { "Зупиняю…" } else { "■ Стоп" };
                    stop = ui.add_enabled(!stopping, egui::Button::new(label).min_size(size)).on_hover_text("Зупинити. Уже виконане збережеться").clicked();
                } else {
                    let label = RichText::new(if busy { "У чергу" } else { "Надіслати" }).strong();
                    let button = egui::Button::new(label).min_size(size).fill(p.user);
                    if ui.add_enabled(!empty, button).on_hover_text("Enter; новий рядок — Shift+Enter").clicked() {
                        send = true;
                        self.focus_input = true;
                    }
                }
            });
            ui.horizontal_wrapped(|ui| self.options(ui));
            if stop {
                self.focus_input = true;
                self.stop(&ctx);
            } else if send {
                let text = std::mem::take(&mut self.cur().input);
                self.send(&ctx, text);
            }
        });
    }

    /// Вставляє готовий текст у поле вводу й ставить курсор у кінець.
    fn fill_input(&mut self, ctx: &egui::Context, text: String) {
        let mut state = egui::TextEdit::load_state(ctx, input_id()).unwrap_or_default();
        let end = egui::text::CCursor::new(text.chars().count());
        state.cursor.set_char_range(Some(egui::text::CCursorRange::one(end)));
        egui::TextEdit::store_state(ctx, input_id(), state);
        self.cur().input = text;
        self.focus_input = true;
    }

    /// Повертає повідомлення в поле вводу, щоб його виправити.
    fn edit(&mut self, ctx: &egui::Context, idx: usize) {
        let chat = self.cur();
        let Some(Msg::User(Ask { text, photos })) = chat.log.get(idx) else { return };
        let (text, asked) = (text.clone(), photos.clone());
        let (draft, photos) = match chat.editing.take() {
            Some(e) => (e.draft, e.photos),
            None => (std::mem::take(&mut chat.input), std::mem::take(&mut chat.photos)),
        };
        chat.photos = asked;
        chat.editing = Some(Editing { idx, draft, photos });
        self.fill_input(ctx, text);
    }

    fn cancel_edit(&mut self) {
        let chat = self.cur();
        if let Some(editing) = chat.editing.take() {
            chat.input = editing.draft;
            chat.photos = editing.photos;
            self.focus_input = true;
        }
    }

    /// Нагадує, яке повідомлення виправляють і що станеться з розмовою після нього.
    fn editing(&mut self, ui: &mut egui::Ui) {
        let chat = self.cur();
        let Some(editing) = &chat.editing else { return };
        let after = &chat.log[(editing.idx + 1).min(chat.log.len())..];
        let mut text = String::from(if after.iter().any(|m| matches!(m, Msg::User(_))) {
            "Виправляєте повідомлення: відповідь і вся розмова після нього зникнуть."
        } else {
            "Виправляєте повідомлення: відповідь на нього зміниться."
        });
        if after.iter().any(|m| matches!(m, Msg::Bot(b) if b.undo.is_some())) {
            text.push_str(" Зміни у файлах лишаться.");
        }
        let mut cancel = ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                cancel |= quiet(ui, "✖", "Не виправляти (Esc)").clicked();
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| ui.add(egui::Label::new(RichText::new(text).small().color(palette(ui).warn)).wrap()));
            });
        });
        if cancel {
            self.cancel_edit();
        }
    }

    /// Фото, які підуть із наступним повідомленням.
    fn photos(&mut self, ui: &mut egui::Ui) {
        let mut remove = None;
        ui.horizontal_wrapped(|ui| {
            for (i, name) in self.cur().photos.iter().enumerate() {
                if ui.button(format!("📷 {name}  ✖")).on_hover_text("Не надсилати це фото").clicked() {
                    remove = Some(i);
                }
            }
        });
        if let Some(i) = remove {
            self.cur().photos.remove(i);
        }
    }

    /// Повідомлення, що чекають своєї черги.
    fn queue(&mut self, ui: &mut egui::Ui) {
        let chat = self.cur();
        if chat.queue.is_empty() {
            return;
        }
        let ctx = ui.ctx().clone();
        let busy = chat.busy;
        let (mut remove, mut send) = (None, None);
        for (i, ask) in chat.queue.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(RichText::new(if busy { "У черзі" } else { "Чекає" }).small().weak());
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if quiet(ui, "✖", "Прибрати з черги").clicked() {
                        remove = Some(i);
                    }
                    if !busy && ui.small_button("Надіслати").clicked() {
                        send = Some(i);
                    }
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| ui.add(egui::Label::new(ask.shown().replace('\n', " ")).truncate()));
                });
            });
        }
        if let Some(i) = remove {
            chat.queue.remove(i);
        }
        if let Some(i) = send {
            let ask = chat.queue.remove(i);
            self.ask(&ctx, ask);
        }
    }

    /// Проєкт, модель і пошук для наступного повідомлення.
    fn options(&mut self, ui: &mut egui::Ui) {
        self.attach_button(ui);
        self.project_menu(ui);
        self.model_menu(ui);
        if self.web_available() && ui.add(egui::Button::selectable(self.search_web, "Інтернет")).on_hover_text("Дозволити пошук, коли він потрібен для відповіді").clicked() {
            self.search_web = !self.search_web;
            self.focus_input = true;
        }
    }

    /// Проєкт вибирають або створюють за назвою, а теку на сервері знає сервер.
    fn project_menu(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let local = api::is_local(&self.settings.server);
        let (chat_id, current, status) = {
            let chat = self.cur();
            (chat.id.clone(), chat.workspace.clone(), chat.ws_status.clone())
        };
        // Теки поза списком, з якими чати вже працюють, теж лишаються під рукою.
        let mut projects = self.projects.clone();
        for ws in self.chats.iter().map(|c| &c.workspace) {
            if !ws.is_empty() && !projects.iter().any(|p| p.workspace == *ws) {
                projects.push(Project { name: project_name(ws).to_owned(), workspace: ws.clone(), github: false });
            }
        }
        let p = palette(ui);
        let error = status.and_then(Result::err);
        let label = RichText::new(format!("📁 {} ⏷", if current.is_empty() { "Проєкт" } else { project_name(&current) }));
        let (mut chosen, mut create, mut update) = (None, None, false);
        let github = projects.iter().any(|p| p.github && p.workspace == current);
        let updating = self.updating;
        let first = self.project_menu.is_none();
        let (button, popup) = menu(if error.is_some() { label.color(p.err) } else { label })
            .config(MenuConfig::new().close_behavior(PopupCloseBehavior::CloseOnClickOutside))
            .ui(ui, |ui| {
                ui.set_width((self.width - 60.0).min(300.0));
                let form = self.project_menu.get_or_insert_default();
                egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                    ui.with_layout(Layout::top_down_justified(Align::Min), |ui| {
                        if ui.add(egui::Button::selectable(current.is_empty(), "Без проєкту")).clicked() {
                            chosen = Some(String::new());
                        }
                        for Project { name, workspace: ws, .. } in &projects {
                            let row = ui.add(egui::Button::selectable(*ws == current, name.as_str()).truncate());
                            if row.clicked() {
                                chosen = Some(ws.clone());
                            }
                            if name != ws {
                                row.on_hover_text(ws);
                            }
                        }
                    });
                });
                if github && ui.add_enabled(!updating, egui::Button::new(if updating { "Оновлюю…" } else { "Оновити з GitHub" })).clicked() {
                    update = true;
                }
                ui.separator();
                ui.label("Новий проєкт");
                ui.horizontal(|ui| {
                    let field = ui.add(egui::TextEdit::singleline(&mut form.name).hint_text("Назва або посилання на GitHub").desired_width(ui.available_width() - 90.0));
                    if first {
                        field.request_focus();
                    }
                    let enter = field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    let ready = !form.name.trim().is_empty() && !form.creating;
                    if (ui.add_enabled(ready, egui::Button::new("Створити")).clicked() || enter) && ready {
                        form.creating = true;
                        form.error = None;
                        create = Some(form.name.trim().to_owned());
                    }
                });
                if form.creating && form.name.contains("github.com") {
                    ui.label(RichText::new("Завантажую репозиторій…").small().weak());
                }
                if let Some(e) = form.error.as_ref().or(error.as_ref()) {
                    ui.label(RichText::new(e).small().color(p.err));
                }
                // Чужий комп'ютер приймає лише проєкти зі списку, тож шлях там не допоможе.
                if local {
                    ui.collapsing("Інша тека на цьому комп'ютері", |ui| {
                        let field = ui.add(egui::TextEdit::singleline(&mut form.path).hint_text("/шлях/до/теки").desired_width(f32::INFINITY));
                        let enter = field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        if (ui.button("Відкрити").clicked() || enter) && !form.path.trim().is_empty() {
                            chosen = Some(form.path.trim().to_owned());
                        }
                    });
                }
                if chosen.is_some() {
                    ui.close();
                }
            });
        button.on_hover_text(if current.is_empty() { "Проєкт, з яким працює Kerno: код і документи" } else { &current });
        if popup.is_none() {
            // Незавершене введення не лишається до наступного відкриття.
            self.project_menu = None;
        } else if first {
            self.refresh_projects(&ctx);
        }
        if update {
            self.update_project(&ctx, current.clone());
        }
        if let Some(name) = create {
            self.create_project(&ctx, name);
        }
        if let Some(workspace) = chosen {
            self.focus_input = true;
            self.choose_project(&ctx, &chat_id, workspace);
        }
    }

    /// Одне меню замість трьох списків: хто відповідає, основна модель сервера й розмір контексту.
    fn model_menu(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        if let Some(name) = &self.model_loading {
            working(ui);
            ui.label(RichText::new(format!("Завантажується {name}")).weak());
            return;
        }
        let Some(m) = self.models.clone() else { return };
        let (chat, code) = (m["roles"]["chat"].as_str(), m["roles"]["code"].as_str());
        let list = m["models"].as_array().cloned().unwrap_or_default();
        let active = m["active"].as_str().unwrap_or("");
        let loaded: Vec<&str> = m["roles"]["loaded"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let mut choice = self.msg_model.clone();
        let short = match choice.as_str() {
            "auto" => "Авто",
            "chat" => "Розмова",
            "code" => "Код",
            "(вбудована)" => "Гібрид Kerno",
            name => name,
        };
        let mut max_ctx = self.cur().max_ctx;
        let (mut load, mut rescan) = (None, false);
        menu(format!("Модель: {short} ⏷")).ui(ui, |ui| {
            ui.set_min_width(230.0);
            ui.label(RichText::new("Хто відповідає").small().weak());
            ui.selectable_value(&mut choice, "auto".into(), "Авто: за змістом запиту")
                .on_hover_text("Код, diff і завдання в проєкті йдуть у модель для коду, решта — у розмовну");
            ui.selectable_value(&mut choice, "chat".into(), format!("Розмова: {}", chat.unwrap_or("основна модель")));
            if let Some(code) = code {
                ui.selectable_value(&mut choice, "code".into(), format!("Код: {code}"));
            }
            ui.selectable_value(&mut choice, "(вбудована)".into(), "Гібрид Kerno");
            for name in list.iter().filter(|x| x["kind"] == "hf").filter_map(|x| x["name"].as_str()) {
                let label = if loaded.contains(&name) { format!("{name} · у пам'яті") } else { name.to_string() };
                ui.selectable_value(&mut choice, name.into(), label);
            }
            ui.separator();
            ui.menu_button(format!("Основна модель: {active}"), |ui| {
                for e in &list {
                    let Some(name) = e["name"].as_str() else { continue };
                    let label = match e["size_bytes"].as_f64() {
                        Some(size) if size > 0.0 => format!("{name}  ({})", human_size(size)),
                        _ => name.to_string(),
                    };
                    if ui.selectable_label(name == active, label).on_hover_text(e["description"].as_str().unwrap_or("")).clicked() && name != active {
                        load = Some(name.to_string());
                    }
                }
                ui.separator();
                rescan = ui.button("Оновити список").on_hover_text(match m["models_dir"].as_str() {
                    Some(dir) => format!("Тека моделей на сервері: {dir}"),
                    None => "Тека моделей не задана: додайте models_dir у kerno.toml поруч із сервером".into(),
                }).clicked();
            });
            ui.menu_button(format!("Контекст: {}", max_ctx.map_or("Авто".into(), |n| fmt_num(n as u64))), |ui| {
                ui.selectable_value(&mut max_ctx, None, "Авто");
                for size in [2048, 4096, 8192, 16384, 32768, 65536, 131072] {
                    ui.selectable_value(&mut max_ctx, Some(size), fmt_num(size as u64));
                }
            }).response.on_hover_text("Скільки токенів розмови бачить модель. Менше — швидше на слабкому комп'ютері");
        });
        self.cur().max_ctx = max_ctx;
        if self.msg_model != choice {
            self.msg_model = choice;
            self.focus_input = true;
            self.adapters = None;
            self.refresh_adapters(&ctx);
        }
        if let Some(name) = load {
            self.select_model(&ctx, name);
        }
        if rescan {
            self.refresh_models(&ctx);
        }
    }

    // ---------- Права панель ----------

    fn open_tasks(&self) -> usize {
        self.tasks.as_ref().and_then(|t| t["open"].as_array()).map_or(0, Vec::len)
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            for (tab, name) in [(SideTab::Tasks, "Задачі"), (SideTab::Files, "Файли"), (SideTab::Memory, "Пам'ять"), (SideTab::Model, "Модель")] {
                ui.selectable_value(&mut self.settings.side_tab, tab, name);
            }
        });
        ui.separator();
        egui::ScrollArea::vertical().id_salt(self.settings.side_tab as u8).auto_shrink([false, false]).show(ui, |ui| match self.settings.side_tab {
            SideTab::Tasks => self.tasks_tab(ui),
            SideTab::Files => self.files_tab(ui),
            SideTab::Memory => self.memory_tab(ui),
            SideTab::Model => self.model_tab(ui),
        });
    }

    fn tasks_tab(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let p = palette(ui);
        let field = |ui: &mut egui::Ui, text: &mut String, hint: &str, width: f32| {
            let r = ui.add(egui::TextEdit::singleline(text).hint_text(hint).desired_width(width));
            r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter))
        };
        let mut enter = field(ui, &mut self.task_title, "Нова задача", f32::INFINITY);
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 90.0).max(60.0);
            enter |= field(ui, &mut self.task_due, "завтра 9:00", width);
            enter |= ui.button("Додати").clicked();
        });
        if enter && !self.task_title.trim().is_empty() {
            let (c, u) = (self.client.clone(), self.user());
            let args = serde_json::json!({ "title": std::mem::take(&mut self.task_title).trim(), "due": std::mem::take(&mut self.task_due).trim() });
            api::spawn(&self.tx, &ctx, move || Event::TaskAction(c.tool(&u, "task_add", args)));
        }
        ui.add_space(6.0);
        let mut done = None;
        if self.open_tasks() == 0 {
            ui.label(RichText::new("Відкритих задач немає").weak());
        } else if let Some(tasks) = &self.tasks {
            let now = tasks["now"].as_str().unwrap_or("");
            for t in tasks["open"].as_array().into_iter().flatten() {
                ui.horizontal_top(|ui| {
                    if ui.checkbox(&mut false, "").on_hover_text("Позначити виконаною").changed() {
                        done = t["id"].as_u64();
                    }
                    ui.vertical(|ui| {
                        ui.add(egui::Label::new(t["title"].as_str().unwrap_or("")).wrap());
                        if let Some(due) = t["due"].as_str() {
                            let late = !now.is_empty() && due < now;
                            let text = RichText::new(if late { format!("прострочено, {due}") } else { format!("до {due}") }).small();
                            ui.label(text.color(if late { p.err } else { p.muted }));
                        }
                    });
                });
            }
        }
        if let Some(id) = done {
            let (c, u) = (self.client.clone(), self.user());
            api::spawn(&self.tx, &ctx, move || Event::TaskAction(c.tool(&u, "task_done", serde_json::json!({ "id": id }))));
        }
    }

    fn memory_tab(&mut self, ui: &mut egui::Ui) {
        let facts = self.facts.as_ref().and_then(Value::as_array).filter(|a| !a.is_empty());
        ui.label(RichText::new("Що Kerno пам'ятає про вас у всіх чатах").small().weak());
        ui.add_space(4.0);
        match facts {
            Some(facts) => {
                for f in facts {
                    let kind = if f["kind"] == "Semantic" { "закріплений факт" } else { "факт з останніх розмов" };
                    ui.add(egui::Label::new(f["text"].as_str().unwrap_or("")).wrap()).on_hover_text(format!("{kind}, сила {:.2}", f["strength"].as_f64().unwrap_or(0.0)));
                    ui.separator();
                }
                if ui.button(RichText::new("Стерти пам'ять…").color(palette(ui).err)).clicked() {
                    self.drawer = None;
                    self.dialog = Some(Dialog::ClearMemory);
                }
            }
            None => {
                ui.label(RichText::new("Поки що порожньо").weak());
            }
        }
    }

    fn model_tab(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        if let Some(active) = self.models.as_ref().and_then(|m| m["active"].as_str()) {
            ui.add(egui::Label::new(RichText::new(active).strong()).wrap());
        }
        match &self.info {
            Some(info) => info_ui(ui, info),
            None => {
                ui.label(RichText::new("Дані з'являться після підключення до сервера").weak());
            }
        }
        ui.add_space(10.0);
        ui.label(RichText::new("Донавчання (LoRA)").strong());
        let mut rollback = false;
        match self.adapters.as_ref().and_then(|a| Some((a, a["versions"].as_array().filter(|v| !v.is_empty())?))) {
            Some((a, versions)) => {
                ui.label(format!("Активна: {}", a["active"].as_u64().map_or("базова модель".into(), |v| format!("v{v}"))));
                for m in versions.iter().rev() {
                    let mark = if m["accepted"] == true { "прийнято" } else { "відхилено" };
                    ui.add(egui::Label::new(RichText::new(format!("v{} · {mark} · {} прикл. · {}", m["version"], m["filter"]["used"], m["reason"].as_str().unwrap_or(""))).small()).wrap());
                }
                rollback = ui.button("Повернути попередню").clicked();
            }
            None => {
                ui.add(egui::Label::new(RichText::new("Ще не було. Потрібні навчена модель і ваші оцінки відповідей.").weak()).wrap());
            }
        }
        ui.add_space(10.0);
        if ui.button("Оновити дані").clicked() {
            self.refresh_all(&ctx);
        }
        if rollback {
            let (c, u, model) = (self.client.clone(), self.user(), self.msg_model.clone());
            api::spawn(&self.tx, &ctx, move || Event::Rollback(c.rollback(&u, &model)));
        }
    }

    // ---------- Поверх вікна ----------

    fn show_drawer(&mut self, ctx: &egui::Context) {
        let Some(drawer) = self.drawer else { return };
        let align = if drawer == Drawer::Chats { egui::Align2::LEFT_TOP } else { egui::Align2::RIGHT_TOP };
        let id = egui::Id::unique(("drawer", drawer == Drawer::Chats));
        let height = ctx.content_rect().height() - 20.0;
        let width = (self.width * 0.85).min(300.0) - 20.0;
        let modal = Modal::new(id).area(Modal::default_area(id).anchor(align, egui::Vec2::ZERO)).frame(egui::Frame::new().fill(ctx.global_style().visuals.window_fill).inner_margin(10));
        let shown = modal.show(ctx, |ui| {
            ui.set_width(width);
            ui.set_height(height);
            match drawer {
                Drawer::Chats => self.chats_panel(ui),
                Drawer::Side => self.side_panel(ui),
            }
        });
        if shown.should_close() {
            self.drawer = None;
        }
    }

    fn show_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut dialog) = self.dialog.take() else { return };
        let mut done = false;
        let shown = Modal::new(egui::Id::unique("dialog")).frame(egui::Frame::popup(&ctx.global_style()).inner_margin(16)).show(ctx, |ui| {
            ui.set_width((self.width - 60.0).min(380.0));
            match &mut dialog {
                Dialog::Settings => done = self.settings_form(ui),
                Dialog::Rename { id, name } => {
                    ui.label(RichText::new("Назва чату").strong());
                    let field = ui.add(egui::TextEdit::singleline(name).desired_width(f32::INFINITY));
                    let enter = field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if !field.has_focus() && !enter && ui.memory(|m| m.focused().is_none()) {
                        field.request_focus();
                    }
                    ui.horizontal(|ui| {
                        if ui.button(RichText::new("Зберегти").strong()).clicked() || enter {
                            done = true;
                            if let Some(chat) = self.chat_by_id(id).filter(|_| !name.trim().is_empty()) {
                                chat.title = name.trim().to_string();
                                chat.titled = true;
                            }
                        }
                        done |= ui.button("Скасувати").clicked();
                    });
                }
                Dialog::DeleteChat(id) => {
                    let title = self.chat_by_id(id).map(|c| c.title.clone()).unwrap_or_default();
                    match question(ui, &format!("Видалити чат «{title}»?"), "Повернути його не можна. Пам'ять про вас лишиться.", "Видалити") {
                        Some(true) => {
                            self.delete_chat(ctx, id);
                            done = true;
                        }
                        Some(false) => done = true,
                        None => {}
                    }
                }
                Dialog::Undo { idx, run_id, files } => {
                    let text = format!("Файли стануть такими, як були до цього завдання:\n{}", files.join("\n"));
                    match question(ui, "Скасувати зміни агента?", &text, "Повернути файли") {
                        Some(true) => {
                            self.undo_agent(ctx, *idx, std::mem::take(run_id));
                            done = true;
                        }
                        Some(false) => done = true,
                        None => {}
                    }
                }
                Dialog::RemoveFile(name) => match question(ui, &format!("Прибрати «{name}» з Kerno?"), "Зникне лише копія на комп'ютері із сервером. Ваш файл лишиться.", "Прибрати") {
                    Some(true) => {
                        self.remove_file(ctx, std::mem::take(name));
                        done = true;
                    }
                    Some(false) => done = true,
                    None => {}
                },
                Dialog::ClearMemory => match question(ui, "Стерти всю пам'ять?", "Kerno забуде все, що знає про вас, у всіх чатах. Повернути це не можна.", "Стерти") {
                    Some(true) => {
                        self.clear_memory(ctx);
                        done = true;
                    }
                    Some(false) => done = true,
                    None => {}
                },
            }
        });
        if !done && !shown.should_close() {
            self.dialog = Some(dialog);
        }
    }

    /// Повертає true, коли вікно треба закрити.
    fn settings_form(&mut self, ui: &mut egui::Ui) -> bool {
        let ctx = ui.ctx().clone();
        let p = palette(ui);
        let mut done = false;
        ui.label(RichText::new("Налаштування").heading().strong());
        ui.add_space(6.0);
        ui.label("Адреса сервера");
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 100.0).max(100.0);
            ui.add(egui::TextEdit::singleline(&mut self.draft.server).desired_width(width).hint_text("http://127.0.0.1:8080"));
            if ui.button("Перевірити").clicked() {
                self.test_result = None;
                let (server, timeout) = (api::normalize_base(&self.draft.server), self.draft.timeout_secs.min(10));
                api::spawn(&self.tx, &ctx, move || {
                    let (signed, res) = Client::sign_in_and_check(&server, timeout);
                    Event::TestConn { server, signed, res }
                });
            }
        });
        match &self.test_result {
            Some(Ok(text)) => ui.label(RichText::new(text).small().color(p.ok)),
            Some(Err(text)) => ui.label(RichText::new(text).small().color(p.err)),
            None => ui.label(""),
        };
        ui.label("Користувач").on_hover_text("За цим ім'ям сервер зберігає пам'ять і задачі");
        ui.add(egui::TextEdit::singleline(&mut self.draft.user).desired_width(f32::INFINITY));
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label("Тема");
            ui.selectable_value(&mut self.draft.dark, true, "Темна");
            ui.selectable_value(&mut self.draft.dark, false, "Світла");
        });
        ui.horizontal(|ui| {
            ui.label("Масштаб");
            ui.add(egui::Slider::new(&mut self.draft.zoom, 0.7..=1.6).step_by(0.05).custom_formatter(|v, _| format!("{:.0}%", v * 100.0)));
        });
        ui.horizontal(|ui| {
            ui.label("Чекати сервер, с").on_hover_text("Скільки чекати, якщо сервер зовсім мовчить. Довгі завдання це не обриває.");
            ui.add(egui::DragValue::new(&mut self.draft.timeout_secs).range(5..=3600));
        });
        egui::CollapsingHeader::new("Гарячі клавіші").show(ui, |ui| {
            egui::Grid::new("keys").num_columns(2).show(ui, |ui| {
                for (keys, what) in SHORTCUTS {
                    ui.label(RichText::new(*keys).monospace());
                    ui.label(*what);
                    ui.end_row();
                }
            });
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button(RichText::new("Зберегти").strong()).clicked() {
                self.apply_settings(&ctx);
                done = true;
            }
            done |= ui.button("Скасувати").clicked();
        });
        done
    }

    fn show_toasts(&mut self, ctx: &egui::Context) {
        if self.toasts.is_empty() {
            return;
        }
        let mut close = None;
        egui::Area::new(egui::Id::unique("toasts")).order(egui::Order::Tooltip).anchor(egui::Align2::CENTER_TOP, [0.0, 48.0]).show(ctx, |ui| {
            let width = (self.width - 60.0).min(460.0);
            for (i, toast) in self.toasts.iter().enumerate() {
                let p = palette(ui);
                let stroke = egui::Stroke::new(1.0, if toast.error { p.warn } else { p.border });
                egui::Frame::popup(ui.style()).stroke(stroke).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
                    ui.set_width(width);
                    ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                        if quiet(ui, "✖", "Закрити").clicked() {
                            close = Some(i);
                        }
                        ui.with_layout(Layout::top_down(Align::Min), |ui| ui.add(egui::Label::new(&toast.text).wrap().selectable(true)));
                    });
                });
            }
        });
        if let Some(i) = close {
            self.toasts.remove(i);
        }
    }
}

const SHORTCUTS: &[(&str, &str)] = &[
    ("Enter", "надіслати або поставити в чергу"),
    ("Shift+Enter", "новий рядок"),
    ("Esc", "не виправляти повідомлення"),
    ("⬆", "попередній запит (у порожньому полі)"),
    ("Ctrl+N", "новий чат"),
    ("Ctrl+K", "пошук чатів"),
    ("Ctrl+B", "список чатів"),
    ("Ctrl+J", "права панель"),
    ("Ctrl+,", "налаштування"),
];

fn input_id() -> egui::Id {
    egui::Id::unique("kerno-input")
}

const GROUPS: [&str; 4] = ["Закріплені", "Остання доба", "Цей тиждень", "Раніше"];

fn group_of(chat: &Chat) -> usize {
    const DAY: u64 = 24 * 3600;
    if chat.pinned {
        return 0;
    }
    match now().saturating_sub(chat.touched()) {
        0..DAY => 1,
        age if age < 7 * DAY => 2,
        _ => 3,
    }
}

/// Колонка розмови посередині вікна.
fn column(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    let full = ui.available_width();
    // Праворуч лишається місце для смуги прокрутки.
    let width = (full - 8.0).min(COLUMN);
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.add_space(((full - width) / 2.0).floor());
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.set_width(width);
            add(ui);
        });
    });
}

fn menu<'a>(label: impl Into<RichText>) -> MenuButton<'a> {
    MenuButton::from_button(egui::Button::new(label.into()).frame_when_inactive(false))
}

fn chat_row(ui: &mut egui::Ui, chat: &Chat, selected: bool) -> egui::Response {
    let p = palette(ui);
    let (mark, color, state) = match chat.state() {
        ChatState::Working => ("•", p.accent, "працює"),
        ChatState::NeedsYou => ("•", p.warn, "чекає вашого дозволу"),
        ChatState::Unread => ("•", p.ok, "нова відповідь"),
        ChatState::Idle => ("", p.muted, ""),
    };
    let mut tip = chat.title.clone();
    if !state.is_empty() {
        tip.push_str(&format!("\n{state}"));
    }
    if !chat.workspace.is_empty() {
        tip.push_str(&format!("\nПроєкт: {}", project_name(&chat.workspace)));
    }
    let title = if mark.is_empty() { RichText::new(&chat.title) } else { RichText::new(&chat.title).strong() };
    ui.with_layout(Layout::top_down_justified(Align::Min), |ui| {
        let mut button = egui::Button::selectable(selected, title).truncate().min_size(egui::vec2(0.0, 28.0));
        if !mark.is_empty() {
            button = button.right_text(RichText::new(mark).size(15.0).color(color));
        }
        ui.add(button)
    })
    .inner
    .on_hover_text(tip)
}

fn chat_menu(ui: &mut egui::Ui, chat: &Chat) -> Option<ChatAction> {
    let mut chosen = None;
    let mut item = |ui: &mut egui::Ui, label: RichText, action| {
        if ui.button(label).clicked() {
            chosen = Some(action);
            ui.close();
        }
    };
    item(ui, "Перейменувати".into(), ChatAction::Rename);
    item(ui, if chat.pinned { "Відкріпити" } else { "Закріпити вгорі" }.into(), ChatAction::Pin);
    item(ui, "Копіювати весь чат".into(), ChatAction::Copy);
    ui.separator();
    item(ui, "Завершити сесію".into(), ChatAction::EndSession);
    let err = palette(ui).err;
    item(ui, RichText::new("Видалити…").color(err), ChatAction::Delete);
    chosen
}

/// Початковий екран чату з прикладами запитів.
fn welcome(ui: &mut egui::Ui, chat: &Chat) -> Option<String> {
    let mut chosen = None;
    let examples: &[&str] = if chat.workspace.is_empty() {
        &["Що ти пам'ятаєш про мене?", "Нагадай завтра о 9:00 про ", "Скільки буде 17% від 2350?"]
    } else {
        &["Поясни структуру проєкту", "Запусти тести й виправ помилки", "/tree"]
    };
    ui.add_space((ui.ctx().content_rect().height() * 0.18).min(140.0));
    ui.vertical_centered(|ui| {
        ui.label(RichText::new("Чим допомогти?").heading().strong());
        if chat.workspace.is_empty() {
            ui.label(RichText::new("Щоб працювати з кодом або документами, виберіть чи створіть проєкт або додайте файл під полем вводу").weak());
        }
        ui.add_space(8.0);
        for text in examples {
            if ui.button(*text).clicked() {
                chosen = Some(text.to_string());
            }
        }
    });
    chosen
}

/// Повертає true, коли повідомлення хочуть виправити.
fn user_message(ui: &mut egui::Ui, text: &str, editable: bool) -> bool {
    let p = palette(ui);
    let max = ui.available_width() * 0.8 - 24.0;
    let font = egui::TextStyle::Body.resolve(ui.style());
    let width = ui.painter().layout(text.to_owned(), font, p.strong, max).size().x;
    let width = width.min(max).ceil() + 1.0;
    let mut edit = false;
    ui.horizontal_top(|ui| {
        let button = 28.0;
        ui.add_space((ui.available_width() - width - 24.0 - button - ui.spacing().item_spacing.x * 2.0).max(0.0));
        ui.add_enabled_ui(editable, |ui| {
            let label = RichText::new("✏").color(p.muted);
            edit = ui.add_sized([button, button], egui::Button::new(label).frame_when_inactive(false)).on_hover_text("Виправити повідомлення").clicked();
        });
        egui::Frame::new().fill(p.user).corner_radius(12.0).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
            ui.set_max_width(width);
            ui.add(egui::Label::new(RichText::new(text).color(p.strong)).wrap().selectable(true));
        });
    });
    edit
}

fn bot_message(ui: &mut egui::Ui, b: &mut Bot, idx: usize, busy: bool, last: bool) -> Option<Action> {
    let p = palette(ui);
    let running = b.running();
    let mut action = None;
    if running {
        ui.horizontal(|ui| {
            working(ui);
            ui.label(RichText::new(duration(b.elapsed())).weak());
            if !b.speed.is_empty() {
                ui.label(RichText::new(&b.speed).weak());
            }
            let status = match (b.stopping, b.live_status.is_empty()) {
                (true, _) => "Зупиняю…",
                (_, false) => b.live_status.lines().next().unwrap_or(""),
                _ if b.text.is_empty() => "Готується відповідь…",
                _ => "",
            };
            ui.add(egui::Label::new(status).truncate()).on_hover_text(b.live_status.as_str());
        });
    }
    if !b.plan.is_empty() {
        plan(ui, &b.plan, running);
    }
    if !b.steps.is_empty() {
        steps(ui, b, running);
    }
    if b.error {
        ui.add(egui::Label::new(RichText::new(b.text.as_str()).color(p.err)).wrap().selectable(true));
    } else {
        rich_text(ui, &b.text, idx);
        for note in &b.notes {
            ui.add(egui::Label::new(RichText::new(format!("✓ {note}")).small().weak()).wrap().selectable(true));
        }
        for warning in &b.warnings {
            ui.add(egui::Label::new(RichText::new(format!("⚠ {warning}")).color(p.warn)).wrap().selectable(true));
        }
    }
    if running {
        return None;
    }
    if b.undone {
        ui.label(RichText::new("Зміни скасовано: файли такі, як були до завдання").color(p.muted));
    }
    if let Some((run_id, what)) = &b.confirm {
        egui::Frame::new().fill(p.side).stroke(egui::Stroke::new(1.0, p.warn)).corner_radius(10.0).inner_margin(12).show(ui, |ui| {
            ui.label(RichText::new("Дозволити агенту цю дію?").strong());
            egui::ScrollArea::vertical().id_salt("confirmation").max_height(320.0).show(ui, |ui| {
                ui.add(egui::Label::new(diff(ui, what)).wrap().selectable(true));
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.add(egui::Button::new(RichText::new("Дозволити").strong()).fill(p.user)).clicked() {
                    action = Some(Action::Confirm(run_id.clone(), true));
                }
                if ui.button("Відхилити").clicked() {
                    action = Some(Action::Confirm(run_id.clone(), false));
                }
            });
        });
    }
    ui.horizontal_wrapped(|ui| {
        if let Some(run_id) = &b.resume {
            let button = egui::Button::new(RichText::new("Продовжити").strong()).fill(p.user);
            if ui.add_enabled(!busy, button).on_hover_text("Продовжити з останнього кроку").clicked() {
                action = Some(Action::Resume(run_id.clone()));
            }
        }
        if let (Some((run_id, files)), None) = (&b.undo, &b.confirm) {
            let button = ui.add_enabled(!busy, egui::Button::new("Скасувати зміни"));
            if button.on_hover_text(format!("Повернути файли до стану перед завданням:\n{}", files.join("\n"))).clicked() {
                action = Some(Action::Undo(run_id.clone(), files.clone()));
            }
        }
        if b.error && ui.add_enabled(!busy, egui::Button::new("Повторити")).on_hover_text("Надіслати той самий запит ще раз").clicked() {
            action = Some(Action::Retry);
        }
        if !b.error && !b.text.is_empty() && quiet(ui, RichText::new("Копіювати").small(), "Копіювати відповідь").clicked() {
            ui.ctx().copy_text(b.text.clone());
        }
        // Агент міг уже щось змінити, тож заново виконується лише звичайна відповідь.
        if last && b.plain && b.turn_id.is_some() && quiet(ui, RichText::new("Відповісти інакше").small(), "Написати іншу відповідь замість цієї").clicked() {
            action = Some(Action::Again);
        }
        if let Some(turn) = &b.turn_id {
            for (rating, icon, tip) in [(1, "👍", "Добра відповідь: використати для донавчання"), (-1, "👎", "Погана відповідь: не вчитися на ній")] {
                if ui.add(egui::Button::selectable(b.rating == rating, icon)).on_hover_text(tip).clicked() {
                    action = Some(Action::Feedback(turn.clone(), Feedback::Rating(rating)));
                }
            }
            if b.fix_saved {
                ui.label(RichText::new("Виправлення збережено").small().weak());
            } else if quiet(ui, RichText::new("Виправити").small(), "Написати, як мала б звучати відповідь").clicked() {
                b.fix_open = !b.fix_open;
                b.fix_focus = b.fix_open;
            }
        }
        if !b.diag.is_empty() && quiet(ui, RichText::new("Подробиці").small(), "Модель, джерела й технічні дані").clicked() {
            b.details = !b.details;
        }
        // Відповіді зі старих версій часу не мають.
        if !b.speed.is_empty() {
            let tip = format!("Швидкість, з якою модель писала. Час містить і читання запиту.\nУсього минуло: {}", duration(b.took));
            ui.label(RichText::new(&b.speed).small().weak()).on_hover_text(tip);
        } else if b.took > 0 {
            ui.label(RichText::new(duration(b.took)).small().weak());
        }
    });
    if let (true, false, Some(turn)) = (b.fix_open, b.fix_saved, &b.turn_id) {
        let field = ui.add(egui::TextEdit::multiline(&mut b.fix_text).hint_text("Як мала б звучати відповідь…").desired_rows(2).desired_width(f32::INFINITY));
        if std::mem::take(&mut b.fix_focus) {
            field.request_focus();
        }
        if ui.add_enabled(!b.fix_text.trim().is_empty(), egui::Button::new("Зберегти виправлення")).clicked() {
            action = Some(Action::Feedback(turn.clone(), Feedback::Correction(b.fix_text.trim().to_string())));
        }
    }
    if b.details {
        for line in &b.diag {
            ui.add(egui::Label::new(RichText::new(line).small().weak()).wrap().selectable(true));
        }
    }
    action
}

fn plan(ui: &mut egui::Ui, items: &[(String, bool)], running: bool) {
    let p = palette(ui);
    let done = items.iter().filter(|(_, done)| *done).count();
    ui.label(RichText::new(format!("План: виконано {done} з {}", items.len())).color(p.muted));
    for (i, (text, finished)) in items.iter().enumerate() {
        let line = RichText::new(format!("{}. {text}", i + 1)).small();
        let line = match (finished, running && i == done) {
            (true, _) => line.color(p.ok),
            (false, true) => line.strong(),
            (false, false) => line.color(p.muted),
        };
        ui.add(egui::Label::new(line).wrap());
    }
}

/// Кроки агента: по одному рядку на крок, подробиці за кліком.
fn steps(ui: &mut egui::Ui, b: &Bot, running: bool) {
    let p = palette(ui);
    let count = b.steps.iter().filter(|s| !Step::parse(s).answer).count();
    if count == 0 {
        return;
    }
    // Поки агент працює, кроки видно; після відповіді список згортається.
    let header = RichText::new(format!("Кроки агента: {count}")).color(p.muted);
    let open = running || b.confirm.is_some();
    egui::CollapsingHeader::new(header).id_salt(("steps", open)).default_open(open).show(ui, |ui| {
        for line in &b.steps {
            let step = Step::parse(line);
            if step.answer {
                continue;
            }
            let title = RichText::new(step.title()).small().color(if step.failed { p.warn } else { p.text });
            egui::CollapsingHeader::new(title).id_salt(step.number).wrap_mode(egui::TextWrapMode::Truncate).show(ui, |ui| {
                let log = step.number.parse().ok().and_then(|n: u64| b.step_logs.iter().find(|(s, _)| *s == n)).map(|(_, log)| log.as_str());
                if step.thought.lines().count() > 1 || step.thought.chars().count() > 80 {
                    ui.add(egui::Label::new(RichText::new(step.thought).small()).wrap().selectable(true));
                }
                ui.add(egui::Label::new(RichText::new(step.call).small().monospace().color(p.muted)).wrap().selectable(true));
                egui::ScrollArea::vertical().id_salt("log").max_height(260.0).show(ui, |ui| {
                    ui.add(egui::Label::new(diff(ui, log.unwrap_or(step.result))).wrap().selectable(true));
                });
            });
        }
    });
}

/// Запитання перед незворотною дією: Some(true) — виконати, Some(false) — скасувати.
fn question(ui: &mut egui::Ui, title: &str, text: &str, yes: &str) -> Option<bool> {
    let mut answer = None;
    ui.add(egui::Label::new(RichText::new(title).strong()).wrap());
    ui.add(egui::Label::new(text).wrap());
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        if ui.button("Скасувати").clicked() {
            answer = Some(false);
        }
        if ui.button(RichText::new(yes).color(palette(ui).err)).clicked() {
            answer = Some(true);
        }
    });
    answer
}

fn chat_as_text(chat: &Chat) -> String {
    let mut s = format!("# {}\n\n", chat.title);
    for m in &chat.log {
        match m {
            Msg::User(ask) => s.push_str(&format!("**Ви:** {}\n\n", ask.shown())),
            Msg::Bot(b) if !b.pending => s.push_str(&format!("**Kerno:** {}\n\n", b.text)),
            Msg::Sys(t) => s.push_str(&format!("_{t}_\n\n")),
            _ => {}
        }
    }
    s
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

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(ctx: &egui::Context, width: f32, add: impl FnMut(&mut egui::Ui)) {
        let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 800.0))), ..Default::default() };
        ctx.run_ui(input, add).textures_delta.clear();
    }

    #[test]
    fn long_messages_and_code_stay_inside_the_window() {
        let ctx = egui::Context::default();
        let long = format!("{}\n\n```bash\n{}\n```", "long-command".repeat(200), "arg".repeat(800));
        for width in [280.0, 600.0, 1400.0] {
            let mut right = 0.0;
            frame(&ctx, width, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    column(ui, |ui| {
                        user_message(ui, &long, true);
                        let mut b = Bot { text: long.clone(), steps: vec![format!("1. 💭 {long}\n   🔧 run {{}}\n   → {long}")], ..Default::default() };
                        bot_message(ui, &mut b, 0, false, true);
                        right = ui.min_rect().right();
                        assert!(ui.min_rect().width() <= COLUMN + 1.0);
                    });
                });
            });
            assert!(right <= width, "width {width}: content reaches {right}");
        }
    }

    /// Шрифти egui містять не всі символи: відсутній показується прямокутником.
    #[test]
    fn icons_exist_in_bundled_fonts() {
        let ctx = egui::Context::default();
        frame(&ctx, 300.0, |_| {});
        let font = egui::FontId::proportional(14.0);
        let missing: Vec<_> = ["☰", "…", "⚙", "✖", "■", "⏷", "🛠", "📁", "📎", "✏", "👍", "👎", "•", "⬆", "·"]
            .into_iter()
            .filter(|icon| !ctx.fonts_mut(|f| f.has_glyphs(&font, icon)))
            .collect();
        assert!(missing.is_empty(), "немає символів {missing:?}");
    }
}
