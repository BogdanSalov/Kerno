//! Файли, додані в Kerno: вибір у системному вікні, перетягування, список і видалення.
//!
//! Файл копіюється на комп'ютер із сервером і доступний у всіх чатах користувача.

use std::path::{Path, PathBuf};

use eframe::egui;
use egui::{Align, Layout, RichText};
use serde_json::Value;

use crate::api::{self, Client, Event};
use crate::text::human_size;
use crate::theme::{palette, quiet, working};
use crate::{App, Dialog};

/// Стільки приймає сервер. Перевіряємо одразу, щоб не читати й не надсилати даремно.
const MAX_FILE: u64 = 50 * 1024 * 1024;
/// Стільки фото сервер приймає в одному повідомленні.
const MAX_PHOTOS: usize = 4;

fn is_photo(name: &str) -> bool {
    let ending = Path::new(name).extension().unwrap_or_default().to_string_lossy().to_lowercase();
    ["jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff"].contains(&ending.as_str())
}

#[derive(Default)]
pub struct Files {
    /// Відповідь /api/files (None — сервер старий або недоступний).
    list: Option<Value>,
    /// Системне вікно вибору вже відкрите.
    choosing: bool,
    /// Скільки файлів ще надсилається.
    sending: usize,
}

fn upload(client: &Client, user: &str, path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.is_dir() {
        return Err("це тека, а не файл. Теку відкрийте через меню «Проєкт» під полем вводу".into());
    }
    if meta.len() > MAX_FILE {
        return Err(format!("файл більший за {}", human_size(MAX_FILE as f64)));
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let saved = client.upload(user, &name, &bytes)?;
    Ok(saved["name"].as_str().unwrap_or(&name).to_string())
}

impl App {
    pub fn refresh_files(&self, ctx: &egui::Context) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::Files(c.files(&u)));
    }

    fn choose_files(&mut self, ctx: &egui::Context) {
        self.files.choosing = true;
        let dialog = rfd::AsyncFileDialog::new().set_title("Додати файли в Kerno").pick_files();
        api::spawn(&self.tx, ctx, move || {
            let chosen = pollster::block_on(dialog).unwrap_or_default();
            Event::FilesChosen(chosen.iter().map(|f| f.path().to_owned()).collect())
        });
    }

    pub fn send_files(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        self.files.sending += paths.len();
        let (c, u, tx, repaint) = (self.client.clone(), self.user(), self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            for path in paths {
                let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                let res = upload(&c, &u, &path);
                let _ = tx.send(Event::FileSent { name, res });
                repaint.request_repaint();
            }
        });
    }

    pub fn remove_file(&self, ctx: &egui::Context, name: String) {
        let (c, u) = (self.client.clone(), self.user());
        api::spawn(&self.tx, ctx, move || Event::FileRemoved(c.remove_file(&u, &name)));
    }

    pub fn files_event(&mut self, ctx: &egui::Context, event: Event) {
        match event {
            Event::Files(res) => self.files.list = res.ok(),
            Event::FilesChosen(paths) => {
                self.files.choosing = false;
                self.focus_input = true;
                self.send_files(ctx, paths);
            }
            Event::FileSent { name, res } => {
                self.files.sending = self.files.sending.saturating_sub(1);
                match res {
                    Ok(name) if is_photo(&name) => {
                        // Чат, із якого додавали, міг уже закритися: фото йде у відкритий.
                        let photos = &mut self.cur().photos;
                        if photos.len() < MAX_PHOTOS {
                            photos.push(name);
                        } else {
                            self.notify(format!("Фото «{name}» збережено, але в одному повідомленні може бути до {MAX_PHOTOS} фото."));
                        }
                    }
                    Ok(name) => self.notify(format!("Додано файл «{name}». Запитайте про нього, назвавши файл.")),
                    Err(e) => self.alert(format!("Не вдалося додати «{name}»: {e}")),
                }
                self.refresh_files(ctx);
            }
            Event::FileRemoved(res) => {
                if let Err(e) = res {
                    self.alert(format!("Файл не прибрано: {e}"));
                }
                self.refresh_files(ctx);
            }
            _ => {}
        }
    }

    /// Файли, які перетягнули у вікно.
    pub fn dropped_files(&mut self, ctx: &egui::Context) {
        let (paths, hovering) = ctx.input(|i| {
            (i.raw.dropped_files.iter().map(|f| f.path().to_owned()).collect(), !i.raw.hovered_files.is_empty())
        });
        self.send_files(ctx, paths);
        if hovering {
            egui::Area::new(egui::Id::unique("drop")).order(egui::Order::Tooltip).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
                egui::Frame::popup(ui.style()).inner_margin(24).show(ui, |ui| ui.label(RichText::new("Відпустіть, щоб додати файли").heading()));
            });
        }
    }

    /// Кнопка під полем вводу.
    pub fn attach_button(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let button = egui::Button::new("📎 Файл").frame_when_inactive(false);
        if ui.add_enabled(!self.files.choosing, button).on_hover_text("Додати файли, щоб запитати про них. Можна й перетягнути у вікно").clicked() {
            self.choose_files(&ctx);
        }
        if self.files.sending > 0 {
            working(ui);
            ui.label(RichText::new(format!("Надсилається файлів: {}", self.files.sending)).weak());
        }
    }

    pub fn files_tab(&mut self, ui: &mut egui::Ui) {
        ui.add(egui::Label::new(RichText::new("Доступні в усіх чатах. Запитайте про файл, назвавши його").small().weak()).wrap());
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| self.attach_button(ui));
        ui.separator();
        let list = self.files.list.as_ref().and_then(|l| l["files"].as_array()).filter(|l| !l.is_empty());
        let Some(list) = list else {
            ui.label(RichText::new("Файлів ще немає").weak());
            return;
        };
        let mut remove = None;
        for file in list {
            let name = file["name"].as_str().unwrap_or_default();
            ui.horizontal(|ui| ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if quiet(ui, RichText::new("✖").color(palette(ui).muted), "Прибрати файл із Kerno").clicked() {
                    remove = Some(name.to_string());
                }
                ui.label(RichText::new(human_size(file["size"].as_f64().unwrap_or(0.0).max(1024.0))).small().weak());
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| ui.add(egui::Label::new(name).truncate()).on_hover_text(name));
            }));
        }
        if let Some(name) = remove {
            self.drawer = None;
            self.dialog = Some(Dialog::RemoveFile(name));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_http::{read_request, reply};

    #[test]
    fn a_file_is_sent_as_is_with_its_name() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let request = read_request(&mut stream);
            reply(&mut stream, r#"{"name":"a b (2).bin"}"#);
            request
        });
        let dir = std::env::temp_dir().join(format!("kerno-gui-files-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a b.bin"), [0, 159, 255]).unwrap();
        let client = Client::new(&format!("http://{address}"), 5);
        assert_eq!(upload(&client, "u", &dir.join("a b.bin")).unwrap(), "a b (2).bin");
        let (first, body) = server.join().unwrap();
        assert!(first.starts_with("POST /api/files?user_id=u&name=a%20b.bin "), "{first}");
        assert_eq!(body, [0, 159, 255]);
        assert!(upload(&client, "u", &dir).unwrap_err().contains("тека"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
