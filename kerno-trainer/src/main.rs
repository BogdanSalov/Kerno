//! Kerno Навчання — окреме легке вікно, щоб навчити власну гібридну модель Kerno без командного рядка.
//!
//!   cargo build --release --features train --bin kerno-train
//!   cargo run --release -p kerno-trainer
//!   kerno-trainer --work ~/kerno-навчання ~/тексти/   (тексти й теки з командного рядка додаються до кроку 1)
//!
//! Кроки: тексти → розмір моделі → навчання з графіком → діалоги (SFT) → перевірка → у Kerno.
//! Саме навчання робить kerno-train (поруч із програмою, у PATH або в змінній KERNO_TRAIN):
//! вікно лише запускає його, показує хід і зупиняє зі збереженням чекпойнта.

mod plan;
mod progress;
mod runner;
// Ті самі кольори й віджети, що й у kerno-gui; частина з них тут не потрібна.
#[allow(dead_code)]
#[path = "../../kerno-gui/src/theme.rs"]
mod theme;

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

use eframe::egui;
use egui::RichText;
use plan::{Hyper, Stage, Work};
use progress::History;
use runner::{Out, Running, Task};
use serde::{Deserialize, Serialize};
use theme::palette;

const SETTINGS_KEY: &str = "kerno-trainer-settings";
const TITLE: &str = "Kerno — навчання моделі";
const LOG_LINES: usize = 3000;

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
enum Page {
    Data,
    Size,
    Train,
    Dialogs,
    Try,
    Install,
}

const PAGES: &[(Page, &str)] = &[
    (Page::Data, "1. Тексти"),
    (Page::Size, "2. Розмір моделі"),
    (Page::Train, "3. Навчання"),
    (Page::Dialogs, "4. Діалоги"),
    (Page::Try, "5. Перевірка"),
    (Page::Install, "6. У Kerno"),
];

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    work: PathBuf,
    sources: Vec<PathBuf>,
    vocab: u64,
    size: String,
    pre: Hyper,
    sft: Hyper,
    dialogs: Option<PathBuf>,
    dialogs_val: Option<PathBuf>,
    models_dir: Option<PathBuf>,
    model_name: String,
    dark: bool,
    page: Page,
    prompt: String,
    chat: bool,
    temperature: f32,
}

impl Default for Settings {
    fn default() -> Self {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
        Settings {
            work: home.join("kerno-навчання"),
            sources: Vec::new(),
            vocab: 8000,
            size: "small".into(),
            pre: Hyper::pretrain(),
            sft: Hyper::sft(),
            dialogs: None,
            dialogs_val: None,
            models_dir: plan::guess_models_dir(),
            model_name: "моя-модель".into(),
            dark: true,
            page: Page::Data,
            prompt: "Жив собі".into(),
            chat: false,
            temperature: 0.8,
        }
    }
}

/// Розмір моделі з kerno-train presets.
#[derive(Deserialize, Clone)]
struct Preset {
    preset: String,
    params: u64,
    active: u64,
    config: serde_json::Value,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Prepare,
    Train(Stage),
    Sample,
}

struct Job {
    run: Running,
    kind: Kind,
    label: String,
    stopping: bool,
    started: Instant,
}

enum Pick {
    Sources(Vec<PathBuf>),
    Work(PathBuf),
    Dialogs(PathBuf),
    DialogsVal(PathBuf),
    Models(PathBuf),
}

struct App {
    s: Settings,
    exe: Option<PathBuf>,
    presets: Vec<Preset>,
    presets_vocab: u64,
    job: Option<Job>,
    log: Vec<String>,
    hist: [History; 2],
    /// (успіх, текст) під заголовком сторінки.
    notice: Option<(bool, String)>,
    sample: String,
    picks: (Sender<Pick>, Receiver<Pick>),
    mem: Option<(u64, u64)>,
    mem_at: Instant,
    show_log: bool,
}

fn hidx(s: Stage) -> usize {
    match s {
        Stage::Pretrain => 0,
        Stage::Sft => 1,
    }
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, cli: Cli) -> Self {
        let mut s: Settings = cc.storage.and_then(|st| eframe::get_value(st, SETTINGS_KEY)).unwrap_or_default();
        if let Some(w) = cli.work {
            s.work = w;
        }
        if s.models_dir.is_none() {
            s.models_dir = plan::guess_models_dir();
        }
        for f in cli.sources {
            if !s.sources.contains(&f) {
                s.sources.push(f);
            }
        }
        theme::setup(&cc.egui_ctx);
        theme::apply(&cc.egui_ctx, s.dark);
        let mut app = App {
            exe: runner::find_trainer(),
            presets: Vec::new(),
            presets_vocab: 0,
            job: None,
            log: Vec::new(),
            hist: Default::default(),
            notice: None,
            sample: String::new(),
            picks: channel(),
            mem: plan::system_memory(),
            mem_at: Instant::now(),
            show_log: false,
            s,
        };
        app.reload();
        app
    }

    fn work(&self) -> Work {
        Work::new(&self.s.work)
    }

    /// Перечитати історію з робочої теки (після зміни теки чи на старті).
    fn reload(&mut self) {
        let w = self.work();
        self.hist = [History::load(&w.stage(Stage::Pretrain)), History::load(&w.stage(Stage::Sft))];
        if let Some(p) = w.config_preset() {
            self.s.size = p;
        }
    }

    fn load_presets(&mut self) {
        if self.presets_vocab == self.s.vocab {
            return;
        }
        self.presets_vocab = self.s.vocab;
        let Some(exe) = &self.exe else { return };
        let out = std::process::Command::new(exe).args(["presets", "--vocab", &self.s.vocab.to_string()]).output();
        self.presets = out.ok().and_then(|o| serde_json::from_slice(&o.stdout).ok()).unwrap_or_default();
    }

    fn preset(&self, name: &str) -> Option<&Preset> {
        self.presets.iter().find(|p| p.preset == name)
    }

    fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn start(&mut self, ctx: &egui::Context, kind: Kind, tasks: Vec<Task>) {
        let Some(exe) = self.exe.clone() else { return };
        let _ = std::fs::create_dir_all(&self.s.work);
        let stop_dir = match kind {
            Kind::Train(s) => Some(self.work().stage(s)),
            _ => None,
        };
        let label = tasks.first().map(|t| t.label.clone()).unwrap_or_default();
        let c = ctx.clone();
        self.log.push(format!("── {label}"));
        let run = Running::start(exe, tasks, stop_dir, move || c.request_repaint());
        self.notice = None;
        if kind == Kind::Sample {
            self.sample.clear();
        }
        self.job = Some(Job { run, kind, label, stopping: false, started: Instant::now() });
    }

    fn poll(&mut self) {
        let Some(job) = &mut self.job else { return };
        let kind = job.kind;
        let mut finished = None;
        let mut lines = Vec::new();
        while let Ok(o) = job.run.rx.try_recv() {
            match o {
                Out::Started(l) => {
                    job.label = l.clone();
                    lines.push(format!("── {l}"));
                }
                Out::Stdout(l) => {
                    if kind == Kind::Sample {
                        if !self.sample.is_empty() {
                            self.sample.push('\n');
                        }
                        self.sample.push_str(&l);
                    }
                    lines.push(l);
                }
                Out::Stderr(l) => match (progress::parse(&l), kind) {
                    (Some(v), Kind::Train(s)) => {
                        let dir = Work::new(&self.s.work).stage(s);
                        if v["event"] == "start" && v["step"] == 0 {
                            progress::clear(&dir);
                            self.hist[hidx(s)] = History::default();
                        }
                        progress::append(&dir, &v);
                        self.hist[hidx(s)].apply(&v);
                    }
                    (Some(_), _) => {}
                    (None, _) => lines.push(l),
                },
                Out::Finished(r) => finished = Some(r),
            }
        }
        self.log.extend(lines);
        let extra = self.log.len().saturating_sub(LOG_LINES);
        self.log.drain(..extra);
        if let Some(r) = finished {
            let job = self.job.take().unwrap();
            self.notice = Some(match (r, job.kind) {
                (Ok(()), Kind::Prepare) => (true, self.log.iter().rev().find_map(|l| corpus_summary(l)).unwrap_or_else(|| "Корпус готовий.".into())),
                (Ok(()), Kind::Train(s)) if job.stopping => (true, format!("Зупинено на кроці {}. Чекпойнт збережено, можна продовжити.", self.hist[hidx(s)].step)),
                (Ok(()), Kind::Train(_)) => (true, "Навчання завершено. Перевірте модель на кроці «Перевірка».".into()),
                (Ok(()), Kind::Sample) => return,
                (Err(e), _) => (false, format!("{e}. Подробиці в журналі внизу.")),
            });
        }
    }

    fn pick(&self, ctx: &egui::Context, what: fn(Vec<PathBuf>) -> Option<Pick>, folder: bool, many: bool, title: &str) {
        let tx = self.picks.0.clone();
        let c = ctx.clone();
        let d = rfd::AsyncFileDialog::new().set_title(title);
        std::thread::spawn(move || {
            let paths: Vec<PathBuf> = pollster::block_on(async {
                match (folder, many) {
                    (true, true) => d.pick_folders().await.unwrap_or_default().iter().map(|f| f.path().to_owned()).collect(),
                    (true, false) => d.pick_folder().await.map(|f| vec![f.path().to_owned()]).unwrap_or_default(),
                    (false, true) => d.pick_files().await.unwrap_or_default().iter().map(|f| f.path().to_owned()).collect(),
                    (false, false) => d.pick_file().await.map(|f| vec![f.path().to_owned()]).unwrap_or_default(),
                }
            });
            if !paths.is_empty() {
                if let Some(p) = what(paths) {
                    let _ = tx.send(p);
                    c.request_repaint();
                }
            }
        });
    }

    fn take_picks(&mut self) {
        while let Ok(p) = self.picks.1.try_recv() {
            match p {
                Pick::Sources(v) => {
                    for f in v {
                        if !self.s.sources.contains(&f) {
                            self.s.sources.push(f);
                        }
                    }
                }
                Pick::Work(d) => {
                    self.s.work = d;
                    self.reload();
                }
                Pick::Dialogs(f) => self.s.dialogs = Some(f),
                Pick::DialogsVal(f) => self.s.dialogs_val = Some(f),
                Pick::Models(d) => self.s.models_dir = Some(d),
            }
        }
    }

    fn page_done(&self, page: Page) -> bool {
        let w = self.work();
        match page {
            Page::Data => w.has_data(),
            Page::Size => w.config().is_file(),
            Page::Train => w.has_model(Stage::Pretrain),
            Page::Dialogs => w.has_model(Stage::Sft),
            Page::Try => false,
            Page::Install => {
                self.s.models_dir.as_ref().is_some_and(|d| d.join(plan::model_name(&self.s.model_name)).join("model.safetensors").is_file())
            }
        }
    }

    // ─── вікно ───

    fn show(&mut self, ui: &mut egui::Ui) {
        let p = palette(ui);
        let side = egui::Frame::new().fill(p.side).inner_margin(12);
        egui::Panel::left("steps").resizable(false).exact_size(210.0).frame(side).show(ui, |ui| self.steps(ui));
        egui::Panel::bottom("status").frame(egui::Frame::new().fill(p.side).inner_margin(egui::Margin::symmetric(12, 6))).show(ui, |ui| self.status(ui));
        egui::CentralPanel::default().frame(egui::Frame::new().fill(p.bg).inner_margin(egui::Margin::symmetric(20, 14))).show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.set_max_width(760.0);
                if self.exe.is_none() {
                    self.no_trainer(ui);
                    return;
                }
                if let Some((ok, text)) = &self.notice {
                    let c = if *ok { p.ok } else { p.err };
                    egui::Frame::new().fill(p.card).corner_radius(8).inner_margin(10).show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            theme::dot(ui, c);
                            ui.label(text.as_str());
                        });
                    });
                    ui.add_space(8.0);
                }
                match self.s.page {
                    Page::Data => self.page_data(ui),
                    Page::Size => self.page_size(ui),
                    Page::Train => self.page_train(ui, Stage::Pretrain),
                    Page::Dialogs => self.page_dialogs(ui),
                    Page::Try => self.page_try(ui),
                    Page::Install => self.page_install(ui),
                }
            });
        });
    }

    fn steps(&mut self, ui: &mut egui::Ui) {
        let p = palette(ui);
        ui.label(RichText::new("Kerno · навчання").strong().size(17.0).color(p.strong));
        ui.add_space(10.0);
        for (page, name) in PAGES {
            let done = self.page_done(*page);
            let sel = self.s.page == *page;
            let text = RichText::new(format!("      {name}")).color(if sel { p.strong } else if done { p.text } else { p.muted });
            let b = egui::Button::selectable(sel, text).min_size(egui::vec2(ui.available_width(), 30.0));
            let r = ui.with_layout(egui::Layout::top_down_justified(egui::Align::Min), |ui| ui.add(b)).inner;
            // Позначка кроку: зелена точка — зроблено, коло — ще ні.
            let c = r.rect.left_center() + egui::vec2(16.0, 0.0);
            if done {
                ui.painter().circle_filled(c, 4.5, p.ok);
            } else {
                ui.painter().circle_stroke(c, 4.0, egui::Stroke::new(1.2, p.muted));
            }
            if r.clicked() {
                self.s.page = *page;
                self.notice = None;
            }
        }
        ui.add_space(14.0);
        ui.label(RichText::new("Робоча тека").small().weak());
        ui.add(egui::Label::new(RichText::new(self.s.work.to_string_lossy()).small()).truncate()).on_hover_text(self.s.work.to_string_lossy());
        if ui.add_enabled(!self.busy(), egui::Button::new("Змінити…")).clicked() {
            self.pick(ui.ctx(), |v| v.into_iter().next().map(Pick::Work), true, false, "Робоча тека навчання");
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            if theme::quiet(ui, if self.s.dark { "☀ Світла тема" } else { "☾ Темна тема" }, "Тема вікна").clicked() {
                self.s.dark = !self.s.dark;
                theme::apply(ui.ctx(), self.s.dark);
            }
            if let Some((total, avail)) = self.mem {
                let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
                ui.label(RichText::new(format!("ОЗП {} (вільно {}) · {cpus} потоків", progress::bytes(total), progress::bytes(avail))).small().weak());
            }
        });
    }

    fn status(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            match &self.job {
                Some(j) => {
                    theme::working(ui);
                    let t = if j.stopping { "Зберігаю чекпойнт і зупиняю…".to_string() } else { format!("{} · {}", j.label, progress::duration(j.started.elapsed().as_secs_f64())) };
                    ui.label(t);
                }
                None => {
                    ui.label(RichText::new("Нічого не виконується").weak());
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let t = if self.show_log { "Сховати журнал" } else { "Журнал" };
                if theme::quiet(ui, t, "Повний вивід kerno-train").clicked() {
                    self.show_log = !self.show_log;
                }
            });
        });
        if self.show_log {
            let p = palette(ui);
            egui::Frame::new().fill(p.code).corner_radius(6).inner_margin(8).show(ui, |ui| {
                egui::ScrollArea::vertical().max_height(220.0).auto_shrink([false, true]).stick_to_bottom(true).show(ui, |ui| {
                    for l in &self.log {
                        ui.label(RichText::new(l).monospace().small());
                    }
                });
            });
        }
    }

    fn no_trainer(&self, ui: &mut egui::Ui) {
        h1(ui, "Не знайдено kerno-train");
        ui.label("Саме навчання робить програма kerno-train. Зберіть її в теці репозиторію Kerno, і це вікно знайде її поруч із собою:");
        code(ui, "cargo build --release --features train --bin kerno-train\ncargo run --release -p kerno-trainer");
        ui.label("Або вкажіть шлях до неї у змінній KERNO_TRAIN.");
    }

    fn page_data(&mut self, ui: &mut egui::Ui) {
        let p = palette(ui);
        h1(ui, "Тексти, на яких модель вчитиметься");
        ui.label("Модель вчиться передбачати наступне слово, тож пише тим стилем і про те, що прочитала. Підійдуть книжки, статті, Вікіпедія: файли .txt і .md (документи розділяйте порожнім рядком) або .jsonl з полем \"text\".");
        ui.label(RichText::new("Для малої моделі варто мати від 50 МБ тексту, краще кілька сотень.").weak());
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.add_enabled_ui(!self.busy(), |ui| {
                if ui.button("Додати файли…").clicked() {
                    self.pick(ui.ctx(), |v| Some(Pick::Sources(v)), false, true, "Тексти для навчання");
                }
                if ui.button("Додати теку…").clicked() {
                    self.pick(ui.ctx(), |v| Some(Pick::Sources(v)), true, true, "Теки з текстами");
                }
            });
        });
        let files = plan::corpus_files(&self.s.sources);
        let mut remove = None;
        for (i, src) in self.s.sources.iter().enumerate() {
            ui.horizontal(|ui| {
                if theme::quiet(ui, "×", "Прибрати").clicked() {
                    remove = Some(i);
                }
                ui.add(egui::Label::new(src.to_string_lossy()).truncate());
            });
        }
        if let Some(i) = remove {
            self.s.sources.remove(i);
        }
        if !self.s.sources.is_empty() {
            let size = plan::total_size(&files);
            let c = if size < 5_000_000 { p.warn } else { p.muted };
            ui.label(RichText::new(format!("Файлів: {}, разом {}", files.len(), progress::bytes(size))).color(c));
            if size < 5_000_000 {
                ui.label(RichText::new("Цього мало: модель лише завчить ці тексти напам'ять. Для перевірки, що все працює, вистачить.").small().color(p.warn));
            }
        }
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label("Розмір словника");
            ui.add(egui::Slider::new(&mut self.s.vocab, 1000..=32000).step_by(1000.0));
        })
        .response
        .on_hover_text("Скільки частин слів знає токенізатор. Для малої моделі 8000 оптимально: більший словник займає більшу частку її параметрів.");
        ui.add_space(10.0);
        let can = !self.busy() && !files.is_empty();
        let again = self.work().has_data();
        if ui.add_enabled(can, egui::Button::new(RichText::new(if again { "Підготувати заново" } else { "Підготувати" }).strong())).clicked() {
            let tasks = self.work().prepare(&files, self.s.vocab);
            self.start(ui.ctx(), Kind::Prepare, tasks);
        }
        if again {
            ui.label(RichText::new("Корпус уже підготовлено. Якщо підготувати заново з іншим словником, стару модель доведеться вчити з нуля.").small().weak());
        }
    }

    fn page_size(&mut self, ui: &mut egui::Ui) {
        let p = palette(ui);
        self.load_presets();
        h1(ui, "Розмір моделі");
        ui.label("Більша модель розумніша, але вчиться довше й потребує більше пам'яті. Модель Kerno гібридна: більшість шарів SSM (пам'ять сталого розміру), кожен кілька шарів — увага, а в кожному шарі кілька «експертів», з яких на слово працюють лише 1–2.");
        ui.add_space(8.0);
        let locked = self.work().config().is_file() && self.work().saved(Stage::Pretrain).is_some();
        let total = self.mem.map(|m| m.0);
        for (name, title, about) in plan::SIZES {
            let Some(pr) = self.preset(name).cloned() else { continue };
            let need = plan::train_memory(&pr.config, pr.params, &self.s.pre);
            let fits = total.is_none_or(|t| need < t * 8 / 10);
            let sel = self.s.size == *name;
            egui::Frame::new().fill(if sel { p.hover } else { p.card }).corner_radius(8).inner_margin(10).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add_enabled_ui(!locked && !self.busy(), |ui| {
                    if ui.radio(sel, RichText::new(*title).strong()).clicked() {
                        self.s.size = name.to_string();
                    }
                });
                ui.label(*about);
                let line = format!(
                    "{} параметрів, з них на слово працює {} · пам'ять на навчання ≈ {} · файл моделі {}",
                    progress::count(pr.params),
                    progress::count(pr.active),
                    progress::bytes(need),
                    progress::bytes(pr.params * 4)
                );
                ui.label(RichText::new(line).small().color(if fits { p.muted } else { p.warn }));
                if !fits {
                    ui.label(RichText::new("Не вміститься в оперативну пам'ять цього комп'ютера.").small().color(p.warn));
                }
            });
            ui.add_space(4.0);
        }
        if self.presets.is_empty() {
            ui.label(RichText::new("Не вдалося отримати розміри від kerno-train.").color(p.warn));
        }
        if locked {
            ui.label(RichText::new(format!("Навчання вже почато з розміром «{}». Щоб змінити розмір, почніть навчання з нуля на кроці 3.", plan::size_title(&self.s.size))).small().weak());
        }
        ui.add_space(8.0);
        if ui.button(RichText::new("Далі: навчання").strong()).clicked() {
            self.s.page = Page::Train;
        }
    }

    fn hyper_ui(ui: &mut egui::Ui, h: &mut Hyper, enabled: bool, id: &str) {
        ui.add_enabled_ui(enabled, |ui| {
            egui::Grid::new(id).num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Кроків").on_hover_text("Скільки разів модель підправить ваги. Більше — краще, але довше.");
                ui.add(egui::DragValue::new(&mut h.steps).range(10..=1_000_000).speed(50));
                ui.end_row();
                ui.label("Прикладів за крок").on_hover_text("batch: більше — стабільніше навчання, але більше пам'яті.");
                ui.add(egui::DragValue::new(&mut h.batch).range(1..=256));
                ui.end_row();
                ui.label("Довжина прикладу, токенів").on_hover_text("seq_len: скільки тексту модель бачить за раз.");
                ui.add(egui::DragValue::new(&mut h.seq_len).range(16..=4096).speed(8));
                ui.end_row();
                ui.label("Швидкість навчання").on_hover_text("learning rate: якщо втрати стрибають або стають NaN, зменште.");
                ui.add(egui::DragValue::new(&mut h.lr).range(1e-6..=1e-1).speed(1e-5).custom_formatter(|v, _| format!("{v:.0e}")).custom_parser(|s| s.trim().parse().ok()));
                ui.end_row();
                ui.label("Розігрів, кроків").on_hover_text("warmup: спершу швидкість навчання росте від нуля.");
                ui.add(egui::DragValue::new(&mut h.warmup).range(0..=100_000));
                ui.end_row();
            });
        });
    }

    fn page_train(&mut self, ui: &mut egui::Ui, stage: Stage) {
        let p = palette(ui);
        self.load_presets();
        let w = self.work();
        match stage {
            Stage::Pretrain => {
                h1(ui, "Навчання на текстах");
                ui.label(format!("Модель «{}» вчиться передбачати наступний токен. Графік показує втрати: що нижче, то краще модель знає мову. Зупинити можна будь-коли, і навчання продовжиться з того самого місця.", plan::size_title(&self.s.size)));
            }
            Stage::Sft => {}
        }
        ui.add_space(8.0);
        let running = self.job.as_ref().is_some_and(|j| j.kind == Kind::Train(stage));
        let saved = w.saved(stage);
        let ready = match stage {
            Stage::Pretrain => w.has_data(),
            Stage::Sft => w.has_model(Stage::Pretrain) && self.s.dialogs.is_some(),
        };
        let mut h = match stage {
            Stage::Pretrain => self.s.pre.clone(),
            Stage::Sft => self.s.sft.clone(),
        };
        egui::CollapsingHeader::new("Параметри навчання").default_open(saved.is_none()).show(ui, |ui| {
            Self::hyper_ui(ui, &mut h, !self.busy(), &format!("hyper-{stage:?}"));
            if let Some(pr) = self.preset(&self.s.size) {
                let need = plan::train_memory(&pr.config, pr.params, &h);
                ui.label(RichText::new(format!("Пам'ять на навчання ≈ {}", progress::bytes(need))).small().weak());
            }
        });
        match stage {
            Stage::Pretrain => self.s.pre = h.clone(),
            Stage::Sft => self.s.sft = h.clone(),
        }
        ui.add_space(6.0);

        let hist = self.hist[hidx(stage)].clone();
        ui.horizontal(|ui| {
            if running {
                let stopping = self.job.as_ref().is_some_and(|j| j.stopping);
                if ui.add_enabled(!stopping, egui::Button::new(RichText::new("■ Зупинити").strong())).on_hover_text("Зберегти чекпойнт і зупинитися").clicked() {
                    if let Some(j) = &mut self.job {
                        j.stopping = j.run.stop();
                    }
                }
                return;
            }
            ui.add_enabled_ui(!self.busy() && ready, |ui| {
                let resumable = saved.as_ref().is_some_and(|s| s.step < h.steps);
                if resumable {
                    let s = saved.as_ref().unwrap().step;
                    if ui.button(RichText::new(format!("▶ Продовжити з кроку {s}")).strong()).clicked() {
                        self.start_train(ui.ctx(), stage, true);
                    }
                }
                let fresh = if saved.is_some() { "Почати з нуля" } else { "▶ Почати навчання" };
                let b = if saved.is_some() { egui::Button::new(fresh) } else { egui::Button::new(RichText::new(fresh).strong()) };
                if ui.add(b).on_hover_text(if saved.is_some() { "Попередні ваги цього етапу буде перезаписано" } else { "" }).clicked() {
                    self.start_train(ui.ctx(), stage, false);
                }
            });
        });
        if !ready && !running {
            let why = match stage {
                Stage::Pretrain => "Спершу підготуйте тексти на кроці 1.",
                Stage::Sft if !w.has_model(Stage::Pretrain) => "Спершу навчіть модель на текстах (крок 3).",
                Stage::Sft => "Виберіть файл діалогів вище.",
            };
            ui.label(RichText::new(why).color(p.warn));
        }
        ui.add_space(8.0);

        // Підсумок і графік.
        if hist.steps > 0 || saved.is_some() {
            let step = if hist.steps > 0 { hist.step } else { saved.as_ref().map_or(0, |s| s.step) };
            let steps = if hist.steps > 0 { hist.steps } else { h.steps };
            let frac = step as f32 / steps.max(1) as f32;
            ui.add(egui::ProgressBar::new(frac).text(format!("крок {step} з {steps}")));
            ui.horizontal_wrapped(|ui| {
                // Назва й значення одним написом, щоб рядок переносився між показниками, а не всередині.
                let mut stat = |k: &str, v: String| {
                    let mut job = egui::text::LayoutJob::default();
                    let style = ui.style().clone();
                    RichText::new(format!("{k}  ")).small().weak().append_to(&mut job, &style, egui::FontSelection::Default, egui::Align::Center);
                    RichText::new(v).strong().append_to(&mut job, &style, egui::FontSelection::Default, egui::Align::Center);
                    ui.add(egui::Label::new(job).wrap_mode(egui::TextWrapMode::Extend));
                    ui.add_space(10.0);
                };
                if let Some(l) = hist.last_train() {
                    stat("втрати", format!("{l:.3}"));
                }
                if let Some(v) = hist.best_val().or(saved.as_ref().and_then(|s| s.best_val)) {
                    stat("найкраща перевірка", format!("{v:.3} (perplexity {:.0})", v.exp()));
                }
                if running {
                    if let Some(t) = hist.tok_s {
                        stat("швидкість", format!("{t:.0} токенів/с"));
                    }
                    if let Some(e) = hist.eta_secs(h.tokens_per_step()) {
                        stat("лишилось", format!("≈ {}", progress::duration(e)));
                    }
                }
                if let Some(n) = hist.params {
                    stat("параметрів", progress::count(n));
                }
            });
            chart(ui, &hist);
            let hint = if overfitting(&hist) {
                "Перевірочні втрати ростуть, хоч навчальні падають: модель завчає тексти напам'ять. Більше кроків не допоможе, потрібно більше текстів."
            } else {
                loss_hint(hist.best_val().or(hist.last_train()))
            };
            ui.label(RichText::new(hint).small().weak());
        }
    }

    fn start_train(&mut self, ctx: &egui::Context, stage: Stage, resume: bool) {
        let w = self.work();
        let tasks = match stage {
            Stage::Pretrain => w.pretrain(&self.s.size, &self.s.pre, resume),
            Stage::Sft => {
                let Some(d) = self.s.dialogs.clone() else { return };
                w.sft(&d, self.s.dialogs_val.as_deref(), &self.s.sft, resume)
            }
        };
        if !resume {
            progress::clear(&w.stage(stage));
            self.hist[hidx(stage)] = History::default();
        }
        self.start(ctx, Kind::Train(stage), tasks);
    }

    fn page_dialogs(&mut self, ui: &mut egui::Ui) {
        let p = palette(ui);
        h1(ui, "Діалоги: навчити вести розмову");
        ui.label("Після текстів модель уміє продовжувати текст, але не відповідати. Тут вона вчиться на прикладах «питання — відповідь» і бачить факти з пам'яті Kerno. Файл .jsonl, по діалогу в рядку:");
        code(ui, r#"{"messages":[{"role":"user","content":"Як мене звати?"},{"role":"assistant","content":"Вас звати Богдан."}],"memory":["Мене звати Богдан"]}"#);
        ui.label(RichText::new("Потрібні сотні й тисячі діалогів. Їх можна написати самому або згенерувати більшою моделлю (наприклад, MamayLM у Kerno).").weak());
        ui.add_space(6.0);
        let busy = self.busy();
        ui.horizontal(|ui| {
            ui.add_enabled_ui(!busy, |ui| {
                if ui.button("Вибрати діалоги…").clicked() {
                    self.pick(ui.ctx(), |v| v.into_iter().next().map(Pick::Dialogs), false, false, "Діалоги (.jsonl)");
                }
                if ui.button("Перевірочні…").on_hover_text("Необов'язково: окремий файл, на якому міряти якість").clicked() {
                    self.pick(ui.ctx(), |v| v.into_iter().next().map(Pick::DialogsVal), false, false, "Перевірочні діалоги (.jsonl)");
                }
                if ui.button("Створити зразок").on_hover_text("Файл із чотирма прикладами, щоб було з чого почати").clicked() {
                    match self.work().write_example_dialogs() {
                        Ok(f) => {
                            self.notice = Some((true, format!("Зразок записано: {}. Допишіть свої діалоги в тому ж форматі.", f.display())));
                            self.s.dialogs = Some(f);
                        }
                        Err(e) => self.notice = Some((false, e.to_string())),
                    }
                }
            });
        });
        for (name, f) in [("Діалоги", &self.s.dialogs), ("Перевірочні", &self.s.dialogs_val)] {
            if let Some(f) = f {
                let (c, t) = match plan::check_dialogs(f) {
                    Ok(n) => (p.muted, format!("{n} діалогів")),
                    Err(e) => (p.err, e),
                };
                ui.horizontal(|ui| {
                    ui.label(RichText::new(name).small().weak());
                    ui.add(egui::Label::new(f.to_string_lossy()).truncate());
                });
                ui.label(RichText::new(t).small().color(c));
            }
        }
        if self.s.dialogs_val.is_some() && ui.add_enabled(!busy, egui::Button::new("Без перевірочних")).clicked() {
            self.s.dialogs_val = None;
        }
        self.page_train(ui, Stage::Sft);
    }

    fn page_try(&mut self, ui: &mut egui::Ui) {
        let p = palette(ui);
        let w = self.work();
        h1(ui, "Перевірка");
        let stages: Vec<Stage> = [Stage::Sft, Stage::Pretrain].into_iter().filter(|s| w.has_model(*s)).collect();
        if stages.is_empty() {
            ui.label(RichText::new("Ще немає навченої моделі. Почніть навчання на кроці 3: найкращий стан зберігається під час навчання, тож перевіряти можна, не чекаючи кінця.").color(p.warn));
            return;
        }
        let stage = if self.s.chat && stages.contains(&Stage::Sft) { Stage::Sft } else { stages[stages.len() - 1] };
        ui.horizontal(|ui| {
            ui.radio_value(&mut self.s.chat, false, "Продовжити текст");
            ui.add_enabled_ui(w.has_model(Stage::Sft), |ui| {
                ui.radio_value(&mut self.s.chat, true, "Відповісти як у чаті").on_disabled_hover_text("Потрібне навчання на діалогах (крок 4)");
            });
        });
        if !w.has_model(Stage::Sft) {
            self.s.chat = false;
        }
        ui.add(egui::TextEdit::multiline(&mut self.s.prompt).desired_rows(3).desired_width(f32::INFINITY).hint_text("Початок тексту або питання"));
        ui.horizontal(|ui| {
            ui.label("Творчість").on_hover_text("temperature: 0 — завжди найімовірніше слово, 1+ — сміливіше й хаотичніше");
            ui.add(egui::Slider::new(&mut self.s.temperature, 0.0..=1.5).step_by(0.05));
        });
        let running = self.job.as_ref().is_some_and(|j| j.kind == Kind::Sample);
        if ui.add_enabled(!self.busy() && !self.s.prompt.trim().is_empty(), egui::Button::new(RichText::new(if self.sample.is_empty() { "Згенерувати" } else { "Ще раз" }).strong())).clicked() {
            let t = w.sample(stage, &self.s.prompt, self.s.chat, self.s.temperature);
            self.start(ui.ctx(), Kind::Sample, vec![t]);
        }
        let from = if stage == Stage::Sft { "після діалогів" } else { "після текстів" };
        ui.label(RichText::new(format!("Модель {from}: найкращий стан на перевірці або останній збережений.")).small().weak());
        if running {
            theme::working(ui);
        } else if !self.sample.is_empty() {
            egui::Frame::new().fill(p.card).corner_radius(8).inner_margin(12).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(&self.sample).color(p.strong));
            });
        }
    }

    fn page_install(&mut self, ui: &mut egui::Ui) {
        let p = palette(ui);
        let w = self.work();
        h1(ui, "Підключити до Kerno");
        ui.label("Модель копіюється в теку моделей Kerno й з'являється у виборі моделей у чаті (kerno-gui, вебчат, телефон). Сервер помітить її без перезапуску.");
        ui.add_space(6.0);
        let stage = if w.has_model(Stage::Sft) { Stage::Sft } else { Stage::Pretrain };
        if !w.has_model(stage) {
            ui.label(RichText::new("Ще немає навченої моделі.").color(p.warn));
            return;
        }
        ui.label(RichText::new(if stage == Stage::Sft { "Буде скопійовано модель після діалогів." } else { "Буде скопійовано модель після текстів: вона продовжує текст, але ще не вміє відповідати в чаті." }).weak());
        ui.horizontal(|ui| {
            ui.label("Тека моделей");
            let t = self.s.models_dir.as_ref().map_or("не вибрано".into(), |d| d.to_string_lossy().into_owned());
            ui.add(egui::Label::new(RichText::new(t).monospace()).truncate());
            if ui.button("Вибрати…").clicked() {
                self.pick(ui.ctx(), |v| v.into_iter().next().map(Pick::Models), true, false, "Тека models у Kerno");
            }
        });
        ui.horizontal(|ui| {
            ui.label("Назва моделі");
            ui.add(egui::TextEdit::singleline(&mut self.s.model_name).desired_width(240.0));
        });
        let Some(dir) = self.s.models_dir.clone() else {
            ui.label(RichText::new("Виберіть теку models поруч із сервером Kerno (models_dir у kerno.toml).").small().color(p.warn));
            return;
        };
        let name = plan::model_name(&self.s.model_name);
        let exists = dir.join(&name).join("model.safetensors").is_file();
        if ui.add_enabled(!name.is_empty() && !self.busy(), egui::Button::new(RichText::new(if exists { "Оновити модель у Kerno" } else { "Скопіювати в Kerno" }).strong())).clicked() {
            self.notice = Some(match plan::install(&w.best(stage), &dir, &name) {
                Ok(d) => (true, format!("Готово: {}. Виберіть «{name}» у списку моделей Kerno.", d.display())),
                Err(e) => (false, e),
            });
        }
    }
}

fn h1(ui: &mut egui::Ui, t: &str) {
    let p = palette(ui);
    ui.label(RichText::new(t).size(20.0).strong().color(p.strong));
    ui.add_space(4.0);
}

fn code(ui: &mut egui::Ui, t: &str) {
    let p = palette(ui);
    egui::Frame::new().fill(p.code).corner_radius(6).inner_margin(8).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.add(egui::Label::new(RichText::new(t).monospace().small()).wrap());
    });
}

/// «документів: 12, токенів train: 6540, val: 130 → …» від kerno-train prepare → коротко для людини.
fn corpus_summary(line: &str) -> Option<String> {
    let num = |key: &str| -> Option<u64> { line.split(key).nth(1)?.trim_start().split(|c: char| !c.is_ascii_digit()).next()?.parse().ok() };
    let (docs, train) = (num("документів:")?, num("токенів train:")?);
    let val = num("val:").unwrap_or(0);
    Some(format!("Корпус готовий: {docs} документів, {} токенів на навчання і {} на перевірку.", progress::count(train), progress::count(val)))
}

/// Модель завчає: остання перевірка помітно гірша за найкращу.
fn overfitting(h: &History) -> bool {
    match (h.val.last(), h.best_val()) {
        (Some(&(_, last)), Some(best)) => h.val.len() >= 4 && last > best + 0.15,
        _ => false,
    }
}

/// Що означають втрати: CE у натах на токен.
fn loss_hint(loss: Option<f32>) -> &'static str {
    match loss {
        None => "",
        Some(l) if l > 7.5 => "Поки що модель вгадує майже навмання.",
        Some(l) if l > 5.5 => "Модель вивчила часті слова й склади, текст ще безладний.",
        Some(l) if l > 4.0 => "З'являються справжні слова й короткі словосполучення.",
        Some(l) if l > 3.0 => "Модель пише граматично схожі речення.",
        Some(_) => "Низькі втрати. Якщо перевірочні значно вищі за навчальні, модель завчила тексти напам'ять: потрібно більше текстів.",
    }
}

/// Графік втрат: навчальні (лінія) і перевірочні (точки).
fn chart(ui: &mut egui::Ui, h: &History) {
    let p = palette(ui);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 220.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 8.0, p.card);
    if h.train.len() < 2 && h.val.is_empty() {
        painter.text(rect.center(), egui::Align2::CENTER_CENTER, "Графік з'явиться після перших кроків", egui::FontId::proportional(13.0), p.muted);
        return;
    }
    let plot = rect.shrink2(egui::vec2(12.0, 12.0)).with_min_x(rect.left() + 48.0).with_max_y(rect.bottom() - 26.0);
    let pts = h.train.iter().chain(&h.val);
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for (_, l) in pts.clone() {
        lo = lo.min(*l);
        hi = hi.max(*l);
    }
    // Перші кроки (втрати ~ln(vocab)) інакше стискають решту графіка.
    let robust_hi = {
        let mut v: Vec<f32> = h.train.iter().map(|p| p.1).collect();
        v.sort_by(f32::total_cmp);
        v.get(v.len() * 97 / 100).copied().unwrap_or(hi)
    };
    hi = hi.min(robust_hi.max(lo + 0.1) + 0.3);
    if hi - lo < 0.1 {
        hi = lo + 0.1;
    }
    let max_x = h.steps.max(pts.map(|p| p.0).max().unwrap_or(1)).max(1) as f32;
    let to = |s: u64, l: f32| egui::pos2(plot.left() + plot.width() * s as f32 / max_x, plot.bottom() - plot.height() * ((l.min(hi) - lo) / (hi - lo)));
    let font = egui::FontId::proportional(11.0);
    for i in 0..=4 {
        let v = lo + (hi - lo) * i as f32 / 4.0;
        let y = to(0, v).y;
        painter.line_segment([egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)], egui::Stroke::new(1.0, p.border));
        painter.text(egui::pos2(plot.left() - 6.0, y), egui::Align2::RIGHT_CENTER, format!("{v:.2}"), font.clone(), p.muted);
    }
    painter.text(egui::pos2(plot.left(), rect.bottom() - 8.0), egui::Align2::LEFT_BOTTOM, "0", font.clone(), p.muted);
    painter.text(egui::pos2(plot.right(), rect.bottom() - 8.0), egui::Align2::RIGHT_BOTTOM, format!("{} кроків", max_x as u64), font.clone(), p.muted);
    // Згладжена лінія: ковзне середнє, щоб шум окремих кроків не ховав тенденцію.
    let k = (h.train.len() / 60).max(1);
    let line: Vec<egui::Pos2> = h
        .train
        .iter()
        .enumerate()
        .map(|(i, &(s, _))| {
            let from = i.saturating_sub(k);
            let avg = h.train[from..=i].iter().map(|p| p.1).sum::<f32>() / (i - from + 1) as f32;
            to(s, avg)
        })
        .collect();
    painter.add(egui::Shape::line(line, egui::Stroke::new(2.0, p.accent)));
    for &(s, l) in &h.val {
        painter.circle_filled(to(s, l), 3.5, p.ok);
    }
    let legend = egui::pos2(plot.right() - 4.0, plot.top() + 2.0);
    let r = painter.text(legend, egui::Align2::RIGHT_TOP, "перевірочні", font.clone(), p.muted);
    painter.circle_filled(egui::pos2(r.left() - 8.0, r.center().y), 3.5, p.ok);
    let r = painter.text(egui::pos2(r.left() - 20.0, legend.y), egui::Align2::RIGHT_TOP, "навчальні", font, p.muted);
    painter.line_segment([egui::pos2(r.left() - 20.0, r.center().y), egui::pos2(r.left() - 6.0, r.center().y)], egui::Stroke::new(2.0, p.accent));
}

impl eframe::App for App {
    fn logic(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.take_picks();
        self.poll();
        if self.mem_at.elapsed() > Duration::from_secs(5) {
            self.mem = plan::system_memory();
            self.mem_at = Instant::now();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.show(ui);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, SETTINGS_KEY, &self.s);
    }

    /// Вікно закрили під час навчання: дати kerno-train зберегти чекпойнт.
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let Some(job) = self.job.take() else { return };
        if job.run.stop() {
            let until = Instant::now() + Duration::from_secs(30);
            while Instant::now() < until {
                match job.run.rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(Out::Finished(_)) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                    _ => {}
                }
            }
        }
        job.run.kill();
    }
}

fn window_icon() -> egui::IconData {
    eframe::icon_data::from_png_bytes(include_bytes!("../../assets/icon/kerno-256.png")).expect("вбудована іконка — коректний PNG")
}

#[derive(Default, Debug, PartialEq)]
struct Cli {
    work: Option<PathBuf>,
    sources: Vec<PathBuf>,
}

fn parse_cli(args: impl Iterator<Item = String>) -> Cli {
    let mut cli = Cli::default();
    let mut args = args.peekable();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--work" => cli.work = args.next().map(PathBuf::from),
            "-h" | "--help" => {
                println!("kerno-trainer [--work ТЕКА] [ТЕКСТИ або ТЕКИ…]");
                std::process::exit(0);
            }
            _ => {
                let p = PathBuf::from(&a);
                cli.sources.push(p.canonicalize().unwrap_or(p));
            }
        }
    }
    cli
}

fn main() -> eframe::Result {
    let cli = parse_cli(std::env::args().skip(1));
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(TITLE)
            .with_app_id("kerno-trainer")
            .with_icon(window_icon())
            .with_inner_size([1000.0, 720.0])
            .with_min_inner_size([640.0, 480.0]),
        ..Default::default()
    };
    eframe::run_native("kerno-trainer", options, Box::new(move |cc| Ok(Box::new(App::new(cc, cli)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_work_dir_and_sources() {
        let cli = parse_cli(["--work", "/w", "/нема/a.txt"].iter().map(|s| s.to_string()));
        assert_eq!(cli.work, Some(PathBuf::from("/w")));
        assert_eq!(cli.sources, vec![PathBuf::from("/нема/a.txt")]);
    }

    #[test]
    fn window_icon_decodes() {
        assert_eq!(window_icon().width, 256);
    }

    #[test]
    fn corpus_line_is_summarised() {
        let l = "документів: 2275, токенів train: 65402, val: 1310 → /a/train.bin, /a/val.bin";
        assert_eq!(corpus_summary(l).unwrap(), "Корпус готовий: 2275 документів, 65 тис токенів на навчання і 1310 на перевірку.");
        assert!(corpus_summary("[pretrain] крок 1").is_none());
    }

    #[test]
    fn overfitting_is_noticed() {
        let mut h = History { val: vec![(1, 8.0), (2, 7.0), (3, 6.9), (4, 7.0)], ..Default::default() };
        assert!(!overfitting(&h));
        h.val.push((5, 7.2));
        assert!(overfitting(&h));
    }

    #[test]
    fn loss_hints_cover_range() {
        assert_eq!(loss_hint(None), "");
        assert!(loss_hint(Some(9.0)).contains("навмання"));
        assert!(loss_hint(Some(3.5)).contains("речення"));
    }

    #[test]
    fn settings_from_older_versions_load() {
        let s: Settings = serde_json::from_str(r#"{"vocab":4000}"#).unwrap();
        assert_eq!(s.vocab, 4000);
        assert_eq!(s.size, "small");
    }
}
