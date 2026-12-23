//! Керування сервером з іншого пристрою: стан, журнал, перезапуск, оновлення, налаштування, резервні копії.
//!
//! Маршрути `/api/admin/*` доступні програмам на комп'ютері із сервером і пристроям-адміністраторам
//! (`Device::is_admin`), однаково через локальну мережу та інтернет.
//!
//! Перезапуск — це `exec`: той самий процес починає спочатку, тож він працює і в службі systemd, і під start.sh.

mod backup;
mod logs;
mod stats;
mod trial;

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::extract::{Path as UrlPath, Query, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::AsyncBufReadExt;
use tokio::sync::Notify;

use crate::access::{Device, Origin};
use crate::{AppError, ModelsState};
use backup::Places;
pub use logs::Logs;
use trial::{Start, Trial};

const MAX_BACKUP: u64 = 4 << 30;
/// Скільки чекати, доки завершаться відповіді й завдання, перед перезапуском.
const STOP_WAIT: Duration = Duration::from_secs(20);

pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Те, що живе від початку процесу, ще до завантаження моделі.
pub struct Boot {
    /// Шлях до програми: після оновлення за ним уже нова версія.
    exe: PathBuf,
    settings: PathBuf,
    dir: PathBuf,
    logs: Logs,
    trial: Trial,
    /// Зміни, зроблені здалеку, чекають, доки адміністратор під'єднається знову.
    remote_trial: AtomicBool,
    notices: Mutex<Vec<String>>,
}

impl Boot {
    pub fn new(settings: &Path, dir: &Path, logs: Logs) -> Result<Self> {
        Ok(Self {
            exe: std::env::current_exe()?,
            settings: settings.to_path_buf(),
            dir: dir.to_path_buf(),
            logs,
            trial: Trial::new(dir),
            remote_trial: AtomicBool::new(false),
            notices: Mutex::default(),
        })
    }

    /// Чи можна запускатися. false — щойно скасовано невдалі зміни, процес треба почати заново.
    pub fn start(&self) -> Result<bool> {
        let start = self.trial.start()?;
        self.remote_trial.store(start == Start::Trying { remote: true }, Ordering::SeqCst);
        Ok(start != Start::RolledBack)
    }

    /// Сервер не запустився. true — причиною могли бути зміни, їх скасовано.
    pub fn failed(&self, error: &anyhow::Error) -> bool {
        self.trial.roll_back(&format!("{error:#}")).unwrap_or_else(|e| {
            tracing::error!("не вдалося скасувати зміни: {e:#}");
            false
        })
    }

    fn notice(&self, text: String) {
        tracing::warn!("{text}");
        self.notices.lock().unwrap_or_else(|e| e.into_inner()).push(text);
    }

    /// Застосовує резервну копію, яку прийняв попередній запуск. Викликати до створення рушія.
    pub fn restore(&self, dirs: Vec<(&'static str, PathBuf)>) -> Places {
        let places = Places { dirs, settings: self.settings.clone(), pending: self.dir.join("restore.zip") };
        match backup::restore(&places) {
            Ok(Some(old)) => self.notice(format!("Дані відновлено з резервної копії. Попередні лежать у {}.", old.display())),
            Ok(None) => {}
            Err(e) => self.notice(format!("Резервну копію не відновлено, дані лишилися попередні: {e:#}")),
        }
        places
    }

    /// Починає процес заново з тими самими параметрами. Повертається лише з помилкою.
    pub fn exec(&self) -> anyhow::Error {
        // Код доступу вже змінено; кожен перезапуск не має міняти його знову.
        let args: Vec<_> = std::env::args_os().skip(1).filter(|a| a != "--new-access-code").collect();
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            tracing::info!("перезапускаюся…");
            anyhow::Error::from(std::process::Command::new(&self.exe).args(args).exec()).context("не вдалося перезапуститися")
        }
        #[cfg(not(unix))]
        {
            let _ = args;
            anyhow::anyhow!("перезапуск здалеку працює лише в Linux і macOS")
        }
    }
}

#[derive(Default)]
struct Update {
    running: bool,
    /// Чим закінчилося останнє оновлення або що відбувається зараз.
    text: String,
    failed: bool,
}

pub struct Admin {
    boot: Arc<Boot>,
    places: Places,
    models: Arc<ModelsState>,
    jobs: Arc<crate::jobs::Jobs>,
    stats: stats::Stats,
    /// Коміт, з якого зібрано програму, що працює зараз.
    commit: Option<String>,
    started: Instant,
    restart: Notify,
    restarting: AtomicBool,
    update: Mutex<Update>,
    update_log: Logs,
}

impl Admin {
    pub fn new(boot: Arc<Boot>, places: Places, models: Arc<ModelsState>, jobs: Arc<crate::jobs::Jobs>) -> Arc<Self> {
        let commit = boot.exe.parent()
            .and_then(|d| std::fs::read_to_string(d.join(".source")).ok())
            .and_then(|s| s.lines().nth(1).map(|c| c.chars().take(7).collect::<String>()))
            .filter(|c| !c.is_empty());
        Arc::new(Self {
            boot, places, models, jobs, commit,
            stats: Default::default(),
            started: Instant::now(),
            restart: Notify::new(),
            restarting: AtomicBool::new(false),
            update: Mutex::default(),
            update_log: Logs::default(),
        })
    }

    /// Сервер уже приймає запити: підтверджує випробування, збирає показники, стежить за раптовими зупинками.
    pub fn run(self: &Arc<Self>) {
        let marker = self.marker();
        if let Some(text) = sudden_stop(&marker) {
            self.boot.notice(text);
        }
        if self.boot.remote_trial.load(Ordering::SeqCst) {
            tracing::info!("нові налаштування діють; чекаю, доки адміністратор під'єднається знову");
            let admin = self.clone();
            tokio::spawn(async move {
                tokio::time::sleep(trial::CONFIRM).await;
                if admin.boot.remote_trial.load(Ordering::SeqCst) {
                    match admin.boot.trial.roll_back("після них адміністратор не зміг під'єднатися") {
                        Ok(true) => admin.request_restart(),
                        Ok(false) => {}
                        Err(e) => tracing::error!("не вдалося скасувати зміни: {e:#}"),
                    }
                }
            });
        } else {
            self.boot.trial.confirm();
        }
        let admin = self.clone();
        tokio::spawn(async move { admin.stats.watch(&admin.boot.dir).await });
        tokio::spawn(async move {
            loop {
                if let Err(e) = trial::write_file(&marker, boot_id().as_bytes()) {
                    tracing::warn!("{}: {e:#}", marker.display());
                }
                tokio::time::sleep(Duration::from_secs(60)).await;
            }
        });
    }

    fn marker(&self) -> PathBuf {
        self.boot.dir.join("running")
    }

    fn request_restart(&self) {
        self.restarting.store(true, Ordering::SeqCst);
        self.restart.notify_one();
    }

    pub async fn restart_requested(&self) {
        self.restart.notified().await;
    }

    /// Закінчення HTTP-сервера, який зупиняють заради перезапуску, не може тривати вічно.
    pub async fn restart_overdue(&self) {
        while !self.restarting.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        tokio::time::sleep(STOP_WAIT).await;
    }

    /// Акуратне завершення. true — треба почати процес заново.
    pub async fn stopped(&self) -> bool {
        let deadline = Instant::now() + STOP_WAIT;
        while self.jobs.active() > 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let _ = std::fs::remove_file(self.marker());
        self.restarting.load(Ordering::SeqCst)
    }

    fn update_state(&self) -> MutexGuard<'_, Update> {
        self.update.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Відмова, якщо дія обірвала б чиюсь роботу, а адміністратор на це не погодився.
    fn free(&self, force: bool) -> Result<(), Response> {
        if self.restarting.load(Ordering::SeqCst) {
            return Err(refuse("Kerno вже перезапускається."));
        }
        if self.update_state().running {
            return Err(refuse("Триває оновлення. Дочекайтеся, доки воно закінчиться."));
        }
        match self.jobs.active() {
            0 => Ok(()),
            _ if force => Ok(()),
            n => Err((StatusCode::CONFLICT, Json(json!({ "error": "Kerno саме відповідає або виконує завдання.", "active": n }))).into_response()),
        }
    }
}

fn refuse(text: &str) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({ "error": text }))).into_response()
}

fn boot_id() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap_or_default()
}

/// Позначка роботи лишається, лише коли процес не встиг її стерти.
fn sudden_stop(marker: &Path) -> Option<String> {
    let old = std::fs::read_to_string(marker).ok()?;
    let when: chrono::DateTime<chrono::Local> = std::fs::metadata(marker).ok()?.modified().ok()?.into();
    let why = if old == boot_id() { "сервер аварійно завершився" } else { "комп'ютер вимкнувся (живлення або збій системи)" };
    Some(format!("Минулого разу Kerno зупинився раптово близько {}: {why}.", when.format("%d.%m %H:%M")))
}

pub fn router(admin: Arc<Admin>) -> Router {
    Router::new()
        .route("/api/admin/status", get(status))
        .route("/api/admin/history", get(history))
        .route("/api/admin/notices", axum::routing::delete(clear_notices))
        .route("/api/admin/log", get(log))
        .route("/api/admin/journal", get(journal))
        .route("/api/admin/update", get(update_status).post(update))
        .route("/api/admin/settings", get(settings).put(save_settings))
        .route("/api/admin/backup", get(download_backup).post(upload_backup))
        .route("/api/admin/{action}", post(power))
        .route_layer(axum::middleware::from_fn_with_state(admin.clone(), admins_only))
        .with_state(admin)
}

async fn admins_only(
    State(admin): State<Arc<Admin>>,
    Extension(device): Extension<Device>,
    Extension(origin): Extension<Origin>,
    request: Request,
    next: Next,
) -> Response {
    if !device.is_admin() {
        let error = "Керувати сервером може лише адміністратор. Позначте цей пристрій адміністратором: на комп'ютері із сервером \
                     відкрийте вебчат, «📱 Телефон», або виконайте ./kerno-tools admin.";
        return (StatusCode::FORBIDDEN, Json(json!({ "error": error }))).into_response();
    }
    if !origin.is_local() && admin.boot.remote_trial.swap(false, Ordering::SeqCst) {
        admin.boot.trial.confirm();
    }
    let mut response = next.run(request).await;
    response.headers_mut().insert(header::CACHE_CONTROL, header::HeaderValue::from_static("no-store"));
    response
}

async fn status(State(a): State<Arc<Admin>>) -> Json<Value> {
    let now = a.stats.now();
    let mut warnings = now.warnings();
    let states = warnings.len();
    warnings.extend(a.boot.trial.message());
    warnings.extend(a.boot.notices.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned());
    // Скільки з них — повідомлення про події, які можна прибрати.
    let notices = warnings.len() - states;
    let update = a.update_state();
    Json(json!({
        "name": gethostname::gethostname().to_string_lossy(),
        "version": env!("CARGO_PKG_VERSION"),
        "commit": a.commit,
        "uptime": a.started.elapsed().as_secs(),
        "service": in_service(),
        "model": a.models.active.lock().map(|m| m.clone()).unwrap_or_default(),
        "loading": a.models.loading.load(Ordering::SeqCst),
        "system": now,
        "jobs": a.jobs.list(),
        "replies": a.jobs.totals(),
        "warnings": warnings,
        "notices": notices,
        "restarting": a.restarting.load(Ordering::SeqCst),
        "update": { "running": update.running, "text": update.text, "failed": update.failed },
    }))
}

async fn history(State(a): State<Arc<Admin>>) -> Json<Value> {
    Json(json!({ "points": a.stats.history() }))
}

async fn clear_notices(State(a): State<Arc<Admin>>) -> Json<Value> {
    a.boot.trial.forget_message();
    a.boot.notices.lock().unwrap_or_else(|e| e.into_inner()).clear();
    Json(json!({ "ok": true }))
}

#[derive(Deserialize)]
struct LogQuery {
    #[serde(default)]
    since: u64,
}

async fn log(State(a): State<Arc<Admin>>, Query(q): Query<LogQuery>) -> Json<logs::Page> {
    Json(a.boot.logs.since(q.since))
}

/// Журнал служби: на відміну від `log`, містить і попередні запуски, зокрема невдалі.
async fn journal() -> Result<Json<Value>, AppError> {
    if !in_service() {
        return Err(anyhow::anyhow!("Журнал попередніх запусків веде systemd, а Kerno запущено без автозапуску (./autostart.sh).").into());
    }
    let out = output("journalctl", &["--user", "-u", "kerno", "-n", "500", "--no-pager", "-o", "short-iso"]).await?;
    Ok(Json(json!({ "lines": out.lines().collect::<Vec<_>>() })))
}

/// Чи працює сервер як служба, яку створив autostart.sh.
fn in_service() -> bool {
    std::fs::read_to_string("/proc/self/cgroup").is_ok_and(|c| c.lines().any(|l| l.ends_with("/kerno.service")))
}

/// Вивід команди або її помилка.
async fn output(program: &str, args: &[&str]) -> Result<String> {
    let run = tokio::process::Command::new(program).args(args).stdin(Stdio::null()).kill_on_drop(true).output();
    let out = tokio::time::timeout(Duration::from_secs(20), run).await.with_context(|| format!("{program} не відповідає"))?
        .with_context(|| format!("не вдалося запустити {program}"))?;
    anyhow::ensure!(out.status.success(), "{program}: {}", String::from_utf8_lossy(&out.stderr).trim());
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[derive(Default, Deserialize)]
struct Force {
    /// Перервати відповіді й завдання, які ще виконуються.
    #[serde(default)]
    force: bool,
}

/// `POST /api/admin/restart` — перезапустити Kerno, `/api/admin/reboot` — увесь комп'ютер.
async fn power(State(a): State<Arc<Admin>>, UrlPath(action): UrlPath<String>, Json(r): Json<Force>) -> Result<Response, AppError> {
    if !["restart", "reboot"].contains(&action.as_str()) {
        return Ok(StatusCode::NOT_FOUND.into_response());
    }
    if let Err(refused) = a.free(r.force) {
        return Ok(refused);
    }
    if action == "restart" {
        tracing::info!("перезапуск на вимогу адміністратора");
        a.request_restart();
        return Ok(Json(json!({ "ok": true })).into_response());
    }
    if !in_service() || !lingers() {
        return Ok(refuse("Після перезавантаження комп'ютера Kerno сам не запуститься, і ви втратите доступ. Спершу ввімкніть на сервері автозапуск: ./autostart.sh"));
    }
    tracing::warn!("перезавантаження комп'ютера на вимогу адміністратора");
    if let Err(e) = output("systemctl", &["--no-ask-password", "reboot"]).await {
        tracing::warn!("{e:#}");
        return Ok(refuse(&format!("Система не дозволила перезавантаження. Дозвольте його один раз на сервері: ./autostart.sh --headless ({e:#})")));
    }
    Ok(Json(json!({ "ok": true })).into_response())
}

/// Чи запускаються служби користувача ще до входу в систему.
fn lingers() -> bool {
    std::env::var("USER").is_ok_and(|user| Path::new("/var/lib/systemd/linger").join(user).exists())
}

// ---------- Оновлення ----------

async fn update_status(State(a): State<Arc<Admin>>, Query(q): Query<LogQuery>) -> Json<Value> {
    let page = a.update_log.since(q.since);
    let update = a.update_state();
    Json(json!({ "running": update.running, "text": update.text, "failed": update.failed, "log": page }))
}

/// Запускає update.sh, а після вдалої збірки перезапускає сервер, щойно він звільниться.
async fn update(State(a): State<Arc<Admin>>) -> Result<Response, AppError> {
    // Відповіді оновленню не заважають: збірка йде поруч.
    if let Err(refused) = a.free(true) {
        return Ok(refused);
    }
    let dir = a.boot.exe.parent().unwrap_or(Path::new(".")).to_path_buf();
    if !dir.join("update.sh").is_file() {
        return Ok(refuse("Оновлення працює лише для готового образу, зібраного через cargo dist."));
    }
    {
        let mut update = a.update_state();
        if update.running {
            return Ok(refuse("Оновлення вже триває."));
        }
        *update = Update { running: true, text: "Завантажую й збираю нову версію…".into(), failed: false };
    }
    a.update_log.clear();
    tracing::info!("оновлення на вимогу адміністратора");
    let admin = a.clone();
    tokio::spawn(async move {
        let result = admin.build(&dir).await;
        let restart = matches!(result, Ok(true));
        if restart {
            admin.update_state().text = "Нову версію зібрано. Перезапущу Kerno, щойно він звільниться…".into();
            while admin.jobs.active() > 0 {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
        let mut update = admin.update_state();
        update.running = false;
        match result {
            Ok(true) => update.text = "Перезапускаюся з новою версією…".into(),
            Ok(false) => update.text = "Встановлено останню версію.".into(),
            Err(e) => {
                tracing::warn!("оновлення не вдалося: {e:#}");
                update.text = format!("{e:#}");
                update.failed = true;
            }
        }
        drop(update);
        if restart {
            admin.request_restart();
        }
    });
    Ok(Json(json!({ "ok": true })).into_response())
}

impl Admin {
    /// true — програму замінено новою, і її випробування почнеться після перезапуску.
    async fn build(&self, dir: &Path) -> Result<bool> {
        let (trial, files) = (self.boot.trial.clone(), [self.boot.exe.clone(), dir.join(".source")]);
        let saved = tokio::task::spawn_blocking(move || trial.save("оновлення", &files, false)).await??;
        let before = file_id(&self.boot.exe);
        // nice: збірка не має сповільнювати відповіді.
        let mut child = tokio::process::Command::new("nice")
            .args(["-n", "10"]).arg(dir.join("update.sh"))
            .env("KERNO_NO_RESTART", "1")
            // Спитати пароль нема в кого.
            .env("GIT_TERMINAL_PROMPT", "0")
            .env("GIT_SSH_COMMAND", "ssh -o BatchMode=yes")
            .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .spawn().context("не вдалося запустити update.sh")?;
        // Якщо забракне пам'яті, система має зупинити збірку, а не сервер.
        if let Some(pid) = child.id() {
            let _ = std::fs::write(format!("/proc/{pid}/oom_score_adj"), "1000");
        }
        let (out, err) = (child.stdout.take().context("stdout")?, child.stderr.take().context("stderr")?);
        let (_, _, status) = tokio::join!(copy_lines(out, &self.update_log), copy_lines(err, &self.update_log), child.wait());
        let replaced = file_id(&self.boot.exe) != before;
        let built = status?.success();
        if built && !replaced {
            return Ok(false);
        }
        if replaced {
            self.boot.trial.begin(saved)?;
            // Програма, яка не запускається взагалі, не змогла б і повернути стару версію.
            if built && output(&self.boot.exe.to_string_lossy(), &["--help"]).await.is_ok() {
                return Ok(true);
            }
            self.boot.trial.roll_back(if built { "нова версія не запускається" } else { "збірка не завершилася" })?;
        }
        anyhow::bail!("Оновити не вдалося, Kerno працює, як і раніше. Причина в журналі оновлення.")
    }
}

/// Відрізняє нову збірку від старого файлу за тим самим шляхом.
fn file_id(path: &Path) -> Option<(u64, std::time::SystemTime)> {
    let meta = std::fs::metadata(path).ok()?;
    #[cfg(unix)]
    let id = std::os::unix::fs::MetadataExt::ino(&meta);
    #[cfg(not(unix))]
    let id = meta.len();
    Some((id, meta.modified().ok()?))
}

async fn copy_lines(from: impl tokio::io::AsyncRead + Unpin, log: &Logs) {
    let mut lines = tokio::io::BufReader::new(from).split(b'\n');
    while let Ok(Some(line)) = lines.next_segment().await {
        log.push(String::from_utf8_lossy(&line).trim_end());
    }
}

// ---------- Налаштування ----------

async fn settings(State(a): State<Arc<Admin>>) -> Result<Json<Value>, AppError> {
    let text = match std::fs::read_to_string(&a.boot.settings) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };
    Ok(Json(json!({ "path": a.boot.settings.display().to_string(), "text": text })))
}

#[derive(Deserialize)]
struct NewSettings {
    text: String,
    #[serde(default)]
    force: bool,
}

/// Зберігає kerno.toml і перезапускає сервер. Якщо він не запуститься або адміністратор,
/// який змінив налаштування здалеку, більше не під'єднається, повернуться попередні.
async fn save_settings(State(a): State<Arc<Admin>>, Extension(origin): Extension<Origin>, Json(r): Json<NewSettings>) -> Result<Response, AppError> {
    let file = &a.boot.settings;
    if let Err(e) = check_settings(file, &r.text) {
        return Ok(refuse(&format!("{e:#}")));
    }
    if std::fs::read_to_string(file).unwrap_or_default() == r.text {
        return Ok(Json(json!({ "ok": true, "changed": false })).into_response());
    }
    if let Err(refused) = a.free(r.force) {
        return Ok(refused);
    }
    let saved = a.boot.trial.save("зміни в налаштуваннях", std::slice::from_ref(file), !origin.is_local())?;
    // Спершу запис про випробування: обірвана посередині зміна теж має скасуватися.
    a.boot.trial.begin(saved)?;
    if let Err(e) = trial::write_file(file, r.text.as_bytes()) {
        a.boot.trial.roll_back("не вдалося записати файл")?;
        return Err(e.into());
    }
    tracing::info!("налаштування змінено, перезапуск");
    a.request_restart();
    Ok(Json(json!({ "ok": true, "changed": true })).into_response())
}

/// Читає новий текст так само, як сервер на старті. Файл лежить поруч, бо шляхи в ньому відносні.
fn check_settings(file: &Path, text: &str) -> Result<()> {
    if let Err(e) = toml::from_str::<kerno::models::Settings>(text) {
        anyhow::bail!("У налаштуваннях помилка: {e}");
    }
    let base = file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let temp = tempfile::Builder::new().prefix(".kerno-").suffix(".toml").tempfile_in(base)?;
    std::fs::write(temp.path(), text)?;
    let new = kerno::models::Settings::load(temp.path())?;
    if let Some(name) = new.chat_model() {
        let known = kerno::models::scan(new.models_dir.as_deref());
        anyhow::ensure!(known.iter().any(|m| m.name == name), "Моделі «{name}» немає в теці моделей. Є: {}.", known.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(", "));
    }
    Ok(())
}

// ---------- Резервні копії ----------

async fn download_backup(State(a): State<Arc<Admin>>) -> Result<Response, AppError> {
    let places = a.places.clone();
    let file = tokio::task::spawn_blocking(move || backup::create(&places)).await??;
    let size = file.metadata()?.len();
    let stream = futures_util::stream::unfold(tokio::fs::File::from_std(file), |mut file| async move {
        use tokio::io::AsyncReadExt;
        let mut chunk = vec![0; 64 * 1024];
        match file.read(&mut chunk).await {
            Ok(0) => None,
            Ok(n) => {
                chunk.truncate(n);
                Some((Ok(chunk), file))
            }
            Err(e) => Some((Err(e), file)),
        }
    });
    let name = format!("kerno-{}.zip", chrono::Local::now().format("%Y-%m-%d"));
    let headers = [
        (header::CONTENT_TYPE, "application/zip".to_string()),
        (header::CONTENT_LENGTH, size.to_string()),
        (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{name}\"")),
    ];
    Ok((headers, axum::body::Body::from_stream(stream)).into_response())
}

/// Приймає архів у тілі запиту й перезапускає сервер, щоб відновити з нього дані.
async fn upload_backup(State(a): State<Arc<Admin>>, Query(q): Query<Force>, request: Request) -> Result<Response, AppError> {
    if let Err(refused) = a.free(q.force) {
        return Ok(refused);
    }
    std::fs::create_dir_all(&a.boot.dir)?;
    let temp = tempfile::NamedTempFile::new_in(&a.boot.dir)?;
    let mut file = tokio::fs::File::from_std(temp.reopen()?);
    let (mut body, mut size) = (request.into_body().into_data_stream(), 0);
    while let Some(chunk) = body.next().await {
        let chunk = chunk?;
        size += chunk.len() as u64;
        if size > MAX_BACKUP {
            return Ok(refuse("Завеликий файл: резервна копія Kerno займає до 4 ГБ."));
        }
        tokio::io::AsyncWriteExt::write_all(&mut file, &chunk).await?;
    }
    tokio::io::AsyncWriteExt::flush(&mut file).await?;
    let places = a.places.clone();
    if let Err(e) = tokio::task::spawn_blocking(move || backup::accept(temp, &places)).await? {
        return Ok(refuse(&format!("Не вдалося відновити: {e:#}.")));
    }
    tracing::info!("отримано резервну копію, перезапуск");
    a.request_restart();
    Ok(Json(json!({ "ok": true })).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_settings_are_refused_before_saving() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("kerno.toml");
        std::fs::create_dir(dir.path().join("models")).unwrap();
        let error = |text| check_settings(&file, text).unwrap_err().to_string();
        check_settings(&file, "models_dir = \"models\"\n[server]\nlan = true\n").unwrap();
        assert!(error("models_dir = ").contains("помилка"));
        assert!(error("[server]\nlan = 5").contains("помилка"));
        assert!(error("models_dir = \"models\"\ndefault_model = \"немає\"").contains("немає"));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "тимчасових файлів не лишається");
    }

    #[test]
    fn sudden_stop_is_explained() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("running");
        assert_eq!(sudden_stop(&marker), None);
        std::fs::write(&marker, boot_id()).unwrap();
        assert!(sudden_stop(&marker).unwrap().contains("аварійно"));
        std::fs::write(&marker, "інше ввімкнення").unwrap();
        assert!(sudden_stop(&marker).unwrap().contains("живлення"));
    }
}
