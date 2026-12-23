//! Автозапуск SearXNG разом із сервером (`--web`).
//!
//! Сервер сам піднімає локальний SearXNG і зупиняє його на виході, тож запускати пошуковик
//! окремо не треба. Порядок такий:
//!
//! 1. Якщо за адресою `searxng_url` уже працює SearXNG із JSON-форматом, використовуємо його.
//! 2. Режим `venv` (за замовчуванням): при першому запуску в `data/searxng/` створюється Python
//!    venv, туди ставиться SearXNG з GitHub (git clone або архів), далі він запускається як
//!    дочірній процес `python -m searx.webapp`. Потрібен лише `python3` з модулем `venv`.
//! 3. Режим `docker` (запасний у `auto`): контейнер `searxng/searxng` з тим самим конфігом.
//!
//! `settings.yml` генерується автоматично: Google, Bing, DuckDuckGo, Вікіпедія, формат JSON,
//! без лімітера; секретний ключ створюється один раз і зберігається в `secret_key`.
//! Встановлення йде у фоні, тож сервер і чат доступні одразу; поки пошук не готовий,
//! у відповідях видно зрозумілий стан ([`status`]).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// Як запускати SearXNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Deserialize, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Спершу Python venv, якщо не вийшло — Docker.
    #[default]
    Auto,
    /// Лише Python venv.
    Venv,
    /// Лише Docker.
    Docker,
    /// Не запускати: SearXNG піднято окремо.
    Off,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub mode: Mode,
    /// Адреса, на якій має відповідати SearXNG (порт береться звідси).
    pub url: String,
    /// Робоча тека: venv, вихідний код, settings.yml, журнали.
    pub dir: PathBuf,
    /// Git-репозиторій SearXNG.
    pub source: String,
    /// Інтерпретатор Python для створення venv.
    pub python: String,
    pub docker_image: String,
    /// Рушії, які лишити в згенерованому settings.yml.
    pub engines: Vec<String>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            mode: Mode::Auto,
            url: "http://127.0.0.1:8888".into(),
            dir: PathBuf::from("./data/searxng"),
            source: "https://github.com/searxng/searxng".into(),
            python: "python3".into(),
            docker_image: "searxng/searxng:latest".into(),
            engines: ["google", "bing", "duckduckgo", "wikipedia"].map(String::from).to_vec(),
        }
    }
}

const CONTAINER: &str = "kerno-searxng";

/// Сервер зупиняється: довгі кроки встановлення треба обірвати.
static STOPPING: AtomicBool = AtomicBool::new(false);

static STATUS: Mutex<Option<(bool, String)>> = Mutex::new(None);

fn set_status(ready: bool, msg: impl Into<String>) {
    let msg = msg.into();
    if ready {
        tracing::info!("SearXNG: {msg}");
    } else if msg.starts_with("помилка") {
        tracing::error!("SearXNG: {msg}");
    } else {
        tracing::info!("SearXNG: {msg}");
    }
    if let Ok(mut s) = STATUS.lock() {
        *s = Some((ready, msg));
    }
}

/// Стан автозапуску для повідомлень про помилки пошуку: `None`, якщо SearXNG готовий
/// або автозапуск не використовується.
pub fn status() -> Option<String> {
    STATUS.lock().ok()?.as_ref().filter(|(ready, _)| !ready).map(|(_, m)| m.clone())
}

/// Запущений у фоні SearXNG. Зупиняється в [`Handle::stop`] або при знищенні.
pub struct Handle {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Handle {
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        STOPPING.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Запускає фоновий потік, який готує й тримає SearXNG. Повертає одразу.
pub fn start(opts: Options) -> Handle {
    let stop = Arc::new(AtomicBool::new(false));
    let s = stop.clone();
    let thread = std::thread::Builder::new()
        .name("searxng".into())
        .spawn(move || supervise(opts, s))
        .ok();
    Handle { stop, thread }
}

fn http() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(5))
        .no_proxy()
        .build()
        .expect("http client")
}

/// Що відповідає за адресою: None — нічого; Some(true) — SearXNG з JSON; Some(false) — щось інше.
fn probe(url: &url::Url) -> Option<bool> {
    let c = http();
    let mut u = url.join("search").ok()?;
    u.query_pairs_mut().append_pair("q", "kerno").append_pair("format", "json").append_pair("engines", "wikipedia");
    match c.get(u).send() {
        Ok(r) => Some(r.status().is_success() && r.json::<serde_json::Value>().map(|v| v.get("results").is_some()).unwrap_or(false)),
        Err(e) if e.is_connect() => None,
        Err(_) => Some(false),
    }
}

fn healthy(url: &url::Url) -> bool {
    url.join("healthz").ok().and_then(|u| http().get(u).send().ok()).is_some_and(|r| r.status().is_success())
}

fn supervise(opts: Options, stop: Arc<AtomicBool>) {
    let url = match url::Url::parse(&opts.url) {
        Ok(u) => u,
        Err(e) => return set_status(false, format!("помилка: неправильна адреса SearXNG {}: {e}", opts.url)),
    };
    let local = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "::1" | "[::1]"));
    match probe(&url) {
        Some(true) => return set_status(true, format!("уже працює на {}, використовую його", opts.url)),
        Some(false) => {
            return set_status(
                false,
                format!(
                    "помилка: на {} відповідає щось, що не віддає JSON. Якщо це ваш SearXNG, увімкніть у settings.yml \
                     search.formats: [html, json]; або звільніть порт чи задайте інший --searxng-url",
                    opts.url
                ),
            )
        }
        None => {}
    }
    if opts.mode == Mode::Off {
        return set_status(false, format!("помилка: SearXNG не відповідає на {}, а автозапуск вимкнено (searxng = \"off\")", opts.url));
    }
    if !local {
        return set_status(
            false,
            format!("помилка: SearXNG не відповідає на {}; автозапуск можливий лише для 127.0.0.1/localhost", opts.url),
        );
    }
    let port = url.port_or_known_default().unwrap_or(8888);
    if let Err(e) = fs::create_dir_all(&opts.dir) {
        return set_status(false, format!("помилка: не вдалося створити {}: {e}", opts.dir.display()));
    }
    let dir = fs::canonicalize(&opts.dir).unwrap_or(opts.dir.clone());

    let mut restarts = 0;
    loop {
        let mut runner = match launch(&opts, &dir, port, &url, &stop) {
            Ok(r) => r,
            Err(e) => {
                if !stop.load(Ordering::SeqCst) {
                    set_status(false, format!("помилка: {e:#}"));
                }
                return;
            }
        };
        set_status(true, format!("готовий на {} ({})", opts.url, runner.describe()));
        // Чекаємо зупинки сервера або падіння SearXNG.
        let crashed = loop {
            if stop.load(Ordering::SeqCst) {
                break false;
            }
            if let Ok(Some(st)) = runner.child.try_wait() {
                break {
                    set_status(false, format!("процес завершився ({st}); журнал: {}", runner.log.display()));
                    true
                };
            }
            std::thread::sleep(Duration::from_millis(250));
        };
        runner.shutdown();
        if !crashed {
            tracing::info!("SearXNG зупинено");
            return;
        }
        restarts += 1;
        if restarts > 3 {
            return set_status(
                false,
                format!("помилка: SearXNG падає раз за разом. Подивіться журнал {}", runner.log.display()),
            );
        }
        std::thread::sleep(Duration::from_secs(2));
    }
}

struct Runner {
    child: Child,
    docker: bool,
    log: PathBuf,
}

impl Runner {
    fn describe(&self) -> &'static str {
        if self.docker {
            "Docker"
        } else {
            "Python venv"
        }
    }

    fn shutdown(&mut self) {
        if self.docker {
            let _ = Command::new("docker").args(["stop", "-t", "3", CONTAINER]).stdout(Stdio::null()).stderr(Stdio::null()).status();
        }
        terminate(&mut self.child);
    }
}

fn terminate(child: &mut Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    #[cfg(unix)]
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
    }
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(5) {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Дочірній процес отримає SIGTERM, якщо цей потік (і сервер) раптово завершиться.
fn die_with_parent(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    unsafe {
        use std::os::unix::process::CommandExt;
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            Ok(())
        });
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

fn launch(opts: &Options, dir: &Path, port: u16, url: &url::Url, stop: &AtomicBool) -> Result<Runner> {
    match opts.mode {
        Mode::Venv => launch_venv(opts, dir, port, url, stop),
        Mode::Docker => launch_docker(opts, dir, port, url, stop),
        Mode::Auto | Mode::Off => match launch_venv(opts, dir, port, url, stop) {
            Ok(r) => Ok(r),
            Err(venv_err) if !stop.load(Ordering::SeqCst) && which("docker") => {
                tracing::warn!("SearXNG через Python не запустився ({venv_err:#}); пробую Docker");
                launch_docker(opts, dir, port, url, stop).map_err(|docker_err| {
                    anyhow::anyhow!("не вдалося запустити ні через Python ({venv_err:#}), ні через Docker ({docker_err:#})")
                })
            }
            Err(e) => Err(e),
        },
    }
}

fn which(prog: &str) -> bool {
    std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).any(|d| d.join(prog).is_file()))
        .unwrap_or(false)
}

fn secret(dir: &Path) -> Result<String> {
    let f = dir.join("secret_key");
    if let Ok(s) = fs::read_to_string(&f) {
        let s = s.trim().to_string();
        if s.len() >= 16 {
            return Ok(s);
        }
    }
    use rand::Rng;
    let mut rng = rand::rng();
    let s: String = (0..32).map(|_| format!("{:02x}", rng.random::<u8>())).collect();
    fs::write(&f, &s).with_context(|| format!("не вдалося записати {}", f.display()))?;
    Ok(s)
}

/// Конфіг SearXNG: лише потрібні рушії, JSON увімкнено, лімітер і Valkey вимкнено.
pub fn settings_yaml(engines: &[String], secret: &str, bind: &str, port: u16) -> String {
    let engines = if engines.is_empty() {
        String::new()
    } else {
        format!("  engines:\n    keep_only: [{}]\n", engines.join(", "))
    };
    format!(
        "# Згенеровано Kerno автоматично при кожному запуску; зміни тут буде перезаписано.\n\
         # Рушії задаються в kerno.toml ([web] engines) або --web-engines.\n\
         use_default_settings:\n{engines}\
         general:\n  instance_name: \"Kerno SearXNG\"\n\
         search:\n  safe_search: 0\n  formats: [html, json]\n\
         server:\n  bind_address: \"{bind}\"\n  port: {port}\n  secret_key: \"{secret}\"\n  limiter: false\n  public_instance: false\n  image_proxy: false\n\
         valkey:\n  url: false\n"
    )
}

fn tail(path: &Path, lines: usize) -> String {
    let s = fs::read_to_string(path).unwrap_or_default();
    let v: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
    v[v.len().saturating_sub(lines)..].join("\n")
}

/// Запускає команду, дописуючи вивід у журнал; помилка містить кінець журналу.
pub(crate) fn run_logged(cmd: &mut Command, log: &Path, what: &str) -> Result<()> {
    let mut f = fs::OpenOptions::new().create(true).append(true).open(log)?;
    writeln!(f, "\n$ {cmd:?}")?;
    cmd.stdin(Stdio::null()).stdout(f.try_clone()?).stderr(f);
    die_with_parent(cmd);
    let mut child = cmd.spawn().with_context(|| format!("{what}: не вдалося запустити {:?}", cmd.get_program()))?;
    // Сервер може зупинитися посеред встановлення: тоді обриваємо команду, а не чекаємо її кінця.
    let out = loop {
        if STOPPING.load(Ordering::SeqCst) {
            terminate(&mut child);
            bail!("сервер зупиняється");
        }
        if let Some(st) = child.try_wait()? {
            break st;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    if !out.success() {
        bail!("{what} завершилось з помилкою ({out}). Кінець журналу {}:\n{}", log.display(), tail(log, 8));
    }
    Ok(())
}

fn wait_ready(url: &url::Url, child: &mut Child, log: &Path, limit: Duration, stop: &AtomicBool) -> Result<()> {
    let t = Instant::now();
    while t.elapsed() < limit {
        if stop.load(Ordering::SeqCst) {
            terminate(child);
            bail!("сервер зупиняється");
        }
        if let Ok(Some(st)) = child.try_wait() {
            bail!("SearXNG завершився одразу після старту ({st}). Кінець журналу {}:\n{}", log.display(), tail(log, 8));
        }
        if healthy(url) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    terminate(child);
    bail!("SearXNG не відповів за {} с. Журнал: {}", limit.as_secs(), log.display())
}

pub(crate) fn check_python(python: &str) -> Result<()> {
    let out = Command::new(python)
        .args(["-c", "import sys, venv; print('%d.%d' % sys.version_info[:2])"])
        .output()
        .map_err(|_| anyhow::anyhow!("не знайдено {python}. Встановіть Python 3.10+: sudo apt install python3 python3-venv (Debian/Ubuntu), sudo dnf install python3 (Fedora), sudo pacman -S python (Arch)"))?;
    if !out.status.success() {
        bail!("у {python} немає модуля venv. Встановіть його: sudo apt install python3-venv (Debian/Ubuntu)");
    }
    let v = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let (maj, min) = v.split_once('.').and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?))).unwrap_or((0, 0));
    if (maj, min) < (3, 10) {
        bail!("потрібен Python 3.10 або новіший, а {python} — версії {v}");
    }
    Ok(())
}

/// Завантажує вихідний код SearXNG у `src` (git clone, або архів з GitHub, якщо git немає).
fn fetch_source(opts: &Options, src: &Path, log: &Path) -> Result<()> {
    let _ = fs::remove_dir_all(src);
    if which("git") {
        return run_logged(
            Command::new("git").args(["clone", "--depth", "1", &opts.source]).arg(src),
            log,
            "завантаження SearXNG (git clone)",
        )
        .context("перевірте підключення до інтернету");
    }
    let base = opts.source.trim_end_matches('/').trim_end_matches(".git");
    let archive = format!("{base}/archive/refs/heads/master.tar.gz");
    let tgz = src.with_extension("tar.gz");
    let mut resp = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?
        .get(&archive)
        .send()
        .and_then(|r| r.error_for_status())
        .with_context(|| format!("не вдалося завантажити {archive}; перевірте підключення до інтернету"))?;
    let mut f = fs::File::create(&tgz)?;
    resp.copy_to(&mut f)?;
    fs::create_dir_all(src)?;
    run_logged(
        Command::new("tar").arg("xzf").arg(&tgz).arg("-C").arg(src).arg("--strip-components=1"),
        log,
        "розпакування SearXNG",
    )?;
    let _ = fs::remove_file(&tgz);
    Ok(())
}

fn install_venv(opts: &Options, dir: &Path, log: &Path) -> Result<()> {
    check_python(&opts.python)?;
    let venv = dir.join("venv");
    let src = dir.join("src");
    let _ = fs::remove_dir_all(&venv);
    set_status(false, "перший запуск: встановлюю SearXNG у Python venv (1–3 хвилини, потрібен інтернет)…");
    run_logged(Command::new(&opts.python).args(["-m", "venv"]).arg(&venv), log, "створення venv")
        .context("якщо бракує ensurepip, встановіть python3-venv")?;
    fetch_source(opts, &src, log)?;
    let pip = venv.join("bin").join("pip");
    run_logged(
        Command::new(&pip).args(["install", "-U", "pip", "setuptools", "wheel", "pyyaml", "msgspec", "typing-extensions", "pybind11"]),
        log,
        "встановлення pip-залежностей",
    )?;
    run_logged(Command::new(&pip).args(["install", "-r"]).arg(src.join("requirements.txt")), log, "встановлення залежностей SearXNG")?;
    run_logged(
        Command::new(&pip).args(["install", "--use-pep517", "--no-build-isolation", "-e"]).arg(&src),
        log,
        "встановлення SearXNG",
    )?;
    fs::write(dir.join("venv").join(".kerno-installed"), "ok")?;
    Ok(())
}

fn launch_venv(opts: &Options, dir: &Path, port: u16, url: &url::Url, stop: &AtomicBool) -> Result<Runner> {
    let log = dir.join("install.log");
    let python = dir.join("venv").join("bin").join("python");
    if !dir.join("venv").join(".kerno-installed").is_file() || !python.is_file() {
        install_venv(opts, dir, &log)?;
    }
    let settings = dir.join("settings.yml");
    fs::write(&settings, settings_yaml(&opts.engines, &secret(dir)?, "127.0.0.1", port))?;
    let run_log = dir.join("searxng.log");
    let f = fs::File::create(&run_log)?;
    let mut cmd = Command::new(&python);
    cmd.args(["-m", "searx.webapp"])
        .current_dir(dir.join("src"))
        .env("SEARXNG_SETTINGS_PATH", &settings)
        .stdin(Stdio::null())
        .stdout(f.try_clone()?)
        .stderr(f);
    die_with_parent(&mut cmd);
    set_status(false, "запускаю SearXNG…");
    let mut child = cmd.spawn().context("не вдалося запустити python -m searx.webapp")?;
    wait_ready(url, &mut child, &run_log, Duration::from_secs(60), stop)?;
    Ok(Runner { child, docker: false, log: run_log })
}

fn launch_docker(opts: &Options, dir: &Path, port: u16, url: &url::Url, stop: &AtomicBool) -> Result<Runner> {
    if !which("docker") {
        bail!("Docker не встановлено");
    }
    let log = dir.join("docker.log");
    let info = Command::new("docker").arg("info").stdout(Stdio::null()).stderr(Stdio::piped()).output().context("docker не запускається")?;
    if !info.status.success() {
        let err = String::from_utf8_lossy(&info.stderr);
        if err.contains("permission denied") {
            bail!("немає доступу до Docker: sudo usermod -aG docker $USER і перезайдіть у систему");
        }
        bail!("Docker не працює (sudo systemctl start docker): {}", err.trim());
    }
    let conf = dir.join("docker");
    fs::create_dir_all(&conf)?;
    fs::write(conf.join("settings.yml"), settings_yaml(&opts.engines, &secret(dir)?, "0.0.0.0", 8080))?;
    let _ = Command::new("docker").args(["rm", "-f", CONTAINER]).stdout(Stdio::null()).stderr(Stdio::null()).status();
    set_status(false, format!("завантажую образ {} (перший раз може тривати кілька хвилин)…", opts.docker_image));
    run_logged(Command::new("docker").args(["pull", "-q", &opts.docker_image]), &log, "docker pull")?;
    let f = fs::OpenOptions::new().create(true).append(true).open(&log)?;
    let mut cmd = Command::new("docker");
    cmd.args(["run", "--rm", "--name", CONTAINER, "-p", &format!("127.0.0.1:{port}:8080"), "-v"])
        .arg(format!("{}:/etc/searxng", conf.display()))
        .arg(&opts.docker_image)
        .stdin(Stdio::null())
        .stdout(f.try_clone()?)
        .stderr(f);
    die_with_parent(&mut cmd);
    let mut child = cmd.spawn().context("не вдалося запустити docker run")?;
    if let Err(e) = wait_ready(url, &mut child, &log, Duration::from_secs(120), stop) {
        let _ = Command::new("docker").args(["rm", "-f", CONTAINER]).stdout(Stdio::null()).stderr(Stdio::null()).status();
        return Err(e);
    }
    Ok(Runner { child, docker: true, log })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaml_has_json_and_engines() {
        let y = settings_yaml(&["google".into(), "wikipedia".into()], "s3cr3t", "127.0.0.1", 8888);
        assert!(y.contains("formats: [html, json]"));
        assert!(y.contains("keep_only: [google, wikipedia]"));
        assert!(y.contains("port: 8888"));
        assert!(y.contains("limiter: false"));
    }
}
