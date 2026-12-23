//! HTTP-сервер для доступу до моделі + вбудований веб-чат.
//!
//!   cargo run --release -- --host 127.0.0.1 --port 8080
//!   cargo run --release -- --lan          доступ з локальної мережі за кодом (див. access.rs)
//!
//! API:
//!   GET    /                       веб-чат
//!   GET    /health                 перевірка
//!   GET    /api/hello              впізнати сервер у мережі (без коду доступу)
//!   GET    /api/pairing            адреси, код доступу й QR (лише з цього комп'ютера)
//!   GET    /api/info               параметри моделі, пам'ять, порівняння стану з Transformer
//!   POST   /api/dispatch           {"user_id", "message", "workspace", "model"} → кому віддати повідомлення: {"agent": bool, "helper"} або {"repo": {"url", "task"}}
//!   POST   /api/chat               {"user_id": "...", "message": "...", "model": "auto|chat|code|<ім'я>"}
//!   POST   /api/session/end        {"user_id": "..."}  → консолідація пам'яті («сон»)
//!   GET    /api/memory?user_id=... факти з довготривалої пам'яті
//!   DELETE /api/memory?user_id=... стерти пам'ять і журнал користувача
//!   POST   /api/feedback           {"user_id","turn_id","rating": 1|-1, "correction": "..."}
//!   GET    /api/adapters?user_id=&model=  версії LoRA-адаптерів користувача (для моделі)
//!   POST   /api/adapters/rollback  {"user_id", "version": N | 0 (база) | null (попередня), "model"}
//!   POST   /api/adapters/train     {"user_id"} — донавчити адаптер зараз (збірка з --features train)
//!   POST   /api/agent              {"user_id", "message"} → кроки агента й відповідь (потрібна --hf-model)
//!   POST   /api/agent/confirm      {"user_id", "run_id", "approve": true|false} — рішення щодо небезпечної дії
//!   POST   /api/agent/resume       {"user_id", "run_id"} — продовжити зупинене завдання
//!   POST   /api/agent/stop         {"user_id"} — зупинити завдання або відповідь чату
//!   POST   /api/agent/undo         {"user_id", "run_id"} — повернути файли до стану перед завданням
//!   GET    /api/agent/job?user_id= завдання або відповідь чату: активні, завершені чи збережені на диску
//!   POST   /api/agent/tool         {"user_id", "tool", "args": {...}} — викликати інструмент напряму
//!   GET    /api/files?user_id=     файли користувача; POST ?name= з вмістом у тілі — додати, DELETE ?name= — прибрати
//!   GET    /api/tasks?user_id=...  задачі користувача й нагадування
//!   GET    /api/models             моделі з теки models_dir (kerno.toml), активна модель, ролі chat/code
//!   POST   /api/models/select      {"name": "..."} — завантажити іншу модель на льоту
//!   GET    /api/projects           проєкти на сервері: [{"name", "workspace"}]
//!   POST   /api/projects           {"name": "Мій сайт" | "https://github.com/owner/repo"} — створити проєкт або відкрити репозиторій; теку вибирає сервер
//!   POST   /api/projects/update    {"workspace"} — оновити проєкт, завантажений з GitHub
//!   GET    /admin                  сторінка керування сервером
//!   *      /api/admin/*            стан, журнал, перезапуск, оновлення, налаштування, копії (лише адміністратор; див. admin/)
//!   GET    /api/workspace?user_id= проєкт коду чату (user_id = "user~chat" — окремий чат)
//!   POST   /api/workspace          {"user_id", "path": "назва проєкту" | "/abs/dir" | null} — задати проєкт для чату

mod access;
mod admin;
mod awake;
mod devices;
mod files;
mod github;
mod jobs;
mod remote;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::extract::{Query, State};
use axum::http::{header::CONTENT_TYPE, HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use clap::Parser;
use serde::Deserialize;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use kerno::pipeline::{DraftKind, Engine, EngineConfig};
use kerno::quant::Precision;

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum Quant {
    /// double, 8 байт на вагу
    F64,
    /// float, 4 байти на вагу
    F32,
    /// bfloat16, 2 байти
    Bf16,
    /// IEEE half, 2 байти
    F16,
    /// тернарні ваги BitNet b1.58 (~2 біти), ядро без множень
    Ternary,
    Int8,
    Int4,
}

#[derive(Parser, Debug)]
#[command(
    name = "kerno",
    about = "Гібридна модель SSM + увага + MoE + пам'ять: сервер і чат"
)]
struct Args {
    /// Адреса, на якій слухає сервер (за замовчуванням 127.0.0.1, а з --lan — 0.0.0.0).
    /// Якщо вона доступна з мережі, інші пристрої вводять код доступу
    #[arg(long, env = "KERNO_HOST")]
    host: Option<String>,
    /// Відкрити сервер для локальної мережі (спільний Wi-Fi, точка доступу телефона) за кодом доступу;
    /// те саме дає `[server] lan = true` у kerno.toml
    #[arg(long)]
    lan: bool,
    /// Відкрити сервер в інтернет за цим доменом: HTTPS із безкоштовним сертифікатом Let's Encrypt, вхід за кодом
    /// доступу. Домен має вказувати на сервер, а порт 443 ззовні — вести на --https-port
    #[arg(long, env = "KERNO_DOMAIN")]
    domain: Option<String>,
    /// Порт цього комп'ютера для HTTPS (за замовчуванням 8443)
    #[arg(long, env = "KERNO_HTTPS_PORT")]
    https_port: Option<u16>,
    /// Інша служба сертифікатів ACME (для перевірок) і файл її кореневого сертифіката
    #[arg(long, hide = true)]
    acme_directory: Option<String>,
    #[arg(long, hide = true)]
    acme_ca: Option<PathBuf>,
    /// Тека для сертифіката HTTPS
    #[arg(long, default_value = "./data/https")]
    https_dir: PathBuf,
    /// Файл зі списком пристроїв, які ввійшли за кодом
    #[arg(long, default_value = "./data/devices.json")]
    devices_file: PathBuf,
    /// Тека керування сервером: випробування змін, прийнята резервна копія
    #[arg(long, default_value = "./data/admin")]
    admin_dir: PathBuf,
    /// Власний код доступу, щонайменше 8 латинських літер або цифр (інакше створюється й зберігається сам)
    #[arg(long, env = "KERNO_ACCESS_CODE", hide_env_values = true)]
    access_code: Option<String>,
    /// Файл, де зберігається створений код доступу
    #[arg(long, default_value = "./data/access-code")]
    access_code_file: PathBuf,
    /// Створити новий код доступу й відключити всі пристрої
    #[arg(long, conflicts_with = "access_code")]
    new_access_code: bool,
    /// Порт сервера
    #[arg(short, long, default_value_t = 8080, env = "KERNO_PORT")]
    port: u16,
    /// Тека для файлів довготривалої пам'яті (по JSON на користувача)
    #[arg(long, default_value = "./data/memory")]
    memory_dir: PathBuf,
    /// Тека журналу діалогів з оцінками (для донавчання LoRA)
    #[arg(long, default_value = "./data/sessions")]
    sessions_dir: PathBuf,
    /// Тека LoRA-адаптерів користувачів
    #[arg(long, default_value = "./data/adapters")]
    adapters_dir: PathBuf,
    /// Донавчати LoRA-адаптер у фоні після кожного «Завершити сесію» (готові моделі — завжди;
    /// чекпойнт Kerno — у збірці з --features train)
    #[arg(long)]
    online_lora: bool,
    /// HF-моделі: адаптери лише в останніх N шарах (0 — в усіх; більше — якісніше, але повільніше)
    #[arg(long, default_value_t = 8)]
    lora_layers: usize,
    /// HF-моделі: швидкість навчання LoRA
    #[arg(long, default_value_t = 2e-4)]
    lora_lr: f32,
    /// Контрольний набір діалогів (JSONL) для захисту від забування під час донавчання LoRA
    #[arg(long)]
    lora_control: Option<PathBuf>,
    /// Ранг LoRA
    #[arg(long, default_value_t = 8)]
    lora_rank: usize,
    /// Кроків донавчання LoRA за сесію
    #[arg(long, default_value_t = 100)]
    lora_steps: usize,
    /// Вчитися і на відповідях без оцінки (за замовчуванням лише 👍 і виправлення)
    #[arg(long)]
    lora_include_unrated: bool,
    /// Точність ваг основної моделі: f64, f32, bf16, f16, int8, int4 (при int4 увага й роутер лишаються int8)
    #[arg(long, value_enum, default_value_t = Quant::Int8)]
    quant: Quant,
    /// Потоків для обчислень (за замовчуванням — по одному на фізичне ядро, без SMT)
    #[arg(long, env = "KERNO_THREADS")]
    threads: Option<usize>,
    /// Не прив'язувати потоки до ядер (за замовчуванням кожен потік працює на своєму ядрі)
    #[arg(long, env = "KERNO_NO_PIN")]
    no_pin: bool,
    /// Draft-модель для speculative decoding
    #[arg(long, value_enum, default_value_t = DraftKind::Int4)]
    draft: DraftKind,
    /// Скільки токенів пропонує draft-модель за раз
    #[arg(long, default_value_t = 4)]
    spec_k: usize,
    /// Максимум нових токенів для простих / складних запитів
    #[arg(long, default_value_t = 48)]
    max_new: usize,
    #[arg(long, default_value_t = 96)]
    max_new_complex: usize,
    /// Тека з навченою моделлю (config.json, model.safetensors, tokenizer.json) від kerno-train
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    /// Тека з навченою draft-моделлю (замість --draft)
    #[arg(long)]
    draft_checkpoint: Option<PathBuf>,
    /// Файл налаштувань (TOML): models_dir — тека з моделями для вибору в чаті, default_model — модель на старті
    #[arg(long, default_value = "kerno.toml", env = "KERNO_SETTINGS")]
    settings: PathBuf,
    /// Пресет розміру невченої моделі: tiny, small, draft, base, medium, large, xl-8b
    #[arg(long)]
    preset: Option<String>,
    /// JSON-конфіг архітектури невченої моделі (див. configs/)
    #[arg(long)]
    config: Option<PathBuf>,
    /// Увімкнути вихід в інтернет (пошук через SearXNG і завантаження сторінок);
    /// те саме дає `[web] enabled = true` у kerno.toml
    #[arg(long)]
    web: bool,
    /// Адреса SearXNG (за замовчуванням http://127.0.0.1:8888 або [web] searxng_url)
    #[arg(long, env = "KERNO_SEARXNG_URL")]
    searxng_url: Option<String>,
    /// Як запускати SearXNG разом із сервером: auto (Python venv, а якщо не вийде — Docker),
    /// venv, docker, off (не запускати, SearXNG піднято окремо)
    #[arg(long, value_enum, env = "KERNO_SEARXNG")]
    searxng: Option<kerno::searxng::Mode>,
    /// Робоча тека автозапуску SearXNG: venv, вихідний код, settings.yml, журнали
    #[arg(long, default_value = "./data/searxng")]
    searxng_dir: PathBuf,
    /// Скільки результатів пошуку брати
    #[arg(long, default_value_t = 5)]
    web_results: usize,
    /// Скільки перших сторінок завантажувати повністю
    #[arg(long, default_value_t = 2)]
    web_pages: usize,
    /// Тайм-аут запитів в інтернет, секунд
    #[arg(long, default_value_t = 10)]
    web_timeout: u64,
    /// Мова пошуку (uk, en, all); за замовчуванням uk або [web] language
    #[arg(long)]
    web_language: Option<String>,
    /// Двигуни SearXNG через кому, наприклад google,wikipedia (порожньо — як в інстансі)
    #[arg(long, default_value = "")]
    web_engines: String,
    /// Дозволити завантаження сторінок із локальної мережі (небезпечно, лише для тестів)
    #[arg(long)]
    web_allow_private: bool,
    /// Готова модель (файл GGUF або тека з config.json, *.safetensors, tokenizer.json):
    /// BitNet b1.58 (microsoft/bitnet-b1.58-2B-4T), Falcon3-*-1.58bit або звичайна Llama-подібна
    #[arg(long, env = "KERNO_HF_MODEL")]
    hf_model: Option<PathBuf>,
    /// Квантизація дійсних ваг готових моделей під час завантаження: auto (int4 від 3B, int8 від 1B),
    /// none, int8, int4. За замовчуванням — hf_quant з kerno.toml або auto
    #[arg(long, value_enum, env = "KERNO_HF_QUANT")]
    hf_quant: Option<kerno::hf::HfQuant>,
    /// Скільки готових моделей тримати в пам'яті: auto (за вільною RAM), all, one.
    /// За замовчуванням — [models] keep_loaded з kerno.toml
    #[arg(long, value_enum)]
    keep_loaded: Option<kerno::pool::KeepLoaded>,
    /// Модель для коду (ім'я з models_dir або тека HF), замість [models] code з kerno.toml
    #[arg(long)]
    code_model: Option<String>,
    /// Draft-модель для speculative decoding розмовної HF-моделі: ім'я з models_dir або тека.
    /// Мала модель з тим самим токенізатором (Falcon3-1B для Falcon3-7B, Qwen2.5-0.5B для
    /// Qwen2.5-7B). Інакше — [models] drafts з kerno.toml або підтека draft/ теки моделі
    #[arg(long, env = "KERNO_HF_DRAFT")]
    hf_draft: Option<String>,
    /// Як трактувати weight_scale упакованих тернарних ваг (auto — за config.json з перевіркою)
    #[arg(long, value_enum, default_value = "auto")]
    hf_scale: kerno::hf::ScaleMode,
    /// Максимум нових токенів у відповіді HF-моделі (не більше половини контексту)
    #[arg(long, default_value_t = 2048)]
    hf_max_new: usize,
    /// Контекст HF-моделі в режимі «Авто» (0 — максимум чекпойнта).
    /// Явний max_ctx запиту може задати інший розмір у межах можливостей моделі.
    #[arg(long, env = "KERNO_CTX", default_value_t = 4096)]
    ctx: usize,
    /// Точність KV-кешу HF-моделі: int8 (~40 КБ/токен для BitNet 2B), f16 (~77 КБ), f32 (~154 КБ)
    #[arg(long, env = "KERNO_KV_CACHE", value_enum, default_value = "int8")]
    kv_cache: kerno::hf::KvPrecision,
    /// Системний промпт для HF-моделі замість вбудованих правил чату ("" — без правил)
    #[arg(long)]
    system: Option<String>,
    /// Температура семплінгу HF-моделі (0 — жадібно)
    #[arg(long, default_value_t = 0.6)]
    temperature: f32,
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// Штраф за повтори (1.0 — вимкнено)
    #[arg(long, default_value_t = 1.1)]
    repetition_penalty: f32,
    /// Тека агента: задачі й пісочниця файлів користувачів
    #[arg(long, default_value = "./data/agent")]
    agent_dir: PathBuf,
    /// Максимум кроків агента (викликів моделі) на одне завдання
    #[arg(long, default_value_t = 50)]
    agent_max_steps: usize,
    /// Ліміт часу на одне завдання агента, секунд (0 — без ліміту)
    #[arg(long, default_value_t = 0)]
    agent_timeout: u64,
    /// Максимум токенів на один крок агента
    #[arg(long, default_value_t = 768)]
    agent_step_tokens: usize,
    /// Температура кроків агента (0 — жадібно, найстабільніші виклики інструментів)
    #[arg(long, default_value_t = 0.0)]
    agent_temperature: f32,
    /// Виконувати небезпечні дії агента (перезапис і видалення) без підтвердження
    #[arg(long)]
    agent_auto_approve: bool,
    /// Не перевіряти код у відповідях чату компілятором (його лише збирають, програму не запускають)
    #[arg(long)]
    no_code_check: bool,
    /// Не запускати тести проєкту перед відповіддю агента, який змінив код
    #[arg(long)]
    agent_no_verify: bool,
    /// Не ділити великі завдання агента на кроки
    #[arg(long)]
    agent_no_plan: bool,
    /// Тека проєкту коду для агента: вмикає інструменти code_tree, code_search, code_read,
    /// code_edit (з підтвердженням) і run (команди з білого списку)
    #[arg(long, env = "KERNO_AGENT_WORKSPACE")]
    agent_workspace: Option<PathBuf>,
    /// Додатково дозволена команда для інструмента run (префікс, можна кілька разів), напр. "cargo run --example"
    #[arg(long)]
    agent_allow_cmd: Vec<String>,
    /// Скільки команда run може не подавати ознак роботи, секунд
    #[arg(long, default_value_t = 300)]
    agent_cmd_timeout: u64,
    /// Найдовша тривалість однієї команди, навіть якщо вона працює, секунд (0 — без ліміту)
    #[arg(long, default_value_t = 14400)]
    agent_cmd_max_time: u64,
    /// Імпортувати GitHub issue в локальному чаті через серверний профіль gh.
    #[arg(long)]
    github_issues: bool,
    /// Seed ініціалізації ваг (для невченої моделі)
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

/// 0 — без ліміту.
fn seconds_or_unlimited(seconds: u64) -> std::time::Duration {
    if seconds == 0 { std::time::Duration::MAX } else { std::time::Duration::from_secs(seconds) }
}

/// Налаштування донавчання LoRA готових моделей.
#[derive(Clone)]
struct HfLoraSettings {
    sessions_dir: PathBuf,
    control: Option<PathBuf>,
    rank: usize,
    layers: usize,
    steps: usize,
    lr: f32,
    include_unrated: bool,
    on_session_end: bool,
}

#[derive(Clone)]
struct AppState {
    hf_lora: HfLoraSettings,
    github_issues: bool,
    engine: Shared,
    model_info: Arc<std::sync::RwLock<kerno::pipeline::ModelInfo>>,
    /// Налаштування LoRA для активної моделі (None — модель не чекпойнт Kerno).
    lora: Arc<Mutex<Option<LoraSettings>>>,
    models: Arc<ModelsState>,
    workspaces: Arc<WorkspacePolicy>,
    /// Фонові завдання агента.
    jobs: Arc<jobs::Jobs>,
    /// Хто виконував останнє повідомлення кожного чату (None — звичайна відповідь).
    last_helper: Arc<Mutex<std::collections::HashMap<String, Option<kerno::agent::AgentProfile>>>>,
}

/// Хто й де може вибирати workspace для агента з чату.
struct WorkspacePolicy {
    projects: kerno::projects::Projects,
    repos: kerno::repos::Repos,
    allow_cmd: Vec<String>,
    cmd_timeout: std::time::Duration,
    cmd_max_time: std::time::Duration,
}

impl WorkspacePolicy {
    /// None або "" — прибрати workspace чату (лишається глобальний --agent-workspace).
    /// `trusted` — вибрано на комп'ютері із сервером: без workspace_roots дозволено й довільний шлях.
    fn resolve(&self, path: Option<&str>, trusted: bool) -> anyhow::Result<Option<kerno::agent::code::CodeConfig>> {
        match path.map(str::trim).filter(|p| !p.is_empty()) {
            None => Ok(None),
            Some(p) => {
                let dir = self.projects.resolve(p, trusted)?;
                let mut code = kerno::agent::code::CodeConfig::new(&dir, &self.allow_cmd, self.cmd_timeout)?;
                code.max_time = self.cmd_max_time;
                Ok(Some(code))
            }
        }
    }
}

/// Перемикання моделей: усе, щоб зібрати новий рушій з теки models_dir.
struct ModelsState {
    dir: Option<PathBuf>,
    base: EngineConfig,
    hf_template: kerno::pipeline::HfOptions,
    adapters_root: PathBuf,
    /// LoRA-налаштування без base (його дає вибрана модель).
    lora_template: LoraSettings,
    active: Mutex<String>,
    loading: std::sync::atomic::AtomicBool,
}

/// Налаштування онлайн-донавчання (активні лише при --online-lora або ручному запуску).
#[derive(Clone)]
#[cfg_attr(not(feature = "train"), allow(dead_code))]
struct LoraSettings {
    base: PathBuf,
    sessions_dir: PathBuf,
    adapters_dir: PathBuf,
    control: Option<PathBuf>,
    rank: usize,
    steps: usize,
    include_unrated: bool,
    on_session_end: bool,
}

type Shared = Arc<tokio::sync::Mutex<Engine>>;

struct AppError(anyhow::Error);

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": self.0.to_string() })),
        )
            .into_response()
    }
}

impl<E: Into<anyhow::Error>> From<E> for AppError {
    fn from(e: E) -> Self {
        AppError(e.into())
    }
}

#[derive(Deserialize)]
struct ChatReq {
    #[serde(default)]
    user_id: String,
    message: String,
    /// auto (за роутером), chat, code або ім'я моделі з теки моделей.
    #[serde(default)]
    model: Option<String>,
    /// Проєкт коду для агента в цьому чаті ("" — прибрати; немає поля — не змінювати).
    #[serde(default)]
    workspace: Option<String>,
    #[serde(default)]
    max_ctx: Option<usize>,
    #[serde(default)]
    web_search: bool,
    #[serde(default)]
    profile: kerno::agent::AgentProfile,
    /// Помічник, якого вибрав /api/dispatch.
    #[serde(default)]
    helper: Option<kerno::agent::AgentProfile>,
    /// Ключ, за яким клієнт знайде завдання агента або відповідь чату після обриву зв'язку.
    #[serde(default)]
    request_id: Option<String>,
    /// Попередні повідомлення користувача, найдавніше першим, які це замінює: він виправив
    /// перше з них або попросив іншу відповідь. Розмова повертається до моменту перед ними.
    #[serde(default)]
    replaces: Vec<String>,
    /// Імена фото, доданих через /api/files, про які це повідомлення.
    #[serde(default)]
    photos: Vec<String>,
}

#[derive(Deserialize)]
struct UserReq {
    #[serde(default)]
    user_id: String,
    #[serde(default)]
    model: Option<String>,
}

/// Запуск важкої CPU-роботи поза async-потоками tokio.
async fn blocking<T: Send + 'static>(
    engine: Shared,
    f: impl FnOnce(&mut Engine) -> anyhow::Result<T> + Send + 'static,
) -> Result<T, AppError> {
    let mut guard = engine.lock_owned().await;
    Ok(tokio::task::spawn_blocking(move || f(&mut guard)).await??)
}

/// Найдовше повідомлення користувача, символів.
const MAX_MESSAGE: usize = 4000;

/// Задовге повідомлення відхиляється, а не обрізається: інакше модель мовчки бачила б лише частину коду.
fn checked_message(message: &str) -> anyhow::Result<String> {
    anyhow::ensure!(!message.trim().is_empty(), "порожнє повідомлення");
    let len = message.chars().count();
    anyhow::ensure!(
        len <= MAX_MESSAGE,
        "повідомлення задовге: {len} символів, а сервер приймає до {MAX_MESSAGE}. Скоротіть його або надішліть частинами."
    );
    Ok(message.to_owned())
}

fn wants_stream(headers: &HeaderMap) -> bool {
    headers.get(axum::http::header::ACCEPT).and_then(|v| v.to_str().ok()) == Some(jobs::STREAM_TYPE)
}

async fn reply_with_progress<T: Send + serde::Serialize + 'static>(
    headers: &HeaderMap,
    engine: Shared,
    f: impl FnOnce(&mut Engine) -> anyhow::Result<T> + Send + 'static,
) -> Result<Response, AppError> {
    if !wants_stream(headers) {
        return Ok(Json(blocking(engine, f).await?).into_response());
    }
    let (tx, rx) = tokio::sync::mpsc::channel(32);
    tokio::spawn(async move {
        let mut guard = tokio::select! {
            biased;
            _ = tx.closed() => return,
            guard = engine.lock_owned() => guard,
        };
        let updates = tx.clone();
        let closed = tx.clone();
        let result = tokio::task::spawn_blocking(move || {
            // The stream can close after the lock is acquired but before this worker runs.
            anyhow::ensure!(!closed.is_closed(), "Клієнт закрив з’єднання");
            kerno::progress::with_stream(move |event| {
                let _ = updates.try_send(event);
            }, move || closed.is_closed(), || f(&mut guard))
        }).await.map_err(AppError::from).and_then(|result| result.map_err(AppError::from));
        let event = match result {
            Ok(result) => serde_json::json!({"kind":"result", "result":result}),
            Err(error) => serde_json::json!({"kind":"error", "text":error.0.to_string()}),
        };
        let _ = tx.send(event).await;
    });
    let mut heartbeat = tokio::time::interval(std::time::Duration::from_secs(1));
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let stream = futures_util::stream::unfold((rx, heartbeat), |(mut rx, mut heartbeat)| async move {
        let line = tokio::select! {
            biased;
            event = rx.recv() => format!("{}\n", event?),
            _ = heartbeat.tick() => "{\"kind\":\"heartbeat\"}\n".to_owned(),
        };
        Some((Ok::<_, std::convert::Infallible>(line), (rx, heartbeat)))
    });
    Ok(jobs::stream_response(axum::body::Body::from_stream(stream)))
}

async fn chat(
    State(AppState { engine: e, jobs, .. }): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatReq>,
) -> Result<Response, AppError> {
    let msg = checked_message(&req.message)?;
    // Клієнт із ключем повернеться по відповідь, тож сервер дописує її й без нього.
    // Без ключа знайти її не можна, і закрите з'єднання означає «Стоп».
    if req.request_id.is_some() {
        let job = jobs.start(jobs::Kind::Chat, e, &req.user_id.clone(), msg.clone(), req.request_id.clone(), move |e| {
            e.rewind(&req.user_id, &req.replaces, &msg);
            e.chat_with_photos(&req.user_id, &msg, &req.photos, req.model.as_deref(), req.max_ctx, req.web_search)
        })?;
        return Ok(jobs::Jobs::respond(job, wants_stream(&headers)).await?);
    }
    reply_with_progress(&headers, e, move |e| {
        e.rewind(&req.user_id, &req.replaces, &msg);
        e.chat_with_photos(&req.user_id, &msg, &req.photos, req.model.as_deref(), req.max_ctx, req.web_search)
    }).await
}

async fn end_session(
    State(st): State<AppState>,
    Json(req): Json<UserReq>,
) -> Result<impl IntoResponse, AppError> {
    let user = req.user_id.clone();
    st.jobs.discard(&user).await;
    let rep = blocking(st.engine.clone(), move |e| e.end_session(&req.user_id)).await?;
    let current = st.lora.lock().ok().and_then(|l| l.clone());
    let lora = match &current {
        Some(l) if l.on_session_end => spawn_lora(st.engine.clone(), l.clone(), user),
        None if st.hf_lora.on_session_end => spawn_hf_lora(st.engine.clone(), st.hf_lora.clone(), user).await,
        _ => "вимкнено".to_string(),
    };
    Ok(Json(
        serde_json::json!({ "consolidation": rep, "lora": lora }),
    ))
}

/// Запускає донавчання LoRA у фоні; після нього моделі користувача перезавантажуються.
#[cfg(feature = "train")]
fn spawn_lora(engine: Shared, l: LoraSettings, user: String) -> String {
    use kerno::train::lora::{train_session_adapter, LoraJob, LoraOutcome};
    let user = kerno::pipeline::base_user(&kerno::pipeline::sanitize_user(&user)).to_string();
    tokio::task::spawn_blocking(move || {
        tracing::info!("LoRA {user}: донавчання почалося");
        let mut job = LoraJob::defaults(l.base, user.clone(), l.sessions_dir, l.adapters_dir);
        job.control = l.control;
        job.lora.rank = l.rank;
        job.lora.alpha = 2.0 * l.rank as f64;
        job.steps = l.steps;
        job.include_unrated = l.include_unrated;
        match train_session_adapter(&job) {
            Ok(LoraOutcome::Trained(m)) => {
                tracing::info!(
                    "LoRA {user} v{}: {} — {}",
                    m.version,
                    if m.accepted {
                        "прийнято"
                    } else {
                        "відхилено"
                    },
                    m.reason
                );
                if m.accepted {
                    engine.blocking_lock().reload_user_models(&user);
                }
            }
            Ok(LoraOutcome::Skipped { reason }) => {
                tracing::info!("LoRA {user}: пропущено — {reason}")
            }
            Err(err) => tracing::warn!("LoRA {user}: помилка — {err:#}"),
        }
    });
    "запущено у фоні".to_string()
}

/// Донавчання LoRA готових моделей (без candle): для кожної завантаженої HF-моделі окремий адаптер
/// на репліках, на які відповідала саме вона. Ваги моделі спільні з чатом (Arc), чат не блокується.
async fn spawn_hf_lora(engine: Shared, l: HfLoraSettings, user: String) -> String {
    use kerno::adapters::LoraOutcome;
    use kerno::hf_lora::{train_hf_adapter, HfLoraJob};
    let user = kerno::pipeline::base_user(&kerno::pipeline::sanitize_user(&user)).to_string();
    let targets = engine.lock().await.loaded_hf();
    if targets.is_empty() {
        return "недоступно: немає готової моделі (HF) і не задано --checkpoint".into();
    }
    let names: Vec<String> = targets.iter().map(|t| t.0.clone()).collect();
    tokio::task::spawn_blocking(move || {
        let mut changed = false;
        for (name, bundle, adapters_dir) in targets {
            tracing::info!("LoRA {user} / {name}: донавчання почалося");
            let mut job = HfLoraJob::defaults(user.clone(), name.clone(), l.sessions_dir.clone(), adapters_dir);
            job.control = l.control.clone();
            job.system = bundle.opts.system.clone();
            job.lora.rank = l.rank;
            job.lora.alpha = 2.0 * l.rank as f64;
            job.lora.layers = l.layers;
            job.steps = l.steps;
            job.lr = l.lr;
            job.include_unrated = l.include_unrated;
            match train_hf_adapter(&bundle.model, &bundle.tok, &job) {
                Ok(LoraOutcome::Trained(m)) => {
                    tracing::info!(
                        "LoRA {user} / {name} v{}: {} — {}",
                        m.version,
                        if m.accepted { "прийнято" } else { "відхилено" },
                        m.reason
                    );
                    changed |= m.accepted;
                }
                Ok(LoraOutcome::Skipped { reason }) => tracing::info!("LoRA {user} / {name}: пропущено — {reason}"),
                Err(err) => tracing::warn!("LoRA {user} / {name}: помилка — {err:#}"),
            }
        }
        if changed {
            engine.blocking_lock().reload_user_models(&user);
        }
    });
    format!("запущено у фоні ({})", names.join(", "))
}

#[cfg(not(feature = "train"))]
fn spawn_lora(_engine: Shared, _l: LoraSettings, _user: String) -> String {
    "недоступно: сервер зібрано без --features train".to_string()
}

#[derive(Deserialize)]
struct FeedbackReq {
    #[serde(default)]
    user_id: String,
    turn_id: String,
    rating: Option<i8>,
    correction: Option<String>,
}

async fn feedback(
    State(st): State<AppState>,
    Json(r): Json<FeedbackReq>,
) -> Result<impl IntoResponse, AppError> {
    let rating = r.rating.map(|x| x.signum());
    let ok = blocking(st.engine, move |e| {
        e.feedback(&r.user_id, &r.turn_id, rating, r.correction)
    })
    .await?;
    if !ok {
        return Err(anyhow::anyhow!("репліку не знайдено").into());
    }
    Ok(Json(serde_json::json!({ "ok": true })))
}

async fn adapters(
    State(st): State<AppState>,
    Query(q): Query<UserReq>,
) -> Result<impl IntoResponse, AppError> {
    Ok(Json(
        blocking(st.engine, move |e| Ok(e.adapters_info(&q.user_id, q.model.as_deref()))).await?,
    ))
}

#[derive(Deserialize)]
struct RollbackReq {
    #[serde(default)]
    user_id: String,
    version: Option<u32>,
    #[serde(default)]
    model: Option<String>,
}

async fn rollback(
    State(st): State<AppState>,
    Json(r): Json<RollbackReq>,
) -> Result<impl IntoResponse, AppError> {
    let active = blocking(st.engine, move |e| {
        e.rollback_adapter(&r.user_id, r.version, r.model.as_deref())
    })
    .await?;
    Ok(Json(serde_json::json!({ "active": active })))
}

async fn train_now(
    State(st): State<AppState>,
    Json(r): Json<UserReq>,
) -> Result<impl IntoResponse, AppError> {
    let current = st.lora.lock().ok().and_then(|l| l.clone());
    let msg = match &current {
        Some(l) => spawn_lora(st.engine.clone(), l.clone(), r.user_id),
        None => spawn_hf_lora(st.engine.clone(), st.hf_lora.clone(), r.user_id).await,
    };
    Ok(Json(serde_json::json!({ "lora": msg })))
}

async fn get_memory(
    State(AppState { engine: e, .. }): State<AppState>,
    Query(q): Query<UserReq>,
) -> Result<impl IntoResponse, AppError> {
    Ok(Json(blocking(e, move |e| Ok(e.facts(&q.user_id))).await?))
}

async fn clear_memory(
    State(AppState { engine: e, jobs, .. }): State<AppState>,
    Query(q): Query<UserReq>,
) -> Result<impl IntoResponse, AppError> {
    jobs.discard_user(&q.user_id).await;
    blocking(e, move |e| e.clear_memory(&q.user_id)).await?;
    Ok(Json(serde_json::json!({ "ok": true })))
}

/// Помічник для повідомлення або None, якщо досить звичайної відповіді. Рушій не потрібен,
/// тож вибір не чекає, доки модель закінчить роботу в іншому чаті.
async fn choose_helper(
    st: &AppState,
    user_id: &str,
    message: &str,
    workspace: Option<&str>,
    model: Option<&str>,
    local: bool,
) -> anyhow::Result<Option<kerno::agent::AgentProfile>> {
    use github::AttachmentKind;
    use kerno::agent::{dispatch, docs, AgentProfile};
    // На питання про себе чат відповідає без моделі, навіть посеред роботи помічника.
    if kerno::about::topic(message).is_some() {
        return Ok(None);
    }
    let info = match st.engine.try_lock() {
        Ok(engine) => engine.info(),
        Err(_) => st.model_info.read().map_err(|_| anyhow::anyhow!("стан моделі недоступний"))?.clone(),
    };
    // Вбудована демомодель не вміє викликати інструменти.
    let available = match model.map(str::trim) {
        Some(kerno::models::BUILTIN) => false,
        None | Some("" | "auto" | "chat" | "code") => info.agent.available,
        // Вибрана готова модель завантажиться сама, навіть якщо досі жодної не було.
        Some(_) => true,
    };
    let chosen = workspace.map(str::trim).filter(|p| !p.is_empty());
    let code = match chosen {
        Some(path) => st.workspaces.resolve(Some(path), local).ok().flatten(),
        None => match st.engine.try_lock() {
            Ok(mut engine) if workspace.is_none() => engine.workspace_config(user_id),
            _ => st.models.base.agent.code.clone(),
        },
    };
    let has_workspace = chosen.is_some() || code.is_some();
    if st.github_issues && local && available && has_workspace {
        if let Ok(Some(link)) = github::GithubLink::from_message(message) {
            return Ok(Some(match link.kind {
                AttachmentKind::Issue => AgentProfile::General,
                AttachmentKind::PullRequest => AgentProfile::Review,
                AttachmentKind::ActionsRun => AgentProfile::TestDiagnosis,
            }));
        }
    }
    let uploads = Engine::documents_dir(&st.models.base.agent.dir, user_id);
    let files: Vec<String> = kerno::agent::tools::list_sandbox(&uploads).into_iter().map(|f| f.0).collect();
    // На запитання про назване фото відповідає чат: він уміє і прочитати текст, і подивитися.
    if !kerno::photos::named(&files, message).is_empty() {
        return Ok(None);
    }
    let previous = st.last_helper.lock().ok().and_then(|m| m.get(user_id).copied().flatten());
    let message = message.to_owned();
    Ok(tokio::task::spawn_blocking(move || {
        let library = docs::Library { uploads: &uploads, project: code.as_ref() };
        dispatch::choose(&message, &dispatch::Situation {
            agent: available,
            web: info.web_available,
            workspace: has_workspace,
            documents: library.list().into_iter().map(|f| f.0).collect(),
            previous,
        }).or_else(|| (available && docs::covers(library, &message)).then_some(AgentProfile::Documents))
    }).await?)
}

#[derive(Deserialize)]
struct DispatchReq {
    #[serde(default)]
    user_id: String,
    message: String,
    #[serde(default)]
    workspace: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    photos: Vec<String>,
}

async fn dispatch(
    State(st): State<AppState>,
    Extension(origin): Extension<access::Origin>,
    Json(r): Json<DispatchReq>,
) -> Result<impl IntoResponse, AppError> {
    // Спершу клієнт відкриває репозиторій як проєкт, а потім окремо надсилає завдання, якщо воно є.
    if let Some((repo, task)) = kerno::repos::Repo::from_message(&r.message) {
        return Ok(Json(serde_json::json!({ "agent": false, "helper": null, "repo": { "url": repo.url(), "task": task } })));
    }
    let helper = if r.photos.is_empty() {
        choose_helper(&st, &r.user_id, &r.message, r.workspace.as_deref(), r.model.as_deref(), origin.is_local()).await?
    } else {
        None
    };
    if let Ok(mut last) = st.last_helper.lock() {
        if last.len() > 1000 {
            last.clear();
        }
        last.insert(r.user_id.clone(), helper);
    }
    Ok(Json(serde_json::json!({ "agent": helper.is_some(), "helper": helper, "label": helper.map(|h| h.label()) })))
}

async fn agent(
    State(st): State<AppState>,
    Extension(origin): Extension<access::Origin>,
    headers: HeaderMap,
    Json(req): Json<ChatReq>,
) -> Result<Response, AppError> {
    let msg = checked_message(&req.message)?;
    let ws = match &req.workspace {
        Some(p) => Some(st.workspaces.resolve(Some(p), origin.is_local())?),
        None => None,
    };
    use github::AttachmentKind;
    use kerno::agent::AgentProfile;
    // Клієнт API може назвати помічника сам; тоді той працює лише своїми інструментами.
    let dispatched = req.profile == AgentProfile::General;
    let profile = match req.helper.filter(|_| dispatched) {
        Some(helper) => helper,
        None if dispatched => choose_helper(&st, &req.user_id, &msg, req.workspace.as_deref(), req.model.as_deref(), origin.is_local()).await?.unwrap_or_default(),
        None => req.profile,
    };
    let AppState { engine: e, github_issues, jobs, .. } = st;
    let link = github::GithubLink::from_message(&msg)?.filter(|link| match link.kind {
        AttachmentKind::Issue => true,
        AttachmentKind::PullRequest => matches!(profile, AgentProfile::Review | AgentProfile::RegressionTests | AgentProfile::Documentation),
        AttachmentKind::ActionsRun => matches!(profile, AgentProfile::TestDiagnosis | AgentProfile::RegressionTests),
    });
    let attachment = if let Some(link) = link {
        if !github_issues {
            return Err(anyhow::anyhow!("імпорт GitHub вимкнено. Запустіть локальний сервер з --github-issues.").into());
        }
        if !origin.is_local() {
            return Err(anyhow::anyhow!("імпорт GitHub доступний лише на комп'ютері із сервером").into());
        }
        github::check_local_request(&headers)?;
        let data = link.load().await?;
        let url = msg.lines().next().unwrap_or_default();
        Some(format!("Source: {url}\n{data}"))
    } else {
        None
    };
    let job = jobs.start(jobs::Kind::Agent, e, &req.user_id.clone(), msg.clone(), req.request_id.clone(), move |e| {
        if let Some(ws) = ws {
            e.set_workspace(&req.user_id, ws);
        }
        e.rewind(&req.user_id, &req.replaces, &msg);
        e.agent_dispatched(&req.user_id, &msg, req.model.as_deref(), req.max_ctx, attachment.as_deref(), profile, req.web_search, dispatched)
    })?;
    Ok(jobs::Jobs::respond(job, wants_stream(&headers)).await?)
}

#[derive(Deserialize)]
struct WorkspaceReq {
    #[serde(default)]
    user_id: String,
    path: Option<String>,
}

async fn get_workspace(State(st): State<AppState>, Query(q): Query<UserReq>) -> Result<impl IntoResponse, AppError> {
    let ws = blocking(st.engine, move |e| Ok(e.workspace(&q.user_id))).await?;
    Ok(Json(serde_json::json!({
        "workspace": ws.map(|p| p.display().to_string()),
        "roots": st.workspaces.projects.extra.iter().map(|r| r.display().to_string()).collect::<Vec<_>>(),
    })))
}

async fn set_workspace(
    State(st): State<AppState>,
    Extension(origin): Extension<access::Origin>,
    Json(r): Json<WorkspaceReq>,
) -> Result<impl IntoResponse, AppError> {
    let code = st.workspaces.resolve(r.path.as_deref(), origin.is_local())?;
    let ws = blocking(st.engine, move |e| {
        e.set_workspace(&r.user_id, code);
        Ok(e.workspace(&r.user_id))
    })
    .await?;
    Ok(Json(serde_json::json!({ "workspace": ws.map(|p| p.display().to_string()) })))
}

/// Проєкти для вибору в чаті. Де вони лежать, користувачеві знати не треба.
async fn list_projects(State(st): State<AppState>) -> Result<impl IntoResponse, AppError> {
    let list = tokio::task::spawn_blocking(move || st.workspaces.projects.list()).await?;
    Ok(Json(serde_json::json!({ "projects": list })))
}

#[derive(Deserialize)]
struct ProjectReq {
    name: String,
    /// Не чекати завантаження репозиторію до кінця, а повертати `{"pending": true, "message"}`: клієнт повторює запит.
    #[serde(default)]
    progress: bool,
}

async fn create_project(
    State(st): State<AppState>,
    Extension(origin): Extension<access::Origin>,
    headers: HeaderMap,
    Json(r): Json<ProjectReq>,
) -> Result<Response, AppError> {
    use kerno::repos::{looks_like_link, Login, Repo};
    if let Some(repo) = Repo::parse(&r.name) {
        // Вхід власника у GitHub доступний лише програмам і вебчату на цьому комп'ютері.
        let local = origin.is_local() && github::check_local_request(&headers).is_ok();
        let login = if local { Login::Owner } else { Login::Anonymous };
        return repo_response(st.workspaces.repos.open(repo, login, repo_wait(r.progress)).await);
    }
    if looks_like_link(&r.name) {
        return Err(anyhow::anyhow!("потрібне посилання на сам репозиторій GitHub, наприклад https://github.com/owner/repo").into());
    }
    Ok(Json(tokio::task::spawn_blocking(move || st.workspaces.projects.create(&r.name)).await??).into_response())
}

#[derive(Deserialize)]
struct ProjectUpdateReq {
    workspace: String,
    #[serde(default)]
    progress: bool,
}

/// Оновлює проєкт із GitHub. Лише зі списку: довільну теку на комп'ютері так не змінити.
async fn update_project(State(st): State<AppState>, Json(r): Json<ProjectUpdateReq>) -> Result<Response, AppError> {
    let policy = st.workspaces.clone();
    let (project, dir) = tokio::task::spawn_blocking(move || {
        let project = policy.projects.list().into_iter().find(|p| p.workspace == r.workspace);
        let project = project.ok_or_else(|| anyhow::anyhow!("такого проєкту немає у списку"))?;
        let dir = policy.projects.resolve(&project.workspace, false)?;
        anyhow::Ok((project, dir))
    }).await??;
    repo_response(st.workspaces.repos.update(project, dir, repo_wait(r.progress)).await)
}

fn repo_wait(progress: bool) -> Option<std::time::Duration> {
    progress.then_some(std::time::Duration::from_secs(1))
}

fn repo_response(progress: kerno::repos::Progress) -> Result<Response, AppError> {
    use kerno::repos::Progress;
    match progress {
        Progress::Running(message) => Ok(Json(serde_json::json!({ "pending": true, "message": message })).into_response()),
        Progress::Done(Ok(opened), _) => Ok(Json(opened).into_response()),
        Progress::Done(Err(error), _) => Err(anyhow::anyhow!(error).into()),
    }
}

#[derive(Deserialize)]
struct ConfirmReq {
    #[serde(default)]
    user_id: String,
    run_id: String,
    approve: bool,
    #[serde(default)]
    request_id: Option<String>,
}

#[derive(Deserialize)]
struct ResumeReq {
    #[serde(default)]
    user_id: String,
    run_id: String,
    #[serde(default)]
    request_id: Option<String>,
}

/// Після перезапуску сервера повертає чату workspace, з яким почалося незавершене завдання.
fn restore_workspace(engine: &mut Engine, policy: &WorkspacePolicy, user: &str) -> anyhow::Result<()> {
    if let Some(root) = engine.unfinished_workspace(user) {
        // Цю теку вже перевірено, коли завдання починалося.
        let code = policy.resolve(root.to_str(), true)?;
        engine.set_workspace(user, code);
    }
    Ok(())
}

/// Текст незавершеного завдання агента. Останнім у чаті могло бути й звичайне повідомлення.
async fn agent_task(st: &AppState, user_id: &str) -> String {
    if let Some(job) = st.jobs.get(user_id).filter(|job| job.kind == jobs::Kind::Agent) {
        return job.task.clone();
    }
    unfinished(st, user_id).await.map(|(task, _)| task).unwrap_or_default()
}

/// Незавершене завдання агента, збережене на диску.
async fn unfinished(st: &AppState, user_id: &str) -> Option<(String, kerno::agent::AgentReply)> {
    let (dir, user) = (st.models.base.agent.dir.clone(), user_id.to_owned());
    tokio::task::spawn_blocking(move || Engine::unfinished_in(&dir, &user)).await.ok().flatten()
}

async fn agent_confirm(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(r): Json<ConfirmReq>,
) -> Result<Response, AppError> {
    let task = agent_task(&st, &r.user_id).await;
    let AppState { engine: e, workspaces, jobs, .. } = st;
    let job = jobs.start(jobs::Kind::Agent, e, &r.user_id.clone(), task, r.request_id, move |e| {
        restore_workspace(e, &workspaces, &r.user_id)?;
        e.agent_confirm(&r.user_id, &r.run_id, r.approve)
    })?;
    Ok(jobs::Jobs::respond(job, wants_stream(&headers)).await?)
}

async fn agent_resume(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(r): Json<ResumeReq>,
) -> Result<Response, AppError> {
    let task = agent_task(&st, &r.user_id).await;
    let AppState { engine: e, workspaces, jobs, .. } = st;
    let job = jobs.start(jobs::Kind::Agent, e, &r.user_id.clone(), task, r.request_id, move |e| {
        restore_workspace(e, &workspaces, &r.user_id)?;
        e.agent_resume(&r.user_id, &r.run_id)
    })?;
    Ok(jobs::Jobs::respond(job, wants_stream(&headers)).await?)
}

/// Чи можна зараз перезапустити сервер, не обірвавши відповіді: це питає update.sh.
async fn activity(State(st): State<AppState>) -> impl IntoResponse {
    Json(serde_json::json!({ "active": st.jobs.active() }))
}

async fn agent_stop(State(st): State<AppState>, Json(r): Json<UserReq>) -> impl IntoResponse {
    Json(serde_json::json!({ "stopped": st.jobs.stop(&r.user_id) }))
}

#[derive(Deserialize)]
struct UndoReq {
    #[serde(default)]
    user_id: String,
    run_id: String,
}

async fn agent_undo(State(st): State<AppState>, Json(r): Json<UndoReq>) -> Result<impl IntoResponse, AppError> {
    if st.jobs.get(&r.user_id).is_some_and(|job| job.kind == jobs::Kind::Agent && job.active()) {
        return Err(anyhow::anyhow!("агент ще працює в цьому чаті. Спершу зупиніть його").into());
    }
    let dir = st.models.base.agent.dir.clone();
    let (user, run) = (r.user_id.clone(), r.run_id.clone());
    let files = tokio::task::spawn_blocking(move || Engine::undo_in(&dir, &user, &run)).await??;
    st.jobs.mark_undone(&r.user_id, &r.run_id);
    Ok(Json(serde_json::json!({ "files": files })))
}

/// Завдання агента або відповідь у цьому чаті: активне, щойно завершене або збережене до перезапуску.
async fn agent_job(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<UserReq>,
) -> Result<Response, AppError> {
    if let Some(job) = st.jobs.get(&q.user_id) {
        if wants_stream(&headers) {
            return Ok(job.follow());
        }
        let mut view = job.snapshot();
        if job.kind == jobs::Kind::Chat {
            // Звичайне повідомлення не скасовує завдання, яке чекає дозволу або продовження.
            if let Some((task, reply)) = unfinished(&st, &q.user_id).await {
                view["unfinished"] = serde_json::json!({ "task": task, "result": reply });
            }
        }
        return Ok(Json(view).into_response());
    }
    Ok(Json(match unfinished(&st, &q.user_id).await {
        Some((task, reply)) => serde_json::json!({ "state": "saved", "task": task, "result": reply }),
        None => serde_json::json!({ "state": "none" }),
    }).into_response())
}

#[derive(Deserialize)]
struct ToolReq {
    #[serde(default)]
    user_id: String,
    tool: String,
    #[serde(default)]
    args: serde_json::Value,
}

async fn agent_tool(
    State(AppState { engine: e, .. }): State<AppState>,
    Json(r): Json<ToolReq>,
) -> Result<impl IntoResponse, AppError> {
    let out = blocking(e, move |e| e.agent_tool(&r.user_id, &r.tool, &r.args)).await?;
    Ok(Json(serde_json::json!({ "result": out })))
}

async fn tasks(
    State(st): State<AppState>,
    Query(q): Query<UserReq>,
) -> Result<impl IntoResponse, AppError> {
    let dir = st.models.base.agent.dir.clone();
    let tasks = tokio::task::spawn_blocking(move || Engine::tasks_in(&dir, &q.user_id)).await?;
    Ok(Json(tasks))
}

async fn info(State(st): State<AppState>) -> Result<impl IntoResponse, AppError> {
    let mut snapshot = st.model_info.write().map_err(|_| anyhow::anyhow!("стан моделі недоступний"))?;
    if let Ok(engine) = st.engine.try_lock() {
        *snapshot = engine.info();
    }
    Ok(Json(snapshot.clone()))
}

async fn list_models(State(st): State<AppState>) -> Result<impl IntoResponse, AppError> {
    let m = st.models.clone();
    let list = tokio::task::spawn_blocking(move || kerno::models::scan(m.dir.as_deref())).await?;
    let active = st.models.active.lock().map(|a| a.clone()).unwrap_or_default();
    // Рушій може бути зайнятий генерацією — тоді ролі беремо з налаштувань без «що в пам'яті».
    let roles = match st.engine.try_lock() {
        Ok(e) => serde_json::to_value(e.roles_info()).unwrap_or_default(),
        Err(_) => serde_json::json!({ "chat": active, "code": st.models.base.roles.code.as_ref().map(|c| c.0.clone()) }),
    };
    Ok(Json(serde_json::json!({
        "roles": roles,
        "models_dir": st.models.dir.as_ref().map(|d| d.display().to_string()),
        "active": active,
        "loading": st.models.loading.load(std::sync::atomic::Ordering::SeqCst),
        "models": list,
    })))
}

#[derive(Deserialize)]
struct SelectReq {
    name: String,
}

/// Завантажує вибрану модель поруч зі старою і лише потім підміняє її,
/// тож поки модель вантажиться, чат працює зі старою, а при помилці нічого не ламається.
async fn select_model(State(st): State<AppState>, Json(r): Json<SelectReq>) -> Result<impl IntoResponse, AppError> {
    use std::sync::atomic::Ordering;
    let ms = st.models.clone();
    let entry = kerno::models::scan(ms.dir.as_deref())
        .into_iter()
        .find(|m| m.name == r.name)
        .ok_or_else(|| anyhow::anyhow!("модель «{}» не знайдено в {}", r.name, ms.dir.as_ref().map(|d| d.display().to_string()).unwrap_or_else(|| "(models_dir не задано)".into())))?;
    if ms.loading.swap(true, Ordering::SeqCst) {
        return Err(anyhow::anyhow!("інша модель ще завантажується, зачекайте").into());
    }
    let cfg = kerno::models::engine_config(&ms.base, &ms.hf_template, &entry, &ms.adapters_root);
    // Нова модель вантажиться поруч зі старою; якщо обидві не вмістяться в RAM, стару вивантажуємо спершу.
    if let (Some(dir), Some(avail)) = (&entry.dir, kerno::pool::mem_available()) {
        let need = kerno::hf::HfConfig::estimate_dir(dir, ms.hf_template.quant).unwrap_or(entry.size_bytes);
        if avail < need + (1 << 30) {
            tracing::info!("пам'яті замало для двох моделей одночасно: вивантажую поточну");
            blocking(st.engine.clone(), |engine| {
                engine.unload_hf();
                Ok(())
            }).await?;
        }
    }
    tracing::info!("завантаження моделі {} ({:?})…", entry.name, entry.kind);
    let t = std::time::Instant::now();
    let built = tokio::task::spawn_blocking(move || Engine::new(cfg)).await;
    ms.loading.store(false, Ordering::SeqCst);
    let engine = built??;
    let info = engine.info();
    let snapshot = st.model_info.clone();
    let next_info = info.clone();
    blocking(st.engine.clone(), move |current| {
        *current = engine;
        *snapshot.write().map_err(|_| anyhow::anyhow!("стан моделі недоступний"))? = next_info;
        Ok(())
    }).await?;
    if let Ok(mut l) = st.lora.lock() {
        *l = match (&entry.kind, &entry.dir) {
            (kerno::models::Kind::Kerno, Some(dir)) => Some(LoraSettings {
                base: dir.clone(),
                adapters_dir: ms.adapters_root.join(kerno::pipeline::sanitize_user(&entry.name)),
                ..ms.lora_template.clone()
            }),
            _ => None,
        };
    }
    if let Ok(mut a) = ms.active.lock() {
        *a = entry.name.clone();
    }
    tracing::info!("модель {} завантажено за {:.1} с", entry.name, t.elapsed().as_secs_f32());
    Ok(Json(serde_json::json!({ "active": entry.name, "millis": t.elapsed().as_millis() as u64, "info": info })))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    use tracing_subscriber::prelude::*;
    let args = Args::parse();
    let logs = admin::Logs::default();
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info,tower_http=info".into()))
        .with(tracing_subscriber::fmt::layer())
        .with(tracing_subscriber::fmt::layer().with_ansi(false).with_target(false).with_writer(logs.clone())
            .with_timer(tracing_subscriber::fmt::time::ChronoLocal::new("%d.%m %H:%M:%S".into())))
        .init();
    let boot = Arc::new(admin::Boot::new(&args.settings, &args.admin_dir, logs)?);
    if !boot.start()? {
        return Err(boot.exec());
    }
    match serve(args, boot.clone()).await {
        Ok(false) => Ok(()),
        Ok(true) => Err(boot.exec()),
        Err(error) => {
            tracing::error!("{error:#}");
            if boot.failed(&error) {
                return Err(boot.exec());
            }
            Err(error)
        }
    }
}

/// Працює до зупинки. true — сервер треба запустити заново.
async fn serve(args: Args, boot: Arc<admin::Boot>) -> anyhow::Result<bool> {
    let places = boot.restore(vec![
        ("memory", args.memory_dir.clone()),
        ("sessions", args.sessions_dir.clone()),
        ("adapters", args.adapters_dir.clone()),
        ("agent", args.agent_dir.clone()),
    ]);
    let ts = kerno::cpu::init_threads(args.threads, !args.no_pin)?;
    tracing::info!(
        "потоків: {} ({} фізичних ядер, {} логічних CPU){}",
        ts.threads,
        ts.physical_cores,
        ts.logical_cpus,
        if ts.pinned {
            ", прив'язані до ядер"
        } else {
            ""
        }
    );
    let model_config = match (&args.config, &args.preset) {
        (Some(p), _) => Some(serde_json::from_str::<kerno::model::Config>(
            &std::fs::read_to_string(p)?,
        )?),
        (None, Some(name)) => Some(
            kerno::model::Config::preset(name, kerno::tokenizer::VOCAB, kerno::pipeline::MEM_DIM)
                .ok_or_else(|| {
                anyhow::anyhow!(
                    "невідомий пресет {name}; є: {}",
                    kerno::model::PRESETS.join(", ")
                )
            })?,
        ),
        _ => None,
    };
    let settings = if args.settings.is_file() {
        let s = kerno::models::Settings::load(&args.settings)?;
        tracing::info!("налаштування: {} (тека моделей: {})", args.settings.display(), s.models_dir.as_ref().map(|d| d.display().to_string()).unwrap_or_else(|| "не задано".into()));
        s
    } else {
        kerno::models::Settings::default()
    };
    let workspace_root = std::path::absolute(settings.workspace_root.as_deref().unwrap_or(std::path::Path::new(kerno::projects::DEFAULT_ROOT)))?;
    tracing::info!("проєкти: {}", workspace_root.display());
    let projects = kerno::projects::Projects { root: workspace_root, extra: settings.workspace_roots.clone() };
    let host = args.host.as_deref().unwrap_or(if args.lan || settings.server.lan { "0.0.0.0" } else { "127.0.0.1" });
    let addr: SocketAddr = format!("{host}:{}", args.port).parse()?;
    anyhow::ensure!(!args.lan || !addr.ip().is_loopback(), "--lan несумісний з локальною адресою --host {host}");
    let domain = args.domain.as_deref().or(settings.server.domain.as_deref()).filter(|d| !d.trim().is_empty());
    let remote = domain.map(remote::Remote::new).transpose()?;
    let code = if addr.ip().is_loopback() && remote.is_none() {
        None
    } else {
        Some(access::load_code(args.access_code.as_deref(), &args.access_code_file, args.new_access_code)?)
    };
    let devices = devices::Devices::load(&args.devices_file, args.new_access_code)?;
    let access = access::Access::new(code, addr, devices, remote.clone());
    let searxng_url = args
        .searxng_url
        .clone()
        .or_else(|| settings.web.searxng_url.clone())
        .unwrap_or_else(|| kerno::web::WebConfig::default().searxng_url);
    let web_language = args
        .web_language
        .clone()
        .or_else(|| settings.web.language.clone())
        .unwrap_or_else(|| kerno::web::WebConfig::default().language);
    let web = (args.web || settings.web.enabled).then(|| kerno::web::WebConfig {
        searxng_url: searxng_url.clone(),
        max_results: args.web_results,
        fetch_pages: args.web_pages,
        timeout: std::time::Duration::from_secs(args.web_timeout),
        allow_private: args.web_allow_private,
        language: web_language.clone(),
        engines: args.web_engines.clone(),
    });
    // SearXNG піднімається у фоні й зупиняється разом із сервером (handle живе до кінця main).
    let mut searxng = web.as_ref().map(|w| {
        tracing::info!("інтернет увімкнено: SearXNG {}", w.searxng_url);
        let defaults = kerno::searxng::Options::default();
        kerno::searxng::start(kerno::searxng::Options {
            mode: args.searxng.or(settings.web.searxng).unwrap_or_default(),
            url: w.searxng_url.clone(),
            dir: args.searxng_dir.clone(),
            engines: settings.web.engines.clone().unwrap_or(defaults.engines.clone()),
            ..defaults
        })
    });
    // --checkpoint з теки HF-моделі теж працює: розпізнаємо її за полем architectures.
    let mut checkpoint = args.checkpoint.clone();
    let hf_dir = args.hf_model.clone().or_else(|| {
        checkpoint
            .as_ref()
            .filter(|d| kerno::hf::HfModel::looks_like_hf(d))
            .cloned()
    });
    if hf_dir.is_some() {
        checkpoint = None;
    }
    let hf_template = kerno::pipeline::HfOptions {
        quant: args.hf_quant.or(settings.hf_quant).unwrap_or_default(),
        dir: PathBuf::new(),
        scale: args.hf_scale,
        sampling: kerno::hf::Sampling {
            temperature: args.temperature,
            top_p: args.top_p,
            top_k: args.top_k,
            repetition_penalty: args.repetition_penalty,
        },
        system: args.system.clone(),
        max_new: args.hf_max_new,
        max_ctx: args.ctx,
        kv: args.kv_cache,
        draft: None,
    };
    let hf_draft = match &args.hf_draft {
        Some(d) => Some(kerno::models::hf_dir(settings.models_dir.as_deref(), d)?),
        None => None,
    };
    let hf = hf_dir.map(|dir| kerno::pipeline::HfOptions {
        dir,
        draft: hf_draft,
        ..hf_template.clone()
    });
    {
        let mut map = std::collections::HashMap::new();
        for (model, draft) in &settings.models.drafts {
            match (
                kerno::models::hf_dir(settings.models_dir.as_deref(), model),
                kerno::models::hf_dir(settings.models_dir.as_deref(), draft),
            ) {
                (Ok(m), Ok(d)) => {
                    map.insert(m, d);
                }
                (Err(e), _) | (_, Err(e)) => tracing::warn!("[models] drafts: {e:#}"),
            }
        }
        kerno::pool::set_drafts(map);
    }
    // Модель для коду: --code-model (ім'я з models_dir або тека) або [models] code з kerno.toml.
    let code = match args.code_model.clone().or_else(|| settings.models.code.clone()) {
        Some(c) if std::path::Path::new(&c).join("config.json").is_file()
            || kerno::hf::HfModel::looks_like_hf(std::path::Path::new(&c)) => {
            let dir = PathBuf::from(&c);
            let name = dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or(c);
            Some((name, kerno::pipeline::HfOptions { dir, ..hf_template.clone() }))
        }
        Some(c) => Some(kerno::models::code_model(settings.models_dir.as_deref(), &c, &hf_template)?),
        None => None,
    };
    let base_cfg = EngineConfig {
        check_code: !args.no_code_check,
        roles: kerno::pool::RolesConfig {
            chat_name: String::new(),
            code,
            models_dir: settings.models_dir.clone(),
            hf_template: hf_template.clone(),
            keep_loaded: args.keep_loaded.unwrap_or(settings.models.keep_loaded),
            adapters_root: Some(args.adapters_dir.clone()),
        },
        hf,
        web,
        model_config,
        seed: args.seed,
        target_precision: match args.quant {
            Quant::F64 => Precision::F64,
            Quant::F32 => Precision::F32,
            Quant::Bf16 => Precision::Bf16,
            Quant::F16 => Precision::F16,
            Quant::Ternary => Precision::Ternary,
            Quant::Int8 => Precision::Int8,
            Quant::Int4 => Precision::Int4,
        },
        draft: args.draft,
        spec_k: args.spec_k.max(1),
        max_new_simple: args.max_new,
        max_new_complex: args.max_new_complex,
        recall_k: 3,
        memory_dir: args.memory_dir.clone(),
        checkpoint: checkpoint.clone(),
        draft_checkpoint: args.draft_checkpoint.clone(),
        sessions_dir: args.sessions_dir.clone(),
        adapters_dir: args.adapters_dir.clone(),
        agent: kerno::pipeline::AgentConfig {
            dir: args.agent_dir.clone(),
            limits: kerno::agent::Limits {
                max_steps: args.agent_max_steps.max(1),
                max_time: seconds_or_unlimited(args.agent_timeout),
                max_step_tokens: args.agent_step_tokens.max(16),
                auto_approve: args.agent_auto_approve,
                verify: !args.agent_no_verify,
                plan: !args.agent_no_plan,
            },
            sampling: kerno::hf::Sampling {
                temperature: args.agent_temperature,
                ..kerno::pipeline::AgentConfig::default().sampling
            },
            code: args
                .agent_workspace
                .as_ref()
                .map(|d| {
                    kerno::agent::code::CodeConfig::new(
                        d,
                        &args.agent_allow_cmd,
                        std::time::Duration::from_secs(args.agent_cmd_timeout.max(1)),
                    )
                    .map(|mut code| {
                        code.max_time = seconds_or_unlimited(args.agent_cmd_max_time);
                        code
                    })
                })
                .transpose()?,
        },
    };
    let lora_template = LoraSettings {
        base: PathBuf::new(),
        sessions_dir: args.sessions_dir.clone(),
        adapters_dir: args.adapters_dir.clone(),
        control: args.lora_control.clone(),
        rank: args.lora_rank,
        steps: args.lora_steps,
        include_unrated: args.lora_include_unrated,
        on_session_end: args.online_lora,
    };
    // Модель на старті: --checkpoint/--hf-model мають пріоритет, інакше default_model з kerno.toml.
    let startup = match (&base_cfg.checkpoint, &base_cfg.hf, &settings.chat_model().map(String::from)) {
        (None, None, Some(name)) => Some(
            kerno::models::scan(settings.models_dir.as_deref())
                .into_iter()
                .find(|m| &m.name == name)
                .ok_or_else(|| anyhow::anyhow!("модель «{name}» ([models] chat / default_model) не знайдено в models_dir"))?,
        ),
        _ => None,
    };
    let (engine_cfg, active_name, lora) = match &startup {
        Some(m) => {
            let cfg = kerno::models::engine_config(&base_cfg, &hf_template, m, &args.adapters_dir);
            let lora = cfg.checkpoint.clone().map(|base| LoraSettings { base, adapters_dir: cfg.adapters_dir.clone(), ..lora_template.clone() });
            (cfg, m.name.clone(), lora)
        }
        None => {
            let dir = base_cfg.hf.as_ref().map(|h| h.dir.clone()).or_else(|| base_cfg.checkpoint.clone());
            let name = dir
                .and_then(|d| d.file_name().map(|n| n.to_string_lossy().to_string()))
                .unwrap_or_else(|| kerno::models::BUILTIN.to_string());
            let lora = checkpoint.clone().map(|base| LoraSettings { base, ..lora_template.clone() });
            (base_cfg.clone(), name, lora)
        }
    };
    let engine = Engine::new(engine_cfg)?;
    if args.online_lora && lora.is_none() && engine.pool.slots.is_empty() {
        tracing::warn!("--online-lora потребує навченої моделі (--checkpoint або HF): донавчати невчену модель немає сенсу");
    }
    let r = engine.roles_info();
    if let Some(c) = &r.code {
        tracing::info!(
            "ролі: розмова — {}, код — {c}; у пам'яті: {} (keep_loaded = {:?})",
            r.chat.as_deref().unwrap_or("гібрид Kerno"),
            r.loaded.join(", "),
            r.keep_loaded
        );
    }
    if let Some(w) = &engine.info().agent.workspace {
        tracing::info!("агент працює з проєктом коду {w}");
    }
    let i = engine.info();
    if let Some(h) = &i.hf {
        tracing::info!(
            "відповідає HF-модель {} ({}, {:.2}B параметрів, ваги {:.0} МБ); гібрид Kerno не використовується",
            h.dir,
            h.config.architecture,
            h.total_params as f64 / 1e9,
            h.weight_bytes as f64 / 1e6
        );
    } else {
        tracing::info!(
            "модель ({}): {} параметрів, активних на токен {}, ваги {:.1} КБ (f32: {:.1} КБ)",
            if i.trained {
                "навчена"
            } else {
                "випадкові ваги"
            },
            i.total_params,
            i.active_params_per_token,
            i.weight_bytes as f64 / 1024.0,
            i.weight_bytes_f32 as f64 / 1024.0
        );
    }

    let jobs = Arc::new(jobs::Jobs::new(awake::Awake::system()));
    // Відкриті маршрути: сторінка чату без даних, перевірка й упізнавання сервера.
    let open = Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../static/index.html")) }),
        )
        .route("/admin", get(|| async { Html(include_str!("../static/admin.html")) }))
        .route("/icon.svg", get(|| async { ([(CONTENT_TYPE, "image/svg+xml")], include_str!("../assets/icon/kerno.svg")) }))
        .route("/icon-180.png", get(|| async { ([(CONTENT_TYPE, "image/png")], include_bytes!("../assets/icon/kerno-touch-180.png")) }))
        .route("/health", get(|| async { "ok" }))
        .route("/api/hello", get(access::hello))
        .route("/api/devices", post(access::register).layer(axum::extract::DefaultBodyLimit::max(4096)))
        .with_state(access.clone());
    let pairing = Router::new()
        .route("/api/pairing", get(access::pairing))
        .route("/api/devices", get(access::devices))
        .route("/api/devices/{id}", axum::routing::delete(access::remove_device).patch(access::change_device))
        .with_state(access.clone());
    let models = Arc::new(ModelsState {
        dir: settings.models_dir.clone(),
        base: base_cfg,
        hf_template,
        adapters_root: args.adapters_dir.clone(),
        lora_template,
        active: Mutex::new(active_name),
        loading: std::sync::atomic::AtomicBool::new(false),
    });
    let admin = admin::Admin::new(boot, places, models.clone(), jobs.clone());
    let app = Router::new()
        .route("/api/info", get(info))
        .route("/api/dispatch", post(dispatch))
        .route("/api/chat", post(chat))
        .route("/api/session/end", post(end_session))
        .route("/api/memory", get(get_memory).delete(clear_memory))
        .route("/api/feedback", post(feedback))
        .route("/api/adapters", get(adapters))
        .route("/api/adapters/rollback", post(rollback))
        .route("/api/adapters/train", post(train_now))
        .route("/api/agent", post(agent))
        .route("/api/agent/confirm", post(agent_confirm))
        .route("/api/agent/resume", post(agent_resume))
        .route("/api/agent/stop", post(agent_stop))
        .route("/api/agent/undo", post(agent_undo))
        .route("/api/agent/job", get(agent_job))
        .route("/api/activity", get(activity))
        .route("/api/agent/tool", post(agent_tool))
        .route("/api/files", get(files::list).delete(files::remove)
            .post(files::upload).layer(axum::extract::DefaultBodyLimit::max(kerno::agent::docs::MAX_FILE as usize)))
        .route("/api/tasks", get(tasks))
        .route("/api/models", get(list_models))
        .route("/api/models/select", post(select_model))
        .route("/api/projects", get(list_projects).post(create_project))
        .route("/api/projects/update", post(update_project))
        .route("/api/workspace", get(get_workspace).post(set_workspace))
        .with_state(AppState {
            jobs: jobs.clone(),
            last_helper: Arc::default(),
            github_issues: args.github_issues,
            hf_lora: HfLoraSettings {
                sessions_dir: args.sessions_dir.clone(),
                control: args.lora_control.clone(),
                rank: args.lora_rank,
                layers: args.lora_layers,
                steps: args.lora_steps.min(1000),
                lr: args.lora_lr,
                include_unrated: args.lora_include_unrated,
                on_session_end: args.online_lora,
            },
            model_info: Arc::new(std::sync::RwLock::new(engine.info())),
            engine: Arc::new(tokio::sync::Mutex::new(engine)),
            lora: Arc::new(Mutex::new(lora)),
            models,
            workspaces: Arc::new(WorkspacePolicy {
                repos: kerno::repos::Repos::new(projects.clone()),
                projects,
                allow_cmd: args.agent_allow_cmd.clone(),
                cmd_timeout: std::time::Duration::from_secs(args.agent_cmd_timeout.max(1)),
                cmd_max_time: seconds_or_unlimited(args.agent_cmd_max_time),
            }),
        })
        .merge(pairing)
        .merge(admin::router(admin.clone()))
        .route_layer(axum::middleware::from_fn_with_state(access.clone(), access::guard))
        .merge(open)
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http());

    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("сервер слухає http://{addr}  (чат: відкрийте цю адресу в браузері)");
    if let Some(banner) = access.banner() {
        println!("{banner}");
    }
    let https = match remote {
        Some(remote) => {
            let options = remote::Options {
                port: args.https_port.or(settings.server.https_port).unwrap_or(8443),
                dir: args.https_dir.clone(),
                ddns_url: settings.server.ddns_url.clone(),
                directory: args.acme_directory.clone(),
                ca: args.acme_ca.clone(),
            };
            let access = access.clone();
            Some(remote.serve(options, app.clone().layer(Extension(access::Public)), move || {
                if let Some(banner) = access.remote_banner() {
                    println!("{banner}");
                }
            })?)
        }
        None => None,
    };
    admin.run();
    let stop = admin.clone();
    let server = axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = shutdown_signal() => {}
                _ = stop.restart_requested() => {}
            }
            jobs.stop_all();
            if let Some(https) = https {
                https.graceful_shutdown(Some(std::time::Duration::from_secs(5)));
            }
        });
    tokio::select! {
        result = std::future::IntoFuture::into_future(server) => result?,
        _ = admin.restart_overdue() => tracing::warn!("не всі з'єднання закрилися вчасно"),
    }
    let restart = admin.stopped().await;
    if let Some(h) = searxng.as_mut() {
        tracing::info!("зупиняю SearXNG…");
        h.stop();
    }
    Ok(restart)
}

/// Ctrl+C або SIGTERM (systemd, kill): сервер завершується акуратно й зупиняє SearXNG.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = term => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_message_is_rejected_not_cut() {
        assert_eq!(checked_message(&"ї".repeat(MAX_MESSAGE)).unwrap().chars().count(), MAX_MESSAGE);
        let err = checked_message(&"}".repeat(MAX_MESSAGE + 1)).unwrap_err().to_string();
        assert!(err.contains("4001"), "{err}");
        assert!(checked_message(" \n").is_err());
    }
}
