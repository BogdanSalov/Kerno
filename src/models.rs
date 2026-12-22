//! Каталог моделей: тека з моделями задається у файлі налаштувань (`kerno.toml`),
//! сервер сканує її й уміє перемикати модель на льоту (`GET /api/models`, `POST /api/models/select`).
//!
//! ```toml
//! # kerno.toml
//! models_dir = "models"        # відносно теки, де лежить kerno.toml
//! default_model = "bitnet-2b"  # необов'язково: що завантажити на старті, якщо немає --checkpoint/--hf-model
//! ```
//!
//! Кожна підтека `models_dir` — окрема модель:
//! - тека Hugging Face (`config.json` з полем `architectures` і `*.safetensors`) — Llama, BitNet, Falcon3-1.58bit;
//! - чекпойнт Kerno від `kerno-train` / `kerno-tools` (`config.json` + `model.safetensors`);
//!   якщо поруч є підтека `draft/` з таким самим чекпойнтом, вона стане draft-моделлю.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::checkpoint;
use crate::hf::{HfModel, HfQuant};
use crate::pool::KeepLoaded;
use crate::pipeline::{EngineConfig, HfOptions};

/// Ім'я вбудованої демо-моделі (невчена гібридна модель, без файлів).
pub const BUILTIN: &str = "(вбудована)";

/// Вміст `kerno.toml`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Settings {
    pub models_dir: Option<PathBuf>,
    pub default_model: Option<String>,
    /// Квантизація готових моделей під час завантаження: auto, none, int8, int4.
    pub hf_quant: Option<HfQuant>,
    /// Ролі моделей: `[models] chat = "...", code = "...", keep_loaded = "auto"`.
    pub models: RoleSettings,
    /// Теки, всередині яких чат може вибрати свій workspace для агента.
    /// Порожньо — будь-яка тека, але лише для чату на комп'ютері із сервером.
    pub workspace_roots: Vec<PathBuf>,
    /// Розділ `[web]`: інтернет-пошук і автозапуск SearXNG.
    pub web: WebSettings,
    /// Розділ `[server]`: доступ з локальної мережі.
    pub server: ServerSettings,
}

/// `[server]` у `kerno.toml`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ServerSettings {
    /// Те саме, що `--lan`. Явний `--host` має пріоритет.
    pub lan: bool,
}

/// `[web]` у `kerno.toml`. Параметри командного рядка мають пріоритет.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct WebSettings {
    /// Те саме, що `--web`.
    pub enabled: bool,
    /// Як запускати SearXNG: auto (venv, потім Docker), venv, docker, off.
    pub searxng: Option<crate::searxng::Mode>,
    pub searxng_url: Option<String>,
    /// Рушії для згенерованого settings.yml SearXNG.
    pub engines: Option<Vec<String>>,
    pub language: Option<String>,
}

/// Розділ `[models]` у kerno.toml.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct RoleSettings {
    /// Модель для розмови (за замовчуванням — `default_model`).
    pub chat: Option<String>,
    /// Модель для коду: запити з diff, кодом, «виправ тест» і агент з --agent-workspace.
    pub code: Option<String>,
    /// Скільки моделей тримати в пам'яті: auto (за вільною RAM), all, one.
    pub keep_loaded: KeepLoaded,
    /// Draft-моделі для speculative decoding: ім'я моделі → ім'я малої моделі з тим самим
    /// токенізатором (з models_dir) або тека. Наприклад:
    /// `drafts = { "Falcon3-7B-Instruct-1.58bit" = "Falcon3-1B-Instruct-1.58bit" }`.
    /// Без запису береться підтека `draft/` теки моделі, якщо вона є.
    pub drafts: std::collections::HashMap<String, String>,
}

impl Settings {
    /// Модель, яку завантажити на старті як розмовну.
    pub fn chat_model(&self) -> Option<&str> {
        self.models.chat.as_deref().or(self.default_model.as_deref())
    }
}

impl Settings {
    /// Читає файл; відносні шляхи рахуються від теки, де він лежить.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).with_context(|| format!("не вдалося прочитати {}", path.display()))?;
        let mut s: Settings = toml::from_str(&raw).with_context(|| format!("помилка у {}", path.display()))?;
        if let Some(d) = &s.models_dir {
            if d.is_relative() {
                let base = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
                s.models_dir = Some(base.join(d));
            }
        }
        let base = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).to_path_buf();
        s.workspace_roots = s.workspace_roots.iter().map(|r| {
            let r = expand_home(r);
            if r.is_relative() { base.join(r) } else { r }
        }).collect();
        Ok(s)
    }
}

/// `~/projects` → `$HOME/projects`.
pub fn expand_home(p: &Path) -> PathBuf {
    match (p.strip_prefix("~"), std::env::var_os("HOME")) {
        (Ok(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => p.to_path_buf(),
    }
}

/// Перевіряє workspace, який чат хоче задати: тека існує і лежить усередині дозволених коренів.
/// Без коренів дозволено будь-яку теку, але лише якщо її вибирають на комп'ютері із сервером (`local`).
pub fn check_workspace(path: &str, roots: &[PathBuf], local: bool) -> Result<PathBuf> {
    let p = expand_home(Path::new(path.trim()));
    anyhow::ensure!(p.is_absolute(), "шлях до workspace має бути абсолютним: {}", p.display());
    let canon = p.canonicalize().with_context(|| format!("тека {} не існує", p.display()))?;
    anyhow::ensure!(canon.is_dir(), "{} — не тека", canon.display());
    if roots.is_empty() {
        anyhow::ensure!(
            local,
            "з іншого пристрою workspace можна вибирати лише в теках workspace_roots з kerno.toml"
        );
        return Ok(canon);
    }
    let ok = roots.iter().filter_map(|r| r.canonicalize().ok()).any(|r| canon.starts_with(&r));
    anyhow::ensure!(
        ok,
        "{} поза дозволеними теками workspace_roots: {}",
        canon.display(),
        roots.iter().map(|r| r.display().to_string()).collect::<Vec<_>>().join(", ")
    );
    Ok(canon)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Готова модель з Hugging Face.
    Hf,
    /// Чекпойнт гібрида Kerno.
    Kerno,
    /// Вбудована невчена модель.
    Builtin,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelEntry {
    pub name: String,
    pub kind: Kind,
    #[serde(skip)]
    pub dir: Option<PathBuf>,
    /// Сумарний розмір файлів ваг.
    pub size_bytes: u64,
    /// Архітектура з config.json (для HF) або короткий опис.
    pub description: String,
}

impl ModelEntry {
    pub fn builtin() -> Self {
        Self {
            name: BUILTIN.into(),
            kind: Kind::Builtin,
            dir: None,
            size_bytes: 0,
            description: "невчена гібридна модель (демонстрація конвеєра)".into(),
        }
    }
}

fn weights_size(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|it| {
            it.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

/// Розпізнає одну теку як модель (None — це не модель).
pub fn inspect(dir: &Path) -> Option<ModelEntry> {
    let name = dir.file_name()?.to_string_lossy().to_string();
    if crate::gguf::is_path(dir) && dir.is_file() {
        return Some(ModelEntry {
            name,
            kind: Kind::Hf,
            dir: Some(dir.to_path_buf()),
            size_bytes: dir.metadata().ok()?.len(),
            description: "GGUF · mmap".into(),
        });
    }
    if !dir.join(checkpoint::CONFIG_FILE).is_file() {
        return None;
    }
    let size_bytes = weights_size(dir);
    if HfModel::looks_like_hf(dir) {
        let arch = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|j| j["architectures"][0].as_str().map(str::to_string))
            .unwrap_or_else(|| "Hugging Face".into());
        let arch = if dir.join(checkpoint::TOKENIZER_FILE).is_file() { arch } else { format!("{arch} · немає tokenizer.json") };
        return Some(ModelEntry { name, kind: Kind::Hf, dir: Some(dir.to_path_buf()), size_bytes, description: arch });
    }
    if dir.join(checkpoint::WEIGHTS_FILE).is_file() {
        let description = match checkpoint::load_config(dir) {
            Ok(c) => format!("гібрид Kerno, d_model {}, шарів {}", c.d_model, c.n_layers),
            Err(_) => "гібрид Kerno".into(),
        };
        return Some(ModelEntry { name, kind: Kind::Kerno, dir: Some(dir.to_path_buf()), size_bytes, description });
    }
    None
}

/// Список моделей у теці (за абеткою) плюс вбудована на початку.
pub fn scan(models_dir: Option<&Path>) -> Vec<ModelEntry> {
    let mut out: Vec<ModelEntry> = models_dir
        .and_then(|d| std::fs::read_dir(d).ok())
        .map(|it| it.filter_map(|e| e.ok()).map(|e| e.path()).filter_map(|p| inspect(&p)).collect())
        .unwrap_or_default();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out.insert(0, ModelEntry::builtin());
    out
}

/// Конфіг рушія для вибраної моделі. LoRA-адаптери кожної моделі лежать окремо: `<adapters_root>/<name>`.
pub fn engine_config(base: &EngineConfig, hf_template: &HfOptions, m: &ModelEntry, adapters_root: &Path) -> EngineConfig {
    let mut c = base.clone();
    c.adapters_dir = adapters_root.join(sanitize(&m.name));
    match m.kind {
        Kind::Builtin => {
            c.checkpoint = None;
            c.draft_checkpoint = None;
            c.hf = None;
            c.adapters_dir = adapters_root.to_path_buf();
        }
        Kind::Kerno => {
            let dir = m.dir.clone().expect("тека моделі");
            let draft = dir.join("draft");
            c.draft_checkpoint = draft.join(checkpoint::CONFIG_FILE).is_file().then_some(draft);
            c.checkpoint = Some(dir);
            c.hf = None;
        }
        Kind::Hf => {
            c.checkpoint = None;
            c.draft_checkpoint = None;
            c.hf = Some(HfOptions { dir: m.dir.clone().expect("тека моделі"), ..hf_template.clone() });
            c.roles.chat_name = m.name.clone();
        }
    }
    c
}

/// Модель для коду з теки моделей: (ім'я, параметри). Має бути готовою моделлю (HF).
pub fn code_model(models_dir: Option<&Path>, name: &str, hf_template: &HfOptions) -> Result<(String, HfOptions)> {
    let m = scan(models_dir)
        .into_iter()
        .find(|m| m.name == name)
        .with_context(|| format!("[models] code = «{name}»: такої моделі немає в models_dir"))?;
    anyhow::ensure!(m.kind == Kind::Hf, "[models] code = «{name}»: потрібна готова модель (HF), а це {:?}", m.kind);
    Ok((m.name.clone(), HfOptions { dir: m.dir.clone().expect("тека моделі"), ..hf_template.clone() }))
}

/// Тека готової моделі за іменем з models_dir або шляхом до теки з config.json.
pub fn hf_dir(models_dir: Option<&Path>, name: &str) -> Result<PathBuf> {
    let p = Path::new(name);
    if p.join("config.json").is_file() || (crate::gguf::is_path(p) && p.is_file()) {
        return Ok(p.to_path_buf());
    }
    let m = scan(models_dir)
        .into_iter()
        .find(|m| m.name == name)
        .with_context(|| format!("моделі «{name}» немає в models_dir"))?;
    anyhow::ensure!(
        m.kind == Kind::Hf,
        "«{name}»: потрібна готова модель (HF), а це {:?}",
        m.kind
    );
    Ok(m.dir.clone().expect("тека моделі"))
}

fn sanitize(name: &str) -> String {
    crate::pipeline::sanitize_user(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_relative_dir() {
        let dir = std::env::temp_dir().join(format!("kerno-models-test-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("models/m1")).unwrap();
        std::fs::write(
            dir.join("kerno.toml"),
            "models_dir = \"models\"\ndefault_model = \"m1\"\nhf_quant = \"int4\"\n\n[models]\ncode = \"m1\"\nkeep_loaded = \"one\"\n",
        )
        .unwrap();
        std::fs::write(dir.join("models/m1/config.json"), r#"{"architectures":["LlamaForCausalLM"]}"#).unwrap();
        std::fs::write(dir.join("models/m1/tokenizer.json"), "{}").unwrap();
        std::fs::create_dir_all(dir.join("models/not-a-model")).unwrap();
        let s = Settings::load(&dir.join("kerno.toml")).unwrap();
        assert_eq!(s.models_dir.as_deref(), Some(dir.join("models").as_path()));
        assert_eq!(s.default_model.as_deref(), Some("m1"));
        assert_eq!(s.chat_model(), Some("m1"));
        assert_eq!(s.hf_quant, Some(HfQuant::Int4));
        assert_eq!(s.models.code.as_deref(), Some("m1"));
        assert_eq!(s.models.keep_loaded, KeepLoaded::One);
        let list = scan(s.models_dir.as_deref());
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].kind, Kind::Builtin);
        assert_eq!(list[1].name, "m1");
        assert_eq!(list[1].kind, Kind::Hf);
        assert_eq!(list[1].description, "LlamaForCausalLM");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn workspace_policy() {
        let dir = std::env::temp_dir().join(format!("kerno-ws-test-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("root/proj")).unwrap();
        std::fs::create_dir_all(dir.join("other")).unwrap();
        let roots = vec![dir.join("root")];
        let proj = dir.join("root/proj");
        assert!(check_workspace(proj.to_str().unwrap(), &roots, false).is_ok());
        assert!(check_workspace(dir.join("other").to_str().unwrap(), &roots, true).is_err());
        assert!(check_workspace(dir.join("root/proj/../../other").to_str().unwrap(), &roots, true).is_err());
        assert!(check_workspace("relative/path", &[], true).is_err());
        assert!(check_workspace(dir.join("other").to_str().unwrap(), &[], true).is_ok());
        assert!(check_workspace(dir.join("other").to_str().unwrap(), &[], false).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
