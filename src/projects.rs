//! Проєкти за назвою: користувач створює «Мій сайт», а де лежить тека, вирішує сервер.
//!
//! Нові проєкти з'являються в `workspace_root` з kerno.toml. Клієнт називає їх просто за ім'ям теки;
//! абсолютні шляхи потрібні лише для тек поза `workspace_root`.

use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result};
use serde::Serialize;

use crate::models::expand_home;
use crate::repos::Repo;

/// Тека проєктів, якщо її не задано: поруч із kerno.toml.
pub const DEFAULT_ROOT: &str = "projects";

/// Найдовша назва теки в байтах (файлові системи дозволяють 255).
const MAX_NAME: usize = 200;

/// Проєкт у списку для користувача.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Project {
    pub name: String,
    /// Що надсилати в полі `workspace`: назва або шлях, якщо тека поза `workspace_root`.
    pub workspace: String,
    /// `owner/repo`, якщо проєкт завантажено з GitHub: такий можна оновити.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
}

/// Де лежать проєкти і які теки можна вибрати.
#[derive(Clone, Debug)]
pub struct Projects {
    /// Тут сервер створює нові проєкти.
    pub root: PathBuf,
    /// Додаткові дозволені теки (`workspace_roots`).
    pub extra: Vec<PathBuf>,
}

impl Projects {
    /// Створює порожню теку проєкту. Наявний проєкт не чіпає.
    pub fn create(&self, name: &str) -> Result<Project> {
        let name = folder_name(name)?;
        std::fs::create_dir_all(&self.root).with_context(|| format!("не вдалося створити теку проєктів {}", self.root.display()))?;
        match std::fs::create_dir(self.root.join(&name)) {
            Ok(()) => Ok(Project { workspace: name.clone(), name, repo: None }),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                anyhow::bail!("проєкт «{name}» уже є: виберіть його у списку або дайте іншу назву")
            }
            Err(e) => Err(e).with_context(|| format!("не вдалося створити проєкт «{name}»")),
        }
    }

    /// Підтеки `workspace_root` і `workspace_roots`, за абеткою.
    pub fn list(&self) -> Vec<Project> {
        let mut found: Vec<Project> = Vec::new();
        let mut seen = Vec::new();
        let roots: Vec<PathBuf> = std::iter::once(&self.root).chain(&self.extra).filter_map(|r| r.canonicalize().ok()).collect();
        for (i, root) in roots.iter().enumerate() {
            for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
                let Ok(name) = entry.file_name().into_string() else { continue };
                let Ok(path) = entry.path().canonicalize() else { continue };
                // Посилання назовні та самі корені — не проєкти.
                if name.starts_with('.') || !path.is_dir() || !path.starts_with(root) || roots.contains(&path) || seen.contains(&path) {
                    continue;
                }
                let own = i == 0 && folder_name(&name).is_ok_and(|n| n == name);
                let workspace = if own { name.clone() } else { path.display().to_string() };
                // Однойменні проєкти з різних тек мають відрізнятися у списку.
                let name = match root.file_name() {
                    Some(parent) if found.iter().any(|p| p.name == name) => format!("{name} ({})", parent.to_string_lossy()),
                    _ => name,
                };
                let repo = Repo::of(&path).map(|r| r.to_string());
                seen.push(path);
                found.push(Project { name, workspace, repo });
            }
        }
        found.sort_by_cached_key(|p| p.name.to_lowercase());
        found
    }

    /// Тека для `workspace` з чату: назва проєкту або абсолютний шлях усередині дозволених тек.
    /// Без `workspace_roots` на комп'ютері із сервером (`local`) дозволено будь-який шлях.
    pub fn resolve(&self, workspace: &str, local: bool) -> Result<PathBuf> {
        let path = expand_home(Path::new(workspace.trim()));
        if path.is_relative() {
            let mut parts = path.components();
            anyhow::ensure!(
                matches!((parts.next(), parts.next()), (Some(Component::Normal(_)), None)) && !workspace.trim().starts_with('.'),
                "«{}» — не назва проєкту",
                workspace.trim()
            );
            let missing = || format!("проєкту «{}» немає на сервері: виберіть інший або створіть новий", workspace.trim());
            let dir = self.root.join(&path).canonicalize().with_context(missing)?;
            anyhow::ensure!(dir.is_dir() && dir.starts_with(self.root.canonicalize()?), missing());
            return Ok(dir);
        }
        let dir = path.canonicalize().with_context(|| format!("тека {} не існує", path.display()))?;
        anyhow::ensure!(dir.is_dir(), "{} — не тека", dir.display());
        let inside = std::iter::once(&self.root).chain(&self.extra).filter_map(|r| r.canonicalize().ok()).any(|r| dir.starts_with(r));
        anyhow::ensure!(
            inside || (local && self.extra.is_empty()),
            "тека {} недоступна в чаті: виберіть проєкт зі списку або додайте її в workspace_roots у kerno.toml",
            dir.display()
        );
        Ok(dir)
    }
}

/// Назва теки з того, що ввів користувач: службові символи стають пробілами.
pub(crate) fn folder_name(name: &str) -> Result<String> {
    let clean: String = name.chars().map(|c| if c.is_control() || "/\\:*?\"<>|".contains(c) { ' ' } else { c }).collect();
    let clean = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    let clean = clean.trim_start_matches(['.', '~', '-', ' ']).trim_end_matches(['.', ' ']).to_owned();
    anyhow::ensure!(clean.chars().any(char::is_alphanumeric), "введіть назву проєкту");
    anyhow::ensure!(clean.len() <= MAX_NAME, "задовга назва проєкту");
    Ok(clean)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn projects(dir: &Path, extra: &[&str]) -> Projects {
        Projects { root: dir.join("projects"), extra: extra.iter().map(|r| dir.join(r)).collect() }
    }

    #[test]
    fn created_by_name_and_found_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let p = projects(dir.path(), &[]);
        assert!(p.list().is_empty());
        let site = p.create("  Мій сайт: v1/2 ").unwrap();
        assert_eq!(site, Project { name: "Мій сайт v1 2".into(), workspace: "Мій сайт v1 2".into(), repo: None });
        // Телефон у мережі (local = false) теж працює з ним без налаштувань.
        let path = p.resolve(&site.workspace, false).unwrap();
        assert_eq!(path, dir.path().canonicalize().unwrap().join("projects/Мій сайт v1 2"));
        std::fs::write(path.join("a.txt"), "1").unwrap();
        assert!(p.create("Мій сайт v1 2").unwrap_err().to_string().contains("уже є"));
        assert!(path.join("a.txt").exists());
        assert_eq!(p.list(), [site]);
    }

    #[test]
    fn names_never_leave_the_root() {
        let dir = tempfile::tempdir().unwrap();
        let p = projects(dir.path(), &[]);
        std::fs::create_dir(dir.path().join("secret")).unwrap();
        assert_eq!(p.create("../../etc").unwrap().name, "etc");
        for bad in ["", "..", " / ", "~", "...", &"я".repeat(150)] {
            assert!(p.create(bad).is_err(), "{bad}");
        }
        for bad in ["..", ".", "../secret", "etc/../../secret", "немає"] {
            assert!(p.resolve(bad, true).is_err(), "{bad}");
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.path().join("secret"), p.root.join("link")).unwrap();
            assert!(p.resolve("link", false).is_err());
            assert_eq!(p.list().len(), 1);
        }
    }

    #[test]
    fn paths_outside_the_root_follow_workspace_roots() {
        let dir = tempfile::tempdir().unwrap();
        for d in ["code/app", "code/site", "other", "projects/app"] {
            std::fs::create_dir_all(dir.path().join(d)).unwrap();
        }
        let path = |p: &str| dir.path().canonicalize().unwrap().join(p).display().to_string();
        let open = projects(dir.path(), &[]);
        assert!(open.resolve(&path("other"), true).is_ok());
        assert!(open.resolve(&path("other"), false).is_err());
        assert!(open.resolve(&path("projects/app"), false).is_ok());

        let limited = projects(dir.path(), &["code"]);
        assert!(limited.resolve(&path("code/app"), false).is_ok());
        assert!(limited.resolve(&path("other"), true).is_err());
        assert!(limited.resolve(&path("code/app/../../other"), true).is_err());
        let list: Vec<_> = limited.list().into_iter().map(|p| (p.name, p.workspace)).collect();
        assert_eq!(list, [("app".into(), "app".into()), ("app (code)".into(), path("code/app")), ("site".to_string(), path("code/site"))]);
    }
}
