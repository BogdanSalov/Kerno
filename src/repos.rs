//! Репозиторії GitHub як проєкти: користувач вставляє посилання, сервер завантажує репозиторій у теку
//! проєктів, а за тим самим посиланням потім оновлює його.
//!
//! Нові репозиторії з телефона завантажуються анонімно ([`Login::Anonymous`]): код доступу до Kerno не має
//! відкривати всі приватні репозиторії власника. Оновлюється лише те, що вже є у списку проєктів, тож там вхід власника дозволено.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::Serialize;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::watch;

use crate::projects::{folder_name, Project, Projects};

/// Найдовше завантаження. Коли дані не йдуть хвилину, git зупиняється сам.
const MAX_TIME: Duration = Duration::from_secs(3600);
/// Скільки пам'ятати результат для клієнта, який втратив зв'язок.
const KEEP_RESULT: Duration = Duration::from_secs(120);
const STAGING: &str = ".kerno-clone-";

/// `owner/name` на github.com.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Repo {
    owner: String,
    name: String,
}

impl std::fmt::Display for Repo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.owner, self.name)
    }
}

impl Repo {
    /// Посилання на сам репозиторій: `https://github.com/owner/repo`, те саме без `https://` або адреса для git.
    pub fn parse(link: &str) -> Option<Self> {
        let link = link.trim();
        let path = match link.strip_prefix("git@github.com:") {
            Some(path) => path,
            None => {
                let rest = link.split_once("://").map_or(link, |(scheme, rest)| match scheme.to_ascii_lowercase().as_str() {
                    "https" | "http" | "ssh" => rest,
                    _ => "",
                });
                let (host, path) = rest.split_once('/')?;
                let host = host.rsplit('@').next()?.to_ascii_lowercase();
                if !matches!(host.as_str(), "github.com" | "www.github.com") {
                    return None;
                }
                path
            }
        };
        let path = path.split(['?', '#']).next()?.trim_end_matches('/');
        let (owner, name) = path.split_once('/')?;
        let name = name.strip_suffix(".git").unwrap_or(name);
        let valid = |s: &str, extra: &[u8]| {
            !s.is_empty() && s.len() <= 100 && !s.starts_with('-') && s.bytes().all(|b| b.is_ascii_alphanumeric() || extra.contains(&b))
        };
        // Сторінки самого GitHub теж мають адреси з двох частин.
        const PAGES: &[&str] = &[
            "about", "apps", "collections", "customer-stories", "enterprise", "features", "login", "marketplace", "notifications", "orgs",
            "resources", "search", "security", "settings", "solutions", "sponsors", "topics", "users",
        ];
        let known = valid(owner, b"-_") && valid(name, b"-_.") && name != "." && name != "..";
        (known && !PAGES.contains(&owner.to_ascii_lowercase().as_str())).then(|| Self { owner: owner.into(), name: name.into() })
    }

    /// Прохання відкрити репозиторій: посилання на початку повідомлення або після дієслова («Переглянь https://…»).
    /// Друге значення — що зробити після цього; None, якщо треба лише відкрити.
    pub fn from_message(message: &str) -> Option<(Self, Option<String>)> {
        const OPEN: &[&str] = &["відкри", "завантаж", "клонуй", "склонуй", "онови", "скачай", "стягни", "додай", "open", "clone", "download", "pull", "update"];
        const LOOK: &[&str] = &["перегля", "подиви", "глянь", "поглянь", "поясни", "розкажи", "опиши", "проаналізуй", "перевір", "вивчи", "look", "explain", "review", "describe", "analyze", "check"];
        const FILLER: &[&str] = &["репозиторій", "репо", "проєкт", "проект", "цей", "мені", "будь", "ласка", "github", "з", "please", "the", "this", "repo", "repository", "project"];
        let clean = |word: &str| word.trim_matches(|c: char| "<>()[]«»\"'`,;:!?.".contains(c)).to_owned();
        let mut links = message.split_whitespace().filter_map(|w| {
            let link = clean(w);
            Self::parse(&link).map(|repo| (repo, link))
        });
        let (repo, link) = links.next()?;
        // Кілька посилань — це радше запитання про них, ніж прохання щось завантажити.
        if links.next().is_some() {
            return None;
        }
        let at = message.find(&link)?;
        let (before, after) = (message[..at].trim_end_matches(['<', '(', '[', '«', '"', '\'', '`']), &message[at + link.len()..]);
        let after = after.trim_start_matches(['>', ')', ']', '»', '"', '\'', '`']);
        if before.trim().is_empty() {
            let task = after.trim_start_matches(|c: char| c.is_whitespace() || ".,:;-–—".contains(c)).trim();
            return Some((repo.clone(), (!task.is_empty()).then(|| format!("У репозиторії {}: {task}", repo.name))));
        }
        let rest = format!("{before} {after}").to_lowercase();
        let words: Vec<String> = rest.split_whitespace().map(clean).filter(|w| !w.is_empty()).collect();
        let is = |word: &str, starts: &[&str]| starts.iter().any(|s| word.starts_with(s));
        let first = words.first()?;
        if !is(first, OPEN) && !is(first, LOOK) {
            return None;
        }
        if words.iter().all(|w| is(w, OPEN) || FILLER.contains(&w.as_str())) {
            return Some((repo, None));
        }
        let named = before.split_whitespace().last().is_some_and(|w| is(&w.to_lowercase(), &["репо", "проєкт", "проект", "repo", "project"]));
        let name = if named { repo.name.clone() } else { format!("репозиторій {}", repo.name) };
        Some((repo, Some(format!("{before}{name}{after}").trim().to_owned())))
    }

    pub fn url(&self) -> String {
        format!("https://github.com/{self}")
    }

    /// Звідки завантажено проєкт: `origin` з його `.git/config`.
    pub(crate) fn of(dir: &Path) -> Option<Self> {
        let config = std::fs::read_to_string(dir.join(".git/config")).ok()?;
        let mut origin = false;
        for line in config.lines().map(str::trim) {
            if line.starts_with('[') {
                origin = line == "[remote \"origin\"]";
            } else if let Some((key, value)) = line.split_once('=').filter(|_| origin) {
                if key.trim() == "url" {
                    return Self::parse(value.trim().trim_matches('"'));
                }
            }
        }
        None
    }

    fn same(&self, other: &str) -> bool {
        self.to_string().eq_ignore_ascii_case(other)
    }
}

/// Чи схоже введене на адресу, а не на назву нового проєкту.
pub fn looks_like_link(text: &str) -> bool {
    let text = text.trim().to_ascii_lowercase();
    text.contains("://") || ["github.com/", "www.github.com/", "git@"].iter().any(|s| text.starts_with(s))
}

/// Чиїм входом у GitHub користується git.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Login {
    /// Налаштування git і профіль gh власника комп'ютера.
    Owner,
    /// Без жодних збережених паролів і ключів: видно лише публічне.
    Anonymous,
}

/// Відкритий репозиторій.
#[derive(Clone, Debug, Serialize)]
pub struct Opened {
    #[serde(flatten)]
    pub project: Project,
    /// Що сталося, готовий текст для чату.
    pub message: String,
}

#[derive(Clone, Debug)]
pub enum Progress {
    Running(String),
    Done(Result<Opened, String>, Instant),
}

type Report = Arc<watch::Sender<Progress>>;

/// Завантаження й оновлення. Вони належать серверу: якщо телефон заснув, робота триває,
/// а повторний запит приєднується до неї.
#[derive(Clone)]
pub struct Repos {
    projects: Projects,
    running: Arc<Mutex<HashMap<String, watch::Receiver<Progress>>>>,
    /// Тека замість github.com (для тестів).
    mirror: Option<PathBuf>,
}

impl Repos {
    pub fn new(projects: Projects) -> Self {
        Self { projects, running: Arc::default(), mirror: None }
    }

    /// Відкриває репозиторій: новий завантажує, наявний оновлює.
    /// Якщо `wait` мине раніше, повертає `Progress::Running`, а робота триває далі.
    pub async fn open(&self, repo: Repo, login: Login, wait: Option<Duration>) -> Progress {
        let this = self.clone();
        self.join(format!("{login:?} {}", repo.to_string().to_lowercase()), wait, move |report| async move { this.open_now(&repo, login, &report).await }).await
    }

    /// Оновлює проєкт, завантажений з GitHub.
    pub async fn update(&self, project: Project, dir: PathBuf, wait: Option<Duration>) -> Progress {
        let this = self.clone();
        self.join(format!("update {}", dir.display()), wait, move |report| async move {
            let message = this.pull(&project, &dir, &report).await?;
            Ok(Opened { project, message })
        }).await
    }

    async fn join<F>(&self, key: String, wait: Option<Duration>, work: impl FnOnce(Report) -> F) -> Progress
    where
        F: std::future::Future<Output = Result<Opened>> + Send + 'static,
    {
        let mut state = {
            let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
            running.retain(|_, state| !matches!(&*state.borrow(), Progress::Done(_, at) if at.elapsed() > KEEP_RESULT));
            running.entry(key.clone()).or_insert_with(|| {
                let (tx, rx) = watch::channel(Progress::Running("Звертаюся до GitHub…".into()));
                let tx = Arc::new(tx);
                let task = tokio::spawn(work(tx.clone()));
                tokio::spawn(async move {
                    let result = match task.await {
                        Ok(result) => result.map_err(|e| e.to_string()),
                        Err(_) => Err("роботу з репозиторієм перервано".into()),
                    };
                    tx.send_replace(Progress::Done(result, Instant::now()));
                });
                rx
            }).clone()
        };
        let done = state.wait_for(|s| matches!(s, Progress::Done(..)));
        let finished = match wait {
            Some(wait) => tokio::time::timeout(wait, done).await.is_ok(),
            None => done.await.is_ok(),
        };
        if finished {
            // Результат отримано: наступний запит знову звернеться до GitHub.
            self.running.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
        }
        let result = state.borrow().clone();
        result
    }

    fn find(&self, repo: &Repo) -> Option<Project> {
        self.projects.list().into_iter().find(|p| p.repo.as_deref().is_some_and(|r| repo.same(r)))
    }

    async fn open_now(&self, repo: &Repo, login: Login, report: &Report) -> Result<Opened> {
        if let Some(project) = self.find(repo) {
            let dir = self.projects.resolve(&project.workspace, true)?;
            // Без інтернету чи з власними змінами проєкт усе одно можна відкрити.
            let message = match self.pull(&project, &dir, report).await {
                Ok(message) => message,
                Err(e) => format!("Відкрито проєкт «{}», але оновити його не вдалося: {e}", project.name),
            };
            return Ok(Opened { project, message });
        }
        let root = &self.projects.root;
        std::fs::create_dir_all(root).with_context(|| format!("не вдалося створити теку проєктів {}", root.display()))?;
        remove_abandoned(root);
        // Недовантажений репозиторій не має з'явитися у списку проєктів.
        let staging = tempfile::Builder::new().prefix(STAGING).tempdir_in(root)?;
        let target = staging.path().join("repo");
        report.send_replace(Progress::Running(format!("Завантажую {repo}…")));
        let mut git = self.git(login, staging.path());
        git.args(["clone", "--progress", "--origin", "origin", "--", &repo.url()]).arg(&target);
        run(git, Some((report, format!("Завантажую {repo}")))).await.map_err(|e| anyhow::anyhow!(clone_error(&e, repo, login)))?;

        let full = format!("{}-{}", repo.owner, repo.name);
        let names = [folder_name(&repo.name).unwrap_or_else(|_| full.clone()), full];
        let name = names.iter().find(|n| root.join(n).symlink_metadata().is_err())
            .with_context(|| format!("теки «{}» і «{}» уже зайняті іншими проєктами", names[0], names[1]))?;
        std::fs::rename(&target, root.join(name)).with_context(|| format!("не вдалося створити проєкт «{name}»"))?;
        Ok(Opened {
            message: format!("Завантажено {repo}. Проєкт «{name}» готовий до роботи."),
            project: Project { name: name.clone(), workspace: name.clone(), repo: Some(repo.to_string()) },
        })
    }

    /// Додає нові коміти з GitHub. Власних змін і комітів не чіпає.
    async fn pull(&self, project: &Project, dir: &Path, report: &Report) -> Result<String> {
        let name = &project.name;
        anyhow::ensure!(Repo::of(dir).is_some(), "проєкт «{name}» завантажено не з GitHub");
        report.send_replace(Progress::Running(format!("Оновлюю «{name}»…")));
        let git = |args: &[&str]| {
            let mut git = self.git(Login::Owner, dir);
            git.arg("-C").arg(dir).args(args);
            git
        };
        let before = run(git(&["rev-parse", "HEAD"]), None).await.unwrap_or_default();
        run(git(&["-c", "pull.rebase=false", "pull", "--ff-only", "--progress"]), Some((report, format!("Оновлюю «{name}»")))).await
            .map_err(|e| anyhow::anyhow!(pull_error(&e)))?;
        let after = run(git(&["rev-parse", "HEAD"]), None).await.unwrap_or_default();
        if before == after {
            return Ok(format!("У проєкті «{name}» уже найновіша версія з GitHub."));
        }
        let count = run(git(&["rev-list", "--count", &format!("{}..{}", before.trim(), after.trim())]), None).await.unwrap_or_default();
        Ok(match count.trim() {
            "" => format!("Проєкт «{name}» оновлено з GitHub."),
            n => format!("Проєкт «{name}» оновлено з GitHub. Нових комітів: {n}."),
        })
    }

    /// `git`, який ніколи нічого не питає. `home` — тека без налаштувань для анонімного режиму.
    fn git(&self, login: Login, home: &Path) -> Command {
        let mut git = Command::new("git");
        // Повідомлення про помилки розбираємо англійською.
        git.env("LC_ALL", "C").env("GIT_TERMINAL_PROMPT", "0").env("GIT_ASKPASS", "").env("GCM_INTERACTIVE", "never").env("GIT_LFS_SKIP_SMUDGE", "1");
        for key in ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"] {
            git.env_remove(key);
        }
        let mut protocols = match login {
            Login::Owner => {
                git.args(["-c", "credential.https://github.com.helper=!gh auth git-credential"]);
                "https:ssh"
            }
            Login::Anonymous => {
                // Без HOME немає ні ~/.gitconfig, ні ~/.netrc, ні ключів SSH.
                git.args(["-c", "credential.helper="]).env("HOME", home).env("XDG_CONFIG_HOME", home).env("GIT_CONFIG_GLOBAL", if cfg!(windows) { "NUL" } else { "/dev/null" });
                for key in ["GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS", "GIT_SSH", "GIT_SSH_COMMAND", "SSH_AUTH_SOCK"] {
                    git.env_remove(key);
                }
                // У Windows системні налаштування git містять сертифікати для HTTPS.
                if !cfg!(windows) {
                    git.env("GIT_CONFIG_NOSYSTEM", "1");
                }
                "https"
            }
        };
        if let Some(mirror) = &self.mirror {
            git.arg("-c").arg(format!("url.file://{}/.insteadOf=https://github.com/", mirror.display()));
            protocols = "file";
        }
        git.env("GIT_ALLOW_PROTOCOL", protocols);
        git.args(["-c", "submodule.recurse=false", "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=60"]);
        git
    }
}

/// Прибирає недовантажене, що лишилося після аварійного завершення сервера.
fn remove_abandoned(root: &Path) {
    for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let old = entry.metadata().and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|age| age > 2 * MAX_TIME));
        if old && entry.file_name().to_string_lossy().starts_with(STAGING) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// Виконує git і повертає його stdout; помилка — це stderr.
async fn run(mut git: Command, progress: Option<(&Report, String)>) -> Result<String, String> {
    let mut child = git.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true).spawn().map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => "git: not installed".to_owned(),
        _ => e.to_string(),
    })?;
    let (Some(mut stdout), Some(mut stderr)) = (child.stdout.take(), child.stderr.take()) else { return Err("git: no output".into()) };
    let errors = async {
        let (mut all, mut line, mut buffer) = (String::new(), Vec::new(), [0; 4096]);
        while let Ok(n @ 1..) = stderr.read(&mut buffer).await {
            for &byte in &buffer[..n] {
                // Відсотки git переписує в тому самому рядку через \r.
                if !matches!(byte, b'\r' | b'\n') {
                    line.push(byte);
                    continue;
                }
                let text = String::from_utf8_lossy(&line).into_owned();
                line.clear();
                match (percent(&text), &progress) {
                    (Some(percent), Some((report, what))) => {
                        report.send_replace(Progress::Running(format!("{what}: {percent}")));
                    }
                    (None, _) if all.len() < 16 * 1024 => all += &format!("{text}\n"),
                    _ => {}
                }
            }
        }
        all + &String::from_utf8_lossy(&line)
    };
    let mut output = String::new();
    let work = async {
        let (errors, _) = tokio::join!(errors, stdout.read_to_string(&mut output));
        (errors, child.wait().await)
    };
    let (errors, status) = tokio::time::timeout(MAX_TIME, work).await.map_err(|_| "Operation timed out".to_owned())?;
    match status {
        Ok(status) if status.success() => Ok(output),
        _ => Err(errors),
    }
}

/// `Receiving objects:  45% (450/1000)` → «45%».
fn percent(line: &str) -> Option<String> {
    let (stage, rest) = line.trim_start_matches("remote: ").split_once(':')?;
    let percent = rest.trim_start().split_once('%')?.0.parse::<u8>().ok()?;
    Some(match stage {
        "Receiving objects" => format!("{percent}%"),
        "Resolving deltas" | "Updating files" => format!("розпаковую, {percent}%"),
        "Counting objects" | "Compressing objects" => "GitHub готує файли".into(),
        _ => return None,
    })
}

/// Причини, спільні для завантаження й оновлення.
fn common_error(stderr: &str) -> String {
    let has = |parts: &[&str]| parts.iter().any(|p| stderr.contains(p));
    if has(&["git: not installed"]) {
        "на комп'ютері із сервером немає git. Встановіть його й спробуйте ще раз".into()
    } else if has(&["No space left", "Disk quota"]) {
        "на комп'ютері із сервером закінчилося місце на диску".into()
    } else if has(&["Could not resolve host", "Failed to connect", "Couldn't connect", "timed out", "Operation too slow", "early EOF", "Connection reset", "unable to access"]) {
        "немає зв'язку з GitHub. Перевірте інтернет на комп'ютері із сервером і спробуйте ще раз".into()
    } else {
        // Адреси не показуємо: у них може бути токен.
        tracing::debug!("git: {stderr}");
        match stderr.lines().rev().find(|l| l.starts_with("fatal: ") || l.starts_with("error: ")) {
            Some(line) if !line.contains("://") => format!("git повідомив «{}»", line.trim()),
            _ => "git завершився з помилкою".into(),
        }
    }
}

fn no_access(stderr: &str) -> bool {
    ["could not read Username", "could not read Password", "Authentication failed", "not found", "returned error: 401", "returned error: 403", "Permission denied (publickey"].iter().any(|p| stderr.contains(p))
}

fn clone_error(stderr: &str, repo: &Repo, login: Login) -> String {
    match login {
        _ if !no_access(stderr) => common_error(stderr),
        Login::Owner => format!("репозиторію {repo} немає або до нього немає доступу. Перевірте посилання, а для приватного увійдіть у GitHub на цьому комп'ютері: gh auth login"),
        Login::Anonymous => format!("репозиторію {repo} немає або він приватний. З іншого пристрою можна завантажити лише публічний. Приватний відкрийте один раз у чаті на комп'ютері з Kerno, і він з'явиться у списку проєктів і тут"),
    }
}

fn pull_error(stderr: &str) -> String {
    let has = |parts: &[&str]| parts.iter().any(|p| stderr.contains(p));
    if has(&["would be overwritten", "unmerged files", "not concluded your merge"]) {
        "у ньому є незбережені зміни в тих самих файлах, що змінилися на GitHub. Закомітьте або скасуйте їх".into()
    } else if has(&["Not possible to fast-forward", "Need to specify how to reconcile", "divergent"]) {
        "у ньому є власні коміти, яких немає на GitHub. Об'єднайте їх через git на комп'ютері".into()
    } else if has(&["no tracking information", "not currently on a branch", "no such ref was fetched"]) {
        "його поточної гілки немає на GitHub".into()
    } else if no_access(stderr) {
        "немає доступу до репозиторію. Увійдіть у GitHub на комп'ютері з Kerno: gh auth login".into()
    } else {
        common_error(stderr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo(name: &str) -> Repo {
        Repo::parse(&format!("https://github.com/{name}")).unwrap()
    }

    #[test]
    fn only_links_to_a_repository_are_accepted() {
        for link in [
            "https://github.com/acme/app", "http://www.GitHub.com/acme/app/", "github.com/acme/app.git", "git@github.com:acme/app.git",
            "https://github.com/acme/app?tab=readme-ov-file#install", "https://user:token@github.com/acme/app", "ssh://git@github.com/acme/app.git",
        ] {
            assert_eq!(Repo::parse(link).map(|r| r.to_string()).as_deref(), Some("acme/app"), "{link}");
        }
        for link in [
            "https://github.com/acme", "https://github.com/acme/app/issues/4", "https://github.com/acme/app/tree/dev", "https://github.com/settings/profile",
            "https://github.com.evil.org/acme/app", "https://evil.org/github.com/acme/app", "file:///github.com/acme/app", "https://github.com/acme/..",
            "https://github.com/--upload-pack=x/app", "https://github.com/acme/-x", "ext::sh -c x", "app", "",
        ] {
            assert_eq!(Repo::parse(link), None, "{link}");
        }
        assert!(looks_like_link("https://gitlab.com/a/b") && looks_like_link("GitHub.com/a") && !looks_like_link("Мій сайт: v1/2"));
    }

    #[test]
    fn a_message_opens_a_repository_only_when_asked() {
        let task = |m: &str| Repo::from_message(m).map(|(r, task)| (r.to_string(), task));
        let app = |task: Option<&str>| Some(("acme/app".to_owned(), task.map(str::to_owned)));
        assert_eq!(task("https://github.com/acme/app"), app(None));
        assert_eq!(task("Відкрий, будь ласка, репозиторій <https://github.com/acme/app>."), app(None));
        assert_eq!(task("онови github.com/acme/app"), app(None));
        assert_eq!(task("https://github.com/acme/app\nПоясни, як він працює"), app(Some("У репозиторії app: Поясни, як він працює")));
        assert_eq!(task("Переглянь https://github.com/acme/app"), app(Some("Переглянь репозиторій app")));
        assert_eq!(task("Відкрий репозиторій https://github.com/acme/app і знайди помилки"), app(Some("Відкрий репозиторій app і знайди помилки")));
        for other in [
            "Привіт", "Чим https://github.com/acme/app кращий за інші?", "Порівняй https://github.com/acme/app і https://github.com/acme/lib",
            "https://github.com/acme/app/pull/4", "https://github.com/acme/app https://github.com/acme/lib",
        ] {
            assert_eq!(task(other), None, "{other}");
        }
    }

    fn sh(dir: &Path, args: &[&str]) {
        let ok = std::process::Command::new("git").arg("-C").arg(dir)
            .args(["-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main"])
            .args(args).output().unwrap();
        assert!(ok.status.success(), "{args:?}: {}", String::from_utf8_lossy(&ok.stderr));
    }

    fn commit(dir: &Path, file: &str, text: &str) {
        std::fs::write(dir.join(file), text).unwrap();
        sh(dir, &["add", "."]);
        sh(dir, &["commit", "-qm", text]);
    }

    /// «GitHub» у теці: acme/app з одним комітом.
    fn setup(dir: &Path) -> (Repos, PathBuf) {
        let source = dir.join("github/acme/app");
        std::fs::create_dir_all(&source).unwrap();
        sh(&source, &["init", "-q"]);
        commit(&source, "a.txt", "one");
        let mut repos = Repos::new(Projects { root: dir.join("projects"), extra: vec![dir.join("code")] });
        repos.mirror = Some(dir.join("github"));
        (repos, source)
    }

    async fn open(repos: &Repos, name: &str, login: Login) -> Result<Opened, String> {
        match repos.open(repo(name), login, None).await {
            Progress::Done(result, _) => result,
            running => panic!("{running:?}"),
        }
    }

    #[tokio::test]
    async fn the_same_link_downloads_once_and_then_updates() {
        let dir = tempfile::tempdir().unwrap();
        let (repos, source) = setup(dir.path());
        let opened = open(&repos, "acme/app", Login::Anonymous).await.unwrap();
        assert_eq!(opened.project, Project { name: "app".into(), workspace: "app".into(), repo: Some("acme/app".into()) });
        let copy = dir.path().join("projects/app");
        assert_eq!(std::fs::read_to_string(copy.join("a.txt")).unwrap(), "one");
        assert_eq!(repos.projects.list(), std::slice::from_ref(&opened.project));
        assert_eq!(std::fs::read_dir(dir.path().join("projects")).unwrap().count(), 1);

        assert!(open(&repos, "Acme/App", Login::Anonymous).await.unwrap().message.contains("найновіша"));
        commit(&source, "a.txt", "two");
        commit(&source, "b.txt", "three");
        std::fs::write(copy.join("mine.txt"), "моє").unwrap();
        let updated = open(&repos, "acme/app", Login::Anonymous).await.unwrap();
        assert!(updated.message.contains("комітів: 2"), "{}", updated.message);
        assert_eq!(std::fs::read_to_string(copy.join("a.txt")).unwrap(), "two");
        assert!(copy.join("mine.txt").exists());
    }

    #[tokio::test]
    async fn local_work_survives_an_update() {
        let dir = tempfile::tempdir().unwrap();
        let (repos, source) = setup(dir.path());
        let project = open(&repos, "acme/app", Login::Owner).await.unwrap().project;
        let copy = dir.path().join("projects/app");
        std::fs::write(copy.join("a.txt"), "незбережене").unwrap();
        commit(&source, "a.txt", "two");
        let Progress::Done(Err(error), _) = repos.update(project.clone(), copy.clone(), None).await else { panic!() };
        assert!(error.contains("незбережені зміни"), "{error}");
        assert_eq!(std::fs::read_to_string(copy.join("a.txt")).unwrap(), "незбережене");
        commit(&copy, "a.txt", "mine");
        let opened = open(&repos, "acme/app", Login::Owner).await.unwrap();
        assert!(opened.message.contains("власні коміти"), "{}", opened.message);
        assert_eq!(std::fs::read_to_string(copy.join("a.txt")).unwrap(), "mine");
    }

    #[tokio::test]
    async fn a_failed_download_leaves_nothing_and_names_do_not_clash() {
        let dir = tempfile::tempdir().unwrap();
        let (repos, _) = setup(dir.path());
        assert!(open(&repos, "acme/missing", Login::Anonymous).await.is_err());
        assert_eq!(std::fs::read_dir(dir.path().join("projects")).unwrap().count(), 0);
        repos.projects.create("app").unwrap();
        assert_eq!(open(&repos, "acme/app", Login::Anonymous).await.unwrap().project.name, "acme-app");
        // Репозиторій, який користувач клонував сам, повторно не завантажується.
        std::fs::create_dir_all(dir.path().join("code")).unwrap();
        std::fs::rename(dir.path().join("projects/acme-app"), dir.path().join("code/mine")).unwrap();
        let found = open(&repos, "acme/app", Login::Anonymous).await.unwrap();
        assert_eq!(found.project.name, "mine");
    }

    #[tokio::test]
    async fn a_repeated_request_joins_the_same_download() {
        let dir = tempfile::tempdir().unwrap();
        let (repos, _) = setup(dir.path());
        assert!(matches!(repos.open(repo("acme/app"), Login::Owner, Some(Duration::ZERO)).await, Progress::Running(_)));
        // Приєдналися саме до завантаження, а не почали оновлення.
        let opened = open(&repos, "acme/app", Login::Owner).await.unwrap();
        assert!(opened.message.starts_with("Завантажено"), "{}", opened.message);
    }

    #[test]
    fn errors_explain_what_to_do_and_hide_addresses() {
        let private = "remote: Repository not found.\nfatal: repository 'https://github.com/acme/app/' not found";
        assert!(clone_error(private, &repo("acme/app"), Login::Anonymous).contains("лише публічний"));
        assert!(clone_error(private, &repo("acme/app"), Login::Owner).contains("gh auth login"));
        assert!(pull_error("fatal: unable to access 'https://t0ken@github.com/a/b/': Could not resolve host: github.com").contains("інтернет"));
        assert!(!pull_error("fatal: weird 'https://t0ken@github.com/a/b/'").contains("t0ken"));
        assert_eq!(percent("Receiving objects:  45% (450/1000), 1.2 MiB | 1 MiB/s").as_deref(), Some("45%"));
        assert_eq!(percent("fatal: x"), None);
    }

    /// Питає в git пароль до GitHub; викликається з окремого процесу з налаштуваннями «власника».
    #[tokio::test]
    #[ignore]
    async fn print_credentials() {
        let empty = tempfile::tempdir().unwrap();
        let repos = Repos::new(Projects { root: empty.path().into(), extra: vec![] });
        let ask = empty.path().join("ask");
        std::fs::write(&ask, "protocol=https\nhost=github.com\n\n").unwrap();
        for login in [Login::Owner, Login::Anonymous] {
            let mut git = repos.git(login, empty.path());
            let output = git.args(["credential", "fill"]).stdin(std::fs::File::open(&ask).unwrap()).output().await.unwrap();
            println!("{login:?} знає пароль: {}", String::from_utf8_lossy(&output.stdout).contains("password=s3cret"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn another_device_never_uses_the_owners_login() {
        let home = tempfile::tempdir().unwrap();
        std::fs::write(home.path().join(".git-credentials"), "https://me:s3cret@github.com\n").unwrap();
        std::fs::write(home.path().join(".gitconfig"), "[credential]\n\thelper = store\n").unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "repos::tests::print_credentials", "--ignored", "--nocapture"])
            .env("HOME", home.path()).env_remove("XDG_CONFIG_HOME").env_remove("GIT_CONFIG_GLOBAL").output().unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("Owner знає пароль: true") && text.contains("Anonymous знає пароль: false"), "{text}");
    }
}
