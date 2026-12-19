//! Інструменти агента для розробки коду в одному проєкті (`--agent-workspace DIR`).
//!
//! - `code_tree`: структура проєкту без `target/`, `node_modules/`, `.git` тощо;
//! - `code_search`: пошук рядка або регулярного виразу, результат «файл:рядок: текст»;
//! - `code_read`: файл з номерами рядків, шматками;
//! - `code_edit`: заміна унікального фрагмента (або створення файлу); показує diff і
//!   виконується лише після підтвердження користувача;
//! - `run`: команда з білого списку (cargo test, pytest, git diff…), без shell, з тайм-аутом.
//!
//! Агент не бачить нічого поза текою проєкту: шляхи лише відносні, без `..`, без прихованих
//! файлів (`.env`, `.git`), а символьні посилання назовні відкидаються.

use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::Serialize;

/// Теки, які не показуються й не обшукуються.
const SKIP_DIRS: &[&str] = &[
    "target",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    "venv",
    "data",
    "models",
];
const MAX_READ_LINES: usize = 80;
const MAX_MATCHES: usize = 40;
const MAX_SEARCH_FILE: u64 = 1024 * 1024;
const MAX_EDIT_FILE: usize = 1024 * 1024;

/// Команди, дозволені за замовчуванням (префікси argv).
pub const DEFAULT_ALLOW: &[&str] = &[
    "cargo check",
    "cargo build",
    "cargo test",
    "cargo clippy",
    "cargo fmt --check",
    "python -m pytest",
    "python3 -m pytest",
    "pytest",
    "npm test",
    "npm run test",
    "npm run lint",
    "npm run build",
    "go build",
    "go test",
    "go vet",
    "make test",
    "git status",
    "git diff",
    "git log",
    "git show",
];

#[derive(Clone, Debug, Serialize)]
pub struct CodeConfig {
    /// Корінь проєкту (канонічний шлях).
    pub root: PathBuf,
    /// Дозволені команди: argv має починатися з одного з цих префіксів.
    pub allow: Vec<String>,
    #[serde(skip)]
    pub timeout: Duration,
}

impl CodeConfig {
    pub fn new(root: &Path, extra_allow: &[String], timeout: Duration) -> Result<Self> {
        let root = root
            .canonicalize()
            .with_context(|| format!("тека проєкту {} не існує", root.display()))?;
        anyhow::ensure!(root.is_dir(), "{} — не тека", root.display());
        let mut allow: Vec<String> = DEFAULT_ALLOW.iter().map(|s| s.to_string()).collect();
        allow.extend(
            extra_allow
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        );
        Ok(CodeConfig {
            root,
            allow,
            timeout,
        })
    }

    /// Шлях усередині проєкту; `must_exist` — ще й перевіряє, що симлінки не ведуть назовні.
    pub fn path(&self, rel: &str, must_exist: bool) -> Result<PathBuf> {
        let rel = rel.trim().trim_start_matches("./");
        let mut out = self.root.clone();
        if rel.is_empty() || rel == "." {
            return Ok(out);
        }
        for c in Path::new(rel).components() {
            match c {
                Component::Normal(s) => {
                    let s = s.to_str().context("шлях має бути UTF-8")?;
                    if s.starts_with('.') {
                        bail!("приховані файли й теки (.env, .git…) недоступні агенту");
                    }
                    out.push(s);
                }
                _ => bail!("лише відносні шляхи всередині проєкту (без «..» і «/»)"),
            }
        }
        // Найближчий наявний предок не повинен виводити з проєкту через симлінк.
        let mut probe = out.as_path();
        while !probe.exists() {
            probe = probe.parent().context("неправильний шлях")?;
        }
        if !probe.canonicalize()?.starts_with(&self.root) {
            bail!("шлях виходить за межі проєкту");
        }
        if must_exist && !out.exists() {
            bail!("{rel} не знайдено");
        }
        Ok(out)
    }

    fn rel(&self, p: &Path) -> String {
        p.strip_prefix(&self.root)
            .unwrap_or(p)
            .to_string_lossy()
            .replace('\\', "/")
    }

    fn walk(
        &self,
        dir: &Path,
        depth: usize,
        max_depth: usize,
        out: &mut Vec<(PathBuf, bool, usize)>,
    ) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || out.len() > 2000 {
                continue;
            }
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                if SKIP_DIRS.contains(&name.as_str()) {
                    continue;
                }
                out.push((e.path(), true, depth));
                if depth + 1 < max_depth {
                    self.walk(&e.path(), depth + 1, max_depth, out);
                }
            } else {
                out.push((e.path(), false, depth));
            }
        }
    }

    pub fn tree(&self, rel: &str, max_depth: usize) -> Result<String> {
        let dir = self.path(rel, true)?;
        let mut items = Vec::new();
        self.walk(&dir, 0, max_depth.clamp(1, 6), &mut items);
        if items.is_empty() {
            return Ok("порожньо".into());
        }
        let mut s = String::new();
        for (p, is_dir, depth) in items.iter().take(150) {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            s.push_str(&"  ".repeat(*depth));
            s.push_str(&name);
            if *is_dir {
                s.push('/');
            }
            s.push('\n');
        }
        if items.len() > 150 {
            s.push_str(&format!("… ще {} (звузьте path)\n", items.len() - 150));
        }
        Ok(s)
    }

    pub fn search(&self, pattern: &str, rel: &str, is_regex: bool) -> Result<String> {
        anyhow::ensure!(!pattern.is_empty(), "порожній pattern");
        let re = if is_regex {
            regex::RegexBuilder::new(pattern)
                .size_limit(1 << 20)
                .build()
                .context("неправильний регулярний вираз")?
        } else {
            regex::RegexBuilder::new(&regex::escape(pattern))
                .case_insensitive(true)
                .build()?
        };
        let start = self.path(rel, true)?;
        let mut files = Vec::new();
        if start.is_file() {
            files.push((start, false, 0));
        } else {
            self.walk(&start, 0, 12, &mut files);
        }
        let mut out = Vec::new();
        let mut total = 0;
        for (p, is_dir, _) in &files {
            if *is_dir
                || std::fs::metadata(p)
                    .map(|m| m.len() > MAX_SEARCH_FILE)
                    .unwrap_or(true)
            {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(p) else {
                continue; // бінарний файл
            };
            for (i, line) in text.lines().enumerate() {
                if re.is_match(line) {
                    total += 1;
                    if out.len() < MAX_MATCHES {
                        let l: String = line.trim().chars().take(160).collect();
                        out.push(format!("{}:{}: {l}", self.rel(p), i + 1));
                    }
                }
            }
        }
        if out.is_empty() {
            return Ok("збігів немає".into());
        }
        if total > out.len() {
            out.push(format!(
                "… усього збігів {total}, показано {MAX_MATCHES}; уточніть запит"
            ));
        }
        Ok(out.join("\n"))
    }

    pub fn read(&self, rel: &str, start: usize, end: Option<usize>) -> Result<String> {
        let p = self.path(rel, true)?;
        anyhow::ensure!(p.is_file(), "{rel} — не файл");
        let text = std::fs::read_to_string(&p).context("файл не текстовий")?;
        let lines: Vec<&str> = text.lines().collect();
        let start = start.max(1);
        if start > lines.len() {
            bail!("у файлі лише {} рядків", lines.len());
        }
        let end = end
            .unwrap_or(start + MAX_READ_LINES - 1)
            .min(start + MAX_READ_LINES - 1)
            .min(lines.len());
        let mut s = format!("{rel} (рядки {start}–{end} з {}):\n", lines.len());
        for (i, l) in lines[start - 1..end].iter().enumerate() {
            s.push_str(&format!("{:>5}| {l}\n", start + i));
        }
        if end < lines.len() {
            s.push_str(&format!("… далі: code_read з start={}\n", end + 1));
        }
        Ok(s)
    }

    /// Готує правку: повертає (новий вміст, опис із diff). Нічого не записує.
    pub fn prepare_edit(
        &self,
        rel: &str,
        old: &str,
        new: &str,
    ) -> Result<(PathBuf, String, String)> {
        let p = self.path(rel, false)?;
        if !p.exists() {
            anyhow::ensure!(
                old.is_empty(),
                "файлу {rel} немає; щоб створити його, передайте порожній old"
            );
            anyhow::ensure!(new.len() <= MAX_EDIT_FILE, "файл завеликий");
            let preview: String = new.lines().take(20).map(|l| format!("+ {l}\n")).collect();
            return Ok((
                p,
                new.to_string(),
                format!(
                    "Створити файл {rel} ({} рядків):\n{preview}",
                    new.lines().count()
                ),
            ));
        }
        anyhow::ensure!(
            !old.is_empty(),
            "файл {rel} уже є: передайте фрагмент old, який треба замінити"
        );
        let text = std::fs::read_to_string(&p).context("файл не текстовий")?;
        let n = text.matches(old).count();
        if n == 0 {
            bail!("фрагмент old не знайдено в {rel}: скопіюйте його точно (code_read), з тими самими пробілами");
        }
        if n > 1 {
            bail!("фрагмент old трапляється в {rel} {n} рази: додайте сусідні рядки, щоб він став унікальним");
        }
        let pos = text.find(old).unwrap();
        let line = text[..pos].matches('\n').count() + 1;
        let updated = text.replacen(old, new, 1);
        anyhow::ensure!(updated.len() <= MAX_EDIT_FILE, "файл завеликий");
        let mut diff = format!("Змінити {rel}, рядок {line}:\n");
        for l in old.lines().take(30) {
            diff.push_str(&format!("- {l}\n"));
        }
        for l in new.lines().take(30) {
            diff.push_str(&format!("+ {l}\n"));
        }
        Ok((p, updated, diff))
    }

    /// Розбирає команду (пробіли й лапки, без shell) і перевіряє білий список.
    pub fn parse_command(&self, cmd: &str) -> Result<Vec<String>> {
        let mut args = Vec::new();
        let mut cur = String::new();
        let mut quote: Option<char> = None;
        let mut has = false;
        for c in cmd.chars() {
            match (quote, c) {
                (Some(q), c) if c == q => quote = None,
                (Some(_), c) => cur.push(c),
                (None, '"' | '\'') => {
                    quote = Some(c);
                    has = true;
                }
                (None, c) if c.is_whitespace() => {
                    if has || !cur.is_empty() {
                        args.push(std::mem::take(&mut cur));
                        has = false;
                    }
                }
                (None, ';' | '|' | '&' | '>' | '<' | '`' | '$') => {
                    bail!("спецсимволи shell ({c}) заборонені: команда виконується без shell")
                }
                (None, c) => cur.push(c),
            }
        }
        anyhow::ensure!(quote.is_none(), "незакриті лапки");
        if has || !cur.is_empty() {
            args.push(cur);
        }
        anyhow::ensure!(!args.is_empty(), "порожня команда");
        // Прапорці, з якими дозволена команда сама змінює файли в обхід підтвердження правок.
        if let Some(a) = args.iter().find(|a| {
            ["--fix", "--output", "--write", "--allow-dirty"]
                .iter()
                .any(|d| a.starts_with(d))
        }) {
            bail!("прапорець {a} змінює файли; правки робіть через code_edit");
        }
        let ok = self.allow.iter().any(|a| {
            let pre: Vec<&str> = a.split_whitespace().collect();
            pre.len() <= args.len() && pre.iter().zip(&args).all(|(p, a)| p == a)
        });
        if !ok {
            bail!(
                "команда не з білого списку. Дозволено: {} (додати можна через --agent-allow-cmd)",
                self.allow.join(", ")
            );
        }
        Ok(args)
    }

    /// Виконує команду в теці проєкту з тайм-аутом; повертає код виходу й кінець виводу.
    pub fn run(&self, cmd: &str, max_chars: usize) -> Result<String> {
        let args = self.parse_command(cmd)?;
        let started = Instant::now();
        let mut child = Command::new(&args[0])
            .args(&args[1..])
            .current_dir(&self.root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("CARGO_TERM_COLOR", "never")
            .env("NO_COLOR", "1")
            .spawn()
            .with_context(|| format!("не вдалося запустити {}", args[0]))?;
        let read = |mut r: Box<dyn Read + Send>| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = r.by_ref().take(8 * 1024 * 1024).read_to_end(&mut buf);
                buf
            })
        };
        let out = read(Box::new(child.stdout.take().unwrap()));
        let err = read(Box::new(child.stderr.take().unwrap()));
        let status = loop {
            if let Some(s) = child.try_wait()? {
                break Some(s);
            }
            if started.elapsed() > self.timeout {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        let mut text = String::from_utf8_lossy(&out.join().unwrap_or_default()).into_owned();
        let e = String::from_utf8_lossy(&err.join().unwrap_or_default()).into_owned();
        if !e.trim().is_empty() {
            text.push_str(&e);
        }
        let head = match status {
            Some(s) => format!(
                "$ {cmd}\nкод виходу {} за {:.1} с\n",
                s.code()
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "сигнал".into()),
                started.elapsed().as_secs_f32()
            ),
            None => format!(
                "$ {cmd}\nперервано: тайм-аут {} с\n",
                self.timeout.as_secs()
            ),
        };
        Ok(head + &tail(&text, max_chars.saturating_sub(120)))
    }
}

/// Кінець виводу: помилки компілятора й тестів зазвичай унизу. Рядки з `error`/`FAILED`
/// із середини виводу піднімаються наперед.
fn tail(s: &str, n: usize) -> String {
    let count = s.chars().count();
    if count <= n {
        return s.to_string();
    }
    let important: Vec<&str> = s
        .lines()
        .filter(|l| l.starts_with("error") || l.contains("FAILED") || l.contains("panicked"))
        .take(8)
        .collect();
    let mut head = String::new();
    if !important.is_empty() {
        head = format!("[головне]\n{}\n[кінець виводу]\n", important.join("\n"));
    }
    let keep = n.saturating_sub(head.chars().count()).max(200);
    let t: String = s.chars().skip(count.saturating_sub(keep)).collect();
    format!("{head}…{t}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(name: &str) -> (PathBuf, CodeConfig) {
        let d = std::env::temp_dir().join(format!("kerno-code-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("src")).unwrap();
        std::fs::create_dir_all(d.join("target/debug")).unwrap();
        std::fs::write(d.join("src/lib.rs"), "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n\npub fn sub(a: i32, b: i32) -> i32 {\n    a - b\n}\n").unwrap();
        std::fs::write(d.join("target/debug/junk.rs"), "a - b").unwrap();
        std::fs::write(d.join(".env"), "SECRET=1").unwrap();
        let c = CodeConfig::new(&d, &["echo".into()], Duration::from_secs(5)).unwrap();
        (d, c)
    }

    #[test]
    fn paths_stay_inside_project() {
        let (d, c) = project("paths");
        for bad in ["../x", "/etc/passwd", ".env", "src/../../x", ".git/config"] {
            assert!(c.path(bad, false).is_err(), "{bad}");
        }
        assert!(c.path("src/lib.rs", true).is_ok());
        assert!(c.path("src/new.rs", false).is_ok());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", d.join("src/etc")).unwrap();
            assert!(c.path("src/etc/passwd", true).is_err());
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn tree_search_read() {
        let (d, c) = project("read");
        let t = c.tree("", 3).unwrap();
        assert!(t.contains("src/") && t.contains("lib.rs"), "{t}");
        assert!(!t.contains("target") && !t.contains(".env"), "{t}");
        let s = c.search("a - b", "", false).unwrap();
        assert_eq!(s, "src/lib.rs:2: a - b\nsrc/lib.rs:6: a - b");
        assert!(c
            .search(r"fn \w+\(", "src", true)
            .unwrap()
            .contains("src/lib.rs:5:"));
        let r = c.read("src/lib.rs", 1, Some(2)).unwrap();
        assert!(
            r.contains("    1| pub fn add") && r.contains("    2|     a - b"),
            "{r}"
        );
        assert!(r.contains("start=3"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn edit_requires_unique_match() {
        let (d, c) = project("edit");
        assert!(c
            .prepare_edit("src/lib.rs", "a - b", "a + b")
            .unwrap_err()
            .to_string()
            .contains("2 рази"));
        assert!(c.prepare_edit("src/lib.rs", "a * b", "x").is_err());
        let (p, new, diff) = c
            .prepare_edit(
                "src/lib.rs",
                "-> i32 {\n    a - b\n}\n\npub fn sub",
                "-> i32 {\n    a + b\n}\n\npub fn sub",
            )
            .unwrap();
        assert!(
            diff.contains("рядок 1") && diff.contains("+     a + b"),
            "{diff}"
        );
        assert!(new.contains("a + b") && new.matches("a - b").count() == 1);
        assert_eq!(p, c.root.join("src/lib.rs"));
        let (_, body, diff) = c.prepare_edit("src/new.rs", "", "fn x() {}\n").unwrap();
        assert!(diff.starts_with("Створити") && body == "fn x() {}\n");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn commands_are_allowlisted_and_run_without_shell() {
        let (d, c) = project("run");
        assert!(c.parse_command("rm -rf /").is_err());
        assert!(c.parse_command("cargo test; rm -rf /").is_err());
        assert!(c.parse_command("git push").is_err());
        assert!(c.parse_command("cargo fmt").is_err());
        assert!(c.parse_command("cargo fmt --check").is_ok());
        assert!(c.parse_command("cargo clippy --fix").is_err());
        assert!(c.parse_command("git diff --output=/tmp/x").is_err());
        assert_eq!(
            c.parse_command("cargo test -p kerno \"two words\"")
                .unwrap(),
            vec!["cargo", "test", "-p", "kerno", "two words"]
        );
        let out = c.run("echo hello", 2000).unwrap();
        assert!(
            out.contains("код виходу 0") && out.contains("hello"),
            "{out}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn tail_keeps_errors() {
        let long = format!(
            "error[E0308]: mismatched types\n{}\nend",
            "x\n".repeat(2000)
        );
        let t = tail(&long, 400);
        assert!(
            t.contains("[головне]\nerror[E0308]") && t.ends_with("end"),
            "{t}"
        );
    }
}
