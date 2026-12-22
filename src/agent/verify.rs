//! Перевіряльник: перед відповіддю сервер сам запускає тести проєкту, якщо агент змінив код.
//! Модель не вибирає команду й не може оголосити завдання готовим, коли тести падають.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::code::{CodeConfig, CommandResult};
use super::tools::MAX_OBSERVATION;

/// Назва кроку перевірки у списку кроків агента; інструмента з таким ім'ям модель не має.
pub(super) const TOOL: &str = "verify";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckState {
    Passed,
    Failed,
    /// Тести не запускалися або не дали результату; причина — у `note`.
    NotRun,
}

/// Чим закінчилася перевірка змін.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Verification {
    pub state: CheckState,
    pub command: String,
    pub note: String,
}

impl Verification {
    pub(super) fn not_run(note: impl Into<String>) -> Self {
        Self { state: CheckState::NotRun, command: String::new(), note: note.into() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Cargo,
    Python,
    Npm,
    Go,
    Make,
}

/// Тести однієї частини проєкту: де запускати й чим.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Check {
    kind: Kind,
    dir: PathBuf,
}

/// Що перевіряти після правок.
#[derive(Debug, PartialEq)]
pub(super) enum Scope {
    /// Змінено лише документацію чи дані.
    Nothing,
    /// Код змінено, але тестів для нього в проєкті немає.
    NoTests,
    Checks(Vec<Check>),
}

fn language(path: &Path) -> Option<Option<Kind>> {
    let name = path.file_name()?.to_str()?;
    let manifest = match name {
        "Cargo.toml" | "Cargo.lock" => Some(Kind::Cargo),
        "pyproject.toml" | "setup.cfg" | "requirements.txt" => Some(Kind::Python),
        "package.json" | "tsconfig.json" => Some(Kind::Npm),
        "go.mod" | "go.sum" => Some(Kind::Go),
        "Makefile" => Some(Kind::Make),
        _ => None,
    };
    if manifest.is_some() {
        return Some(manifest);
    }
    Some(match path.extension()?.to_str()? {
        "rs" => Some(Kind::Cargo),
        "py" => Some(Kind::Python),
        "js" | "mjs" | "cjs" | "jsx" | "ts" | "mts" | "cts" | "tsx" | "vue" | "svelte" => Some(Kind::Npm),
        "go" => Some(Kind::Go),
        // Мова відома, але її тести запускає хіба що `make test`.
        "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "cs" | "java" | "kt" | "kts" | "swift" | "rb" | "php" | "sh" | "lua"
        | "scala" | "dart" | "zig" | "ex" | "exs" | "hs" | "ml" | "sql" => None,
        _ => return None,
    })
}

/// Чи змінює правка цього файлу поведінку програми.
pub(super) fn is_code(path: &str) -> bool {
    language(Path::new(path)).is_some()
}

fn has_npm_test(dir: &Path) -> bool {
    std::fs::read(dir.join("package.json")).ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|v| v["scripts"]["test"].as_str().map(|s| !s.trim().is_empty() && !s.contains("no test specified")))
        .unwrap_or(false)
}

fn has_make_test(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("Makefile"))
        .is_ok_and(|text| text.lines().any(|l| l.strip_prefix("test").is_some_and(|rest| rest.trim_start().starts_with(':'))))
}

fn find_check(root: &Path, file: &Path, kind: Option<Kind>) -> Option<Check> {
    let dirs = || file.ancestors().skip(1).take_while(|d| d.starts_with(root));
    let nearest = |test: &dyn Fn(&Path) -> bool| dirs().find(|d| test(d)).map(Path::to_path_buf);
    let found = match kind {
        Some(Kind::Cargo) => nearest(&|d| d.join("Cargo.toml").is_file()),
        Some(Kind::Go) => nearest(&|d| d.join("go.mod").is_file()),
        Some(Kind::Npm) => nearest(&has_npm_test),
        // Проєкт на Python може не мати жодного файлу налаштувань.
        Some(Kind::Python) => nearest(&|d| ["pyproject.toml", "setup.py", "setup.cfg", "pytest.ini", "tox.ini"].iter().any(|f| d.join(f).is_file()))
            .or_else(|| Some(root.to_path_buf())),
        Some(Kind::Make) | None => None,
    };
    match (kind, found) {
        (Some(kind), Some(dir)) => Some(Check { kind, dir }),
        _ => nearest(&has_make_test).map(|dir| Check { kind: Kind::Make, dir }),
    }
}

pub(super) fn scope(code: &CodeConfig, files: &[String]) -> Scope {
    let (mut checks, mut any_code) = (Vec::new(), false);
    for file in files {
        let Some(kind) = language(Path::new(file)) else { continue };
        any_code = true;
        let Ok(path) = code.path(file, false) else { continue };
        if let Some(check) = find_check(&code.root, &path, kind) {
            if !checks.contains(&check) {
                checks.push(check);
            }
        }
    }
    match (any_code, checks.is_empty()) {
        (false, _) => Scope::Nothing,
        (true, true) => Scope::NoTests,
        (true, false) => Scope::Checks(checks),
    }
}

fn words(command: &str) -> Vec<String> {
    command.split(' ').map(str::to_owned).collect()
}

impl Check {
    /// Команди в порядку спроб: наступна потрібна, лише коли попередньої програми немає.
    fn commands(&self) -> Vec<Vec<String>> {
        match self.kind {
            Kind::Cargo => vec![words("cargo test")],
            Kind::Npm => vec![words("npm test")],
            Kind::Go => vec![words("go test ./...")],
            Kind::Make => vec![words("make test")],
            Kind::Python => {
                // Залежності проєкту зазвичай стоять у його власному середовищі.
                let mut pythons: Vec<String> = [".venv/bin/python", "venv/bin/python", ".venv/Scripts/python.exe", "venv/Scripts/python.exe"]
                    .iter().map(|p| self.dir.join(p)).filter(|p| p.is_file()).map(|p| p.display().to_string()).collect();
                pythons.extend(["python3".into(), "python".into()]);
                let with = |args: &str| pythons.iter().map(|python| {
                    let mut command = vec![python.clone()];
                    command.extend(words(args));
                    command
                }).collect::<Vec<_>>();
                let mut all = with("-m pytest -q");
                all.push(words("pytest -q"));
                all.extend(with("-m unittest discover"));
                all
            }
        }
    }

    fn name(&self) -> &'static str {
        match self.kind {
            Kind::Cargo => "cargo test",
            Kind::Python => "pytest",
            Kind::Npm => "npm test",
            Kind::Go => "go test ./...",
            Kind::Make => "make test",
        }
    }

    fn label(&self, root: &Path) -> String {
        match self.dir.strip_prefix(root) {
            Ok(rel) if !rel.as_os_str().is_empty() => format!("{} ({})", self.name(), rel.display()),
            _ => self.name().to_owned(),
        }
    }
}

pub(super) fn label(root: &Path, checks: &[Check]) -> String {
    checks.iter().map(|c| c.label(root)).collect::<Vec<_>>().join(", ")
}

#[derive(Debug, PartialEq)]
enum Outcome {
    Passed,
    Failed,
    NoTests,
    /// Програми для запуску тестів немає.
    Missing,
    Interrupted,
}

fn outcome(kind: Kind, report: &CommandResult) -> Outcome {
    let log = &report.log;
    let exit = |code: &str| log.lines().nth(1).is_some_and(|l| l.starts_with(&format!("код виходу {code} ")));
    if log.lines().nth(1).is_some_and(|l| l.starts_with("перервано")) {
        return Outcome::Interrupted;
    }
    if exit("127") || log.contains("No module named pytest") {
        return Outcome::Missing;
    }
    let ran = match kind {
        Kind::Cargo => log.lines().any(|l| {
            l.strip_prefix("test result: ok. ").and_then(|rest| rest.split_once(" passed"))
                .and_then(|(n, _)| n.parse::<usize>().ok()).is_some_and(|n| n > 0)
        }),
        // Код 5 — pytest і unittest не знайшли жодного тесту.
        Kind::Python => !exit("5") && !log.contains("Ran 0 tests"),
        Kind::Go => log.lines().any(|l| l.starts_with("ok ")),
        Kind::Npm | Kind::Make => true,
    };
    match (report.ok, ran) {
        (true, true) => Outcome::Passed,
        (true, false) => Outcome::NoTests,
        (false, false) if kind == Kind::Python => Outcome::NoTests,
        (false, _) => Outcome::Failed,
    }
}

/// Запускає перевірки до першої невдалої. Повертає підсумок і звіт для кроку агента.
pub(super) fn run(code: &CodeConfig, checks: &[Check]) -> (Verification, CommandResult) {
    let (mut summary, mut log) = (Vec::new(), Vec::new());
    let (mut passed, mut note) = (Vec::new(), None);
    let command = label(&code.root, checks);
    let finish = |state, note: String, summary: Vec<String>, log: Vec<String>| (
        Verification { state, command: command.clone(), note },
        CommandResult { ok: state != CheckState::Failed, summary: summary.join("\n\n"), log: log.join("\n\n") },
    );
    for check in checks {
        let name = check.label(&code.root);
        crate::progress::emit(|| serde_json::json!({"kind":"stage", "text":format!("Перевіряю зміни · {name}")}));
        let mut place = code.clone();
        place.root.clone_from(&check.dir);
        let mut last = Outcome::Missing;
        for argv in check.commands() {
            // Err — програму не вдалося запустити.
            let Ok(report) = place.run_argv(&argv, &argv.join(" "), MAX_OBSERVATION, false) else {
                if crate::progress::check().is_err() {
                    last = Outcome::Interrupted;
                    break;
                }
                continue;
            };
            last = outcome(check.kind, &report);
            if last != Outcome::Missing {
                summary.push(report.summary);
                log.push(report.log);
                break;
            }
        }
        match last {
            Outcome::Passed => passed.push(name),
            Outcome::Failed => return finish(CheckState::Failed, String::new(), summary, log),
            Outcome::NoTests => note = Some(format!("{name} не знайшов жодного тесту")),
            Outcome::Missing => note = Some(format!("на комп'ютері немає програми для {name}")),
            Outcome::Interrupted => note = Some(format!("{name} не завершився")),
        }
    }
    // Одна частина без тестів не робить перевіреною іншу.
    match note {
        None => finish(CheckState::Passed, String::new(), summary, log),
        Some(note) => {
            summary.push(format!("Перевірку не виконано: {note}."));
            finish(CheckState::NotRun, note, summary, log)
        }
    }
}

/// Модель сама успішно запустила всі ці тести після останньої правки: повторювати їх не треба.
pub(super) fn covered_by(code: &CodeConfig, checks: &[Check], command: &str, report_ok: bool, log: &str) -> bool {
    let Ok(argv) = code.parse_command(command) else { return false };
    let mut args: Vec<&str> = argv.iter().map(String::as_str).collect();
    if args.len() >= 3 && args[0].starts_with("python") && args[1] == "-m" {
        args.drain(..2);
    }
    let kind = match args.as_slice() {
        ["cargo", "test", ..] => Kind::Cargo,
        ["pytest", ..] => Kind::Python,
        ["npm", "test"] => Kind::Npm,
        ["go", "test", "./..."] => Kind::Go,
        ["make", "test"] => Kind::Make,
        _ => return false,
    };
    let mut dir = code.root.clone();
    let mut everything = false;
    let mut rest = args.into_iter().skip(match kind { Kind::Python => 1, Kind::Go => 3, _ => 2 });
    while let Some(arg) = rest.next() {
        match arg {
            "-q" | "--quiet" | "-v" | "--verbose" => {}
            "--offline" | "--locked" | "--no-fail-fast" if kind == Kind::Cargo => {}
            "--workspace" | "--all" if kind == Kind::Cargo => everything = true,
            "--manifest-path" if kind == Kind::Cargo => {
                let Some(manifest) = rest.next().and_then(|path| code.path(path, true).ok()) else { return false };
                dir = manifest.parent().unwrap_or(&code.root).to_path_buf();
            }
            // Назва тесту, шлях чи невідомий прапорець звужують запуск.
            _ => return false,
        }
    }
    let report = CommandResult { ok: report_ok, summary: String::new(), log: log.to_owned() };
    checks.iter().all(|c| c.kind == kind && (everything || c.dir == dir)) && outcome(kind, &report) == Outcome::Passed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn project(files: &[(&str, &str)]) -> (tempfile::TempDir, CodeConfig) {
        let dir = tempfile::tempdir().unwrap();
        for (path, text) in files {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        let code = CodeConfig::new(dir.path(), &[], Duration::from_secs(60)).unwrap();
        (dir, code)
    }

    fn checks(code: &CodeConfig, files: &[&str]) -> Vec<Check> {
        match scope(code, &files.iter().map(|f| f.to_string()).collect::<Vec<_>>()) {
            Scope::Checks(checks) => checks,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn picks_tests_of_the_nearest_project() {
        let (_dir, code) = project(&[
            ("Cargo.toml", ""), ("crates/a/Cargo.toml", ""), ("crates/a/src/lib.rs", ""),
            ("web/package.json", r#"{"scripts":{"test":"node test.js"}}"#),
            ("empty/package.json", r#"{"scripts":{"test":"echo \"Error: no test specified\" && exit 1"}}"#),
            ("native/Makefile", "all:\n\ttrue\ntest: all\n\ttrue\n"),
        ]);
        let label = |files: &[&str]| super::label(&code.root, &checks(&code, files));
        assert_eq!(label(&["src/main.rs", "Cargo.toml"]), "cargo test");
        assert_eq!(label(&["crates/a/src/lib.rs", "web/app.ts", "README.md"]), "cargo test (crates/a), npm test (web)");
        assert_eq!(label(&["tool.py"]), "pytest");
        assert_eq!(label(&["native/x.c"]), "make test (native)");
        assert_eq!(scope(&code, &["README.md".into(), "notes.txt".into()]), Scope::Nothing);
        assert_eq!(scope(&code, &["empty/index.js".into(), "Main.java".into()]), Scope::NoTests);
    }

    #[test]
    fn only_a_full_passing_run_of_the_model_counts() {
        let (_dir, code) = project(&[("Cargo.toml", ""), ("crates/a/Cargo.toml", "")]);
        let root = checks(&code, &["src/lib.rs"]);
        let member = checks(&code, &["crates/a/src/lib.rs"]);
        let log = "$ cargo test\nкод виходу 0 за 1.0 с\n\n[stdout]\ntest result: ok. 3 passed; 0 failed\n";
        assert!(covered_by(&code, &root, "cargo test --offline", true, log));
        assert!(covered_by(&code, &root, "cargo test --manifest-path './Cargo.toml'", true, log));
        assert!(covered_by(&code, &member, "cargo test --workspace", true, log));
        assert!(!covered_by(&code, &member, "cargo test", true, log));
        assert!(!covered_by(&code, &root, "cargo test test_add", true, log));
        assert!(!covered_by(&code, &root, "cargo check", true, log));
        assert!(!covered_by(&code, &root, "cargo test", true, &log.replace("3 passed", "0 passed")));
    }

    #[test]
    fn python_result_is_reported_honestly() {
        let test = "import unittest\nfrom ops import add\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n";
        let (dir, code) = project(&[("ops.py", "def add(a, b):\n    return a - b\n"), ("test_ops.py", test)]);
        let found = checks(&code, &["ops.py"]);
        let (result, report) = run(&code, &found);
        assert_eq!(result.state, CheckState::Failed, "{}", report.log);
        assert!(!report.ok && report.summary.contains("AssertionError"), "{}", report.summary);
        std::fs::write(dir.path().join("ops.py"), "def add(a, b):\n    return b + a\n").unwrap();
        assert_eq!(run(&code, &found).0.state, CheckState::Passed);
        std::fs::remove_file(dir.path().join("test_ops.py")).unwrap();
        let (result, report) = run(&code, &found);
        assert_eq!(result.state, CheckState::NotRun, "{}", report.log);
        assert!(result.note.contains("жодного тесту") && report.ok);
    }
}
