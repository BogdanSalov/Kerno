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

use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

mod index;
mod rust_analyzer;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::undo::Journal;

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

/// Найдовша тривалість однієї команди за замовчуванням.
pub const DEFAULT_MAX_COMMAND: Duration = Duration::from_secs(4 * 3600);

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
    /// Скільки команда може не подавати ознак роботи (вивід або час процесора).
    #[serde(skip)]
    pub timeout: Duration,
    /// Найдовша тривалість команди, навіть якщо вона працює: захист від нескінченного циклу.
    #[serde(skip)]
    pub max_time: Duration,
    /// Скільки пам'яті може взяти кожен процес команди (лише Linux).
    #[serde(skip)]
    pub(super) max_memory: Option<u64>,
    /// Пісочниця для команди, яку написала модель.
    #[serde(skip)]
    pub(super) sandbox: Option<Arc<crate::sandbox::Sandbox>>,
    #[serde(skip)]
    index: Arc<Mutex<index::SymbolIndex>>,
    #[serde(skip)]
    analyzer: Arc<Mutex<Option<rust_analyzer::Analyzer>>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FileEdit {
    path: String,
    #[serde(default)]
    old: String,
    new: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PreparedEdit {
    path: PathBuf,
    original: Option<String>,
    updated: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedBatch {
    root: PathBuf,
    edits: Vec<PreparedEdit>,
    pub(crate) preview: String,
}

impl PreparedBatch {
    fn verify(&self, edit: &PreparedEdit) -> Result<()> {
        anyhow::ensure!(
            batch_original(&self.root, &edit.path)? == edit.original,
            "{} змінився після попереднього перегляду. Підготуйте новий пакет.",
            edit.path.display()
        );
        Ok(())
    }

    pub(super) fn apply(self, code: Option<&CodeConfig>, journal: Option<&Journal>) -> Result<String> {
        anyhow::ensure!(
            code.is_some_and(|c| c.root == self.root),
            "workspace змінився після попереднього перегляду"
        );
        // Перевіряємо весь пакет до створення тек і запису файлів.
        for edit in &self.edits {
            self.verify(edit)?;
        }
        let files: Vec<_> = self.edits.iter().map(|e| (e.path.as_path(), Some(e.updated.as_bytes()))).collect();
        Journal::write(journal, &self.root, &files, || self.write())
    }

    fn write(&self) -> Result<String> {
        let mut staged = Vec::with_capacity(self.edits.len());
        for edit in &self.edits {
            let parent = edit.path.parent().context("відсутня батьківська тека")?;
            std::fs::create_dir_all(parent)?;
            self.verify(edit)?;
            let mut temp = tempfile::NamedTempFile::new_in(parent)?;
            temp.write_all(edit.updated.as_bytes())?;
            if edit.original.is_some() {
                temp.as_file().set_permissions(std::fs::metadata(&edit.path)?.permissions())?;
            }
            staged.push(temp);
        }
        for edit in &self.edits {
            self.verify(edit)?;
        }
        let mut written = Vec::new();
        for (edit, temp) in self.edits.iter().zip(staged) {
            let write = || -> Result<()> {
                self.verify(edit)?;
                if edit.original.is_some() {
                    temp.persist(&edit.path)?;
                } else {
                    temp.persist_noclobber(&edit.path)?;
                }
                Ok(())
            };
            if let Err(error) = write() {
                bail!(
                    "Запис перервано біля {}. Уже записані файли: {}. {error:#}",
                    edit.path.display(),
                    if written.is_empty() { "немає".to_string() } else { written.join(", ") }
                );
            }
            written.push(edit.path.strip_prefix(&self.root)?.display().to_string());
        }
        Ok(format!("Записано {} файлів:\n{}", written.len(), written.join("\n")))
    }
}

/// Шлях веде до звичайного файлу всередині `root` (або файлу ще немає), без посилань.
pub(super) fn ensure_plain(root: &Path, path: &Path) -> Result<()> {
    // Відкидаємо посилання на будь-якому рівні, щоб пакет не мав кількох імен для одного шляху.
    for part in path.ancestors().take_while(|p| *p != root) {
        match part.symlink_metadata() {
            Ok(meta) if part == path => {
                anyhow::ensure!(meta.is_file(), "{} — не звичайний файл", part.display());
                anyhow::ensure!(meta.len() <= MAX_EDIT_FILE as u64, "{} — файл завеликий", part.display());
            }
            Ok(meta) => anyhow::ensure!(meta.is_dir(), "{} — не звичайна тека", part.display()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err).with_context(|| format!("перевірка {}", part.display())),
        }
    }
    anyhow::ensure!(
        root.canonicalize()? == root && root.is_dir(),
        "розташування workspace змінилося"
    );
    Ok(())
}

fn batch_original(root: &Path, path: &Path) -> Result<Option<String>> {
    ensure_plain(root, path)?;
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("читання {}", path.display())),
    }
}

/// Рядок файлу, найдовше схожий на початок першого рядка фрагмента.
fn nearest_line<'a>(text: &'a str, old: &str) -> Option<&'a str> {
    let wanted = old.lines().map(str::trim).find(|l| !l.is_empty())?;
    let common = |line: &str| line.trim().chars().zip(wanted.chars()).take_while(|(a, b)| a == b).count();
    text.lines().map(|line| (common(line), line)).filter(|(n, _)| *n >= 6).rev().max_by_key(|(n, _)| *n).map(|(_, line)| line)
}

fn edit_text(rel: &str, original: Option<&str>, old: &str, new: &str) -> Result<(String, usize)> {
    let result = if let Some(text) = original {
        anyhow::ensure!(!old.is_empty(), "файл {rel} уже є. Спочатку викличте code_read з path={rel}, потім code_edit з точним фрагментом old і заміною new");
        let mut matches = text.match_indices(old);
        let (pos, _) = matches.next().with_context(|| {
            // Мала модель часом пише в old уже виправлений рядок: справжній допомагає їй краще за сам опис помилки.
            let line = nearest_line(text, old).map(|l| format!(" Найближчий рядок зараз:\n{l}")).unwrap_or_default();
            format!("фрагмент old не знайдено в {rel}. В old має бути текст, який зараз у файлі, а змінений — лише в new.{line}")
        })?;
        let extra = matches.count();
        anyhow::ensure!(
            extra == 0,
            "фрагмент old трапляється в {rel} {} рази: додайте сусідні рядки, щоб він став унікальним",
            extra + 1
        );
        (text.replacen(old, new, 1), text[..pos].matches('\n').count() + 1)
    } else {
        anyhow::ensure!(old.is_empty(), "файлу {rel} немає; для створення передайте порожній old");
        (new.to_owned(), 1)
    };
    anyhow::ensure!(result.0.len() <= MAX_EDIT_FILE, "файл завеликий");
    Ok(result)
}

fn append_diff(diff: &mut String, prefix: char, text: &str) {
    for line in text.split_inclusive('\n') {
        diff.push_str(&format!("{prefix} {line}"));
        if !line.ends_with('\n') {
            diff.push_str("\n\\ Немає переносу рядка в кінці фрагмента\n");
        }
    }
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
            max_time: DEFAULT_MAX_COMMAND,
            max_memory: None,
            sandbox: None,
            index: Arc::default(),
            analyzer: Arc::default(),
        })
    }

    pub(super) fn relative_path<'a>(&self, path: &'a str) -> Result<&'a Path> {
        let path = Path::new(path.trim().trim_start_matches("./"));
        if path.is_absolute() {
            return path.strip_prefix(&self.root)
                .with_context(|| format!("шлях має бути всередині workspace {}", self.root.display()));
        }
        Ok(path)
    }

    /// Шлях усередині проєкту; `must_exist` — ще й перевіряє, що симлінки не ведуть назовні.
    pub fn path(&self, rel: &str, must_exist: bool) -> Result<PathBuf> {
        let path = self.relative_path(rel)?;
        let mut out = self.root.clone();
        if path.as_os_str().is_empty() || path == Path::new(".") {
            return Ok(out);
        }
        for c in path.components() {
            match c {
                Component::Normal(s) => {
                    let s = s.to_str().context("шлях має бути UTF-8")?;
                    if s.starts_with('.') && s != ".gitignore" {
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
            if probe.symlink_metadata().is_ok_and(|m| m.is_symlink()) {
                bail!("шлях містить символьне посилання без цілі");
            }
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

    /// Усі файли проєкту, крім прихованих і службових тек, з розміром.
    pub fn files(&self) -> Vec<(String, u64)> {
        let mut entries = Vec::new();
        self.walk(&self.root, 0, 8, &mut entries);
        entries.into_iter().filter(|(_, dir, _)| !dir)
            .map(|(p, ..)| (self.rel(&p), p.metadata().map_or(0, |m| m.len()))).collect()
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

    pub(crate) fn reuse_index(&mut self, previous: &Self) {
        if self.root == previous.root {
            self.index = Arc::clone(&previous.index);
            self.analyzer = Arc::clone(&previous.analyzer);
        }
    }

    pub fn symbol_context(&self, name: &str, rel: &str, context: bool) -> Result<String> {
        anyhow::ensure!(index::valid_name(name), "вкажіть одне ім'я символу");
        let scope = self.path(rel, true)?;
        let mut index = self.index.lock().map_err(|_| anyhow::anyhow!("індекс workspace недоступний"))?;
        Ok(index.query(&self.root, &scope, name, context))
    }

    pub(super) fn semantic_symbol(
        &self,
        name: &str,
        rel: &str,
        line: usize,
        column: Option<usize>,
        context: bool,
    ) -> Result<String> {
        anyhow::ensure!(index::valid_name(name), "вкажіть одне ім'я символу");
        let file = self.path(rel, true)?;
        anyhow::ensure!(file.extension().is_some_and(|ext| ext == "rs"), "семантичний пошук потребує Rust-файлу в path");
        anyhow::ensure!(std::fs::metadata(&file)?.len() <= MAX_SEARCH_FILE, "Rust-файл завеликий для пошуку");
        let text = std::fs::read_to_string(&file)?;
        let line = line.checked_sub(1).context("номери рядків починаються з 1")?;
        let source = text.lines().nth(line).context("рядок за межами файлу")?;
        let pattern = regex::Regex::new(&format!(r"\b{}\b", regex::escape(name)))?;
        let hit = pattern.find_iter(source).find(|hit| {
            column.is_none_or(|column| source[..hit.start()].chars().count() + 1 == column)
        }).context("на вибраній позиції немає символу з указаним ім'ям")?;
        let column = source[..hit.start()].encode_utf16().count();
        let mut analyzer = self.analyzer.lock().map_err(|_| anyhow::anyhow!("rust-analyzer недоступний"))?;
        if analyzer.is_none() {
            *analyzer = Some(rust_analyzer::Analyzer::start(&self.root)?);
        }
        let lookup = analyzer.as_mut().unwrap().lookup(&file, &text, line, column);
        if lookup.is_err() {
            *analyzer = None;
        }
        let (definitions, references) = lookup?;
        let mut output = String::new();
        for (kind, hits) in [("Визначення", definitions), ("Посилання", references)] {
            for location in hits.iter().filter(|hit| hit.path.starts_with(&self.root)).take(6) {
                let rel = self.rel(&location.path);
                if self.path(&rel, true).is_err() {
                    continue;
                }
                output.push_str(&format!("{kind} {rel}:{}\n", location.line + 1));
                if context {
                    if let Ok(snippet) = self.read(&rel, location.line + 1, Some(location.line + 4)) {
                        output.push_str(&super::tools::clip(&snippet, 200));
                        output.push('\n');
                    }
                }
            }
        }
        if output.is_empty() {
            return Ok("rust-analyzer не знайшов визначень або посилань усередині workspace".into());
        }
        Ok(output)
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
        let mut out = Vec::new();
        let mut total = 0;
        for p in index::visible_files(&self.root, &start) {
            if !std::fs::metadata(&p).is_ok_and(|m| m.len() <= MAX_SEARCH_FILE) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue; // бінарний файл
            };
            for (i, line) in text.lines().enumerate() {
                if re.is_match(line) {
                    total += 1;
                    if out.len() < MAX_MATCHES {
                        let l: String = line.trim().chars().take(160).collect();
                        out.push(format!("{}:{}: {l}", self.rel(&p), i + 1));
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

    pub(super) fn prepare_batch(&self, edits: Vec<FileEdit>) -> Result<PreparedBatch> {
        anyhow::ensure!((1..=16).contains(&edits.len()), "пакет має містити від 1 до 16 файлів");
        let mut batch = PreparedBatch {
            root: self.root.clone(),
            preview: format!("Записати {} файлів у {}?\n", edits.len(), self.root.display()),
            edits: Vec::with_capacity(edits.len()),
        };
        for FileEdit { path, old, new } in edits {
            let target = self.path(&path, false)?;
            anyhow::ensure!(target != self.root, "вкажіть шлях до файлу");
            anyhow::ensure!(
                !batch.edits.iter().any(|e| target.starts_with(&e.path) || e.path.starts_with(&target)),
                "повтор або конфлікт шляхів у пакеті: {path}"
            );
            let original = batch_original(&self.root, &target)?;
            let (updated, line) = edit_text(&path, original.as_deref(), &old, &new)?;
            anyhow::ensure!(original.as_deref() != Some(&updated), "немає змін у {path}");
            batch.preview.push_str(&format!("\n{} (рядок {line})\n", target.display()));
            append_diff(&mut batch.preview, '-', &old);
            append_diff(&mut batch.preview, '+', &new);
            anyhow::ensure!(batch.preview.len() <= 24 * 1024, "diff пакета більший за 24 КБ");
            batch.edits.push(PreparedEdit { path: target, original, updated });
        }
        Ok(batch)
    }

    /// Готує правку: повертає (новий вміст, опис із diff). Нічого не записує.
    pub fn prepare_edit(&self, rel: &str, old: &str, new: &str) -> Result<(PathBuf, String, String)> {
        let p = self.path(rel, false)?;
        let original = if p.exists() {
            Some(std::fs::read_to_string(&p).context("файл не текстовий")?)
        } else {
            None
        };
        let (updated, line) = edit_text(rel, original.as_deref(), old, new)?;
        let diff = if original.is_none() {
            let preview: String = new.lines().take(20).map(|l| format!("+ {l}\n")).collect();
            format!("Створити файл {rel} ({} рядків):\n{preview}", new.lines().count())
        } else {
            let mut diff = format!("Змінити {rel}, рядок {line}:\n");
            for (prefix, text) in [('-', old), ('+', new)] {
                for line in text.lines().take(30) {
                    diff.push_str(&format!("{prefix} {line}\n"));
                }
            }
            diff
        };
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

    /// Формує точковий запуск за існуючим файлом або текою в workspace.
    pub(super) fn test_command(&self, path: &str, test: Option<&str>) -> Result<String> {
        // Малі моделі вгадують шлях тесту, а потім пишуть неіснуючий тест самі.
        let path = self.path(path, true).context(
            "Do not guess test paths. Find the test with code_search; if the project has none, finish the task and say that the change is not tested",
        )?;
        let test = test.unwrap_or_default();
        anyhow::ensure!(
            test.len() <= 160 && test.chars().all(|c| c.is_alphanumeric() || "_:".contains(c))
                && (test.is_empty() || test.chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_')),
            "некоректне ім'я тесту"
        );
        let quote_path = |p: &Path| -> Result<String> {
            let rel = p.strip_prefix(&self.root)?.to_str().context("шлях має бути UTF-8")?;
            anyhow::ensure!(!rel.contains(['\'', '\r', '\n']), "непідтримувані символи в шляху тесту");
            Ok(format!("./{rel}"))
        };
        let cmd = if path.extension().is_some_and(|ext| ext == "py") && path.is_file() {
            let mut selector = quote_path(&path)?;
            if !test.is_empty() {
                selector.push_str(&format!("::{test}"));
            }
            format!("pytest '{selector}'")
        } else {
            anyhow::ensure!(
                path.is_dir() || path.extension().is_some_and(|ext| ext == "rs") || path.ends_with("Cargo.toml"),
                "вкажіть файл Python/Rust або теку Rust-пакета"
            );
            let manifest = path.ancestors().take_while(|p| p.starts_with(&self.root))
                .map(|p| p.join("Cargo.toml")).find(|p| p.is_file())
                .context("для цього шляху не знайдено Cargo.toml")?;
            let manifest = self.path(&self.rel(&manifest), true)?;
            let mut cmd = format!("cargo test --manifest-path '{}'", quote_path(&manifest)?);
            if path.extension().is_some_and(|ext| ext == "rs")
                && path.parent() == manifest.parent().map(|p| p.join("tests")).as_deref()
            {
                let target = path.file_stem().and_then(|s| s.to_str()).context("ім'я тестового файлу")?;
                anyhow::ensure!(
                    target.chars().all(|c| c.is_alphanumeric() || "_-".contains(c)),
                    "непідтримуване ім'я інтеграційного тесту"
                );
                cmd.push_str(&format!(" --test '{target}'"));
            }
            if !test.is_empty() {
                cmd.push(' ');
                cmd.push_str(test);
            }
            cmd
        };
        self.parse_command(&cmd)?;
        Ok(cmd)
    }

    /// Виконує дозволену команду без shell. Лог зберігається окремо від короткого підсумку.
    pub fn run(&self, cmd: &str, max_chars: usize) -> Result<String> {
        Ok(self.run_diagnostic(cmd, max_chars)?.summary)
    }

    pub(super) fn run_diagnostic(&self, cmd: &str, max_chars: usize) -> Result<CommandResult> {
        let args = self.parse_command(cmd)?;
        self.run_argv(&args, cmd, max_chars, false)
    }

    pub(super) fn run_argv(
        &self, args: &[String], cmd: &str, max_chars: usize, stdout_summary: bool,
    ) -> Result<CommandResult> {
        self.run_argv_capture(args, cmd, max_chars, stdout_summary).map(|(report, _)| report)
    }

    pub(super) fn run_argv_capture(
        &self, args: &[String], cmd: &str, max_chars: usize, stdout_summary: bool,
    ) -> Result<(CommandResult, String)> {
        crate::progress::check()?;
        let started = Instant::now();
        let mut command = Command::new(&args[0]);
        own_process_group(&mut command);
        if let Some(bytes) = self.max_memory {
            limit_memory(&mut command, bytes);
        }
        if let Some(sandbox) = &self.sandbox {
            sandbox.apply(&mut command)?;
        }
        let mut child = command
            .args(&args[1..])
            .current_dir(&self.root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("CARGO_TERM_COLOR", "never")
            .env("NO_COLOR", "1")
            // Кеш Python звіряє час із точністю до секунди: одразу після правки він запустив би старий код.
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .spawn()
            .with_context(|| format!("не вдалося запустити {}", args[0]))?;
        let received = Arc::new(AtomicU64::new(0));
        let out = std::thread::spawn({
            let (reader, received) = (child.stdout.take().unwrap(), received.clone());
            move || capture(reader, &received)
        });
        let err = std::thread::spawn({
            let (reader, received) = (child.stderr.take().unwrap(), received.clone());
            move || capture(reader, &received)
        });
        let mut activity = (0, None);
        let (mut active_at, mut probed_at) = (started, started);
        let mut stopped = String::new();
        let status = loop {
            if let Some(s) = child.try_wait()? {
                break Some(s);
            }
            let probe = self.timeout.min(Duration::from_secs(2)) / 2;
            if probed_at.elapsed() >= probe {
                probed_at = Instant::now();
                let now = (received.load(Ordering::Relaxed), group_cpu_time(child.id()));
                if now != activity {
                    activity = now;
                    active_at = probed_at;
                }
                let seconds = started.elapsed().as_secs();
                if seconds >= 5 {
                    crate::progress::stage(|| format!("Виконується команда · {} хв {} с", seconds / 60, seconds % 60));
                }
            }
            if let Err(error) = crate::progress::check() {
                stopped = error.to_string();
            } else if active_at.elapsed() > self.timeout {
                stopped = format!("тайм-аут: команда {} с не подавала ознак роботи", self.timeout.as_secs());
            } else if started.elapsed() > self.max_time {
                stopped = format!("тайм-аут: команда працювала довше за {} с", self.max_time.as_secs());
            }
            if !stopped.is_empty() {
                kill_tree(&mut child);
                break None;
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        // Descendants can keep a pipe open after their parent stops. Do not wait indefinitely.
        let deadline = Instant::now() + Duration::from_millis(250);
        while (!out.is_finished() || !err.is_finished()) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let collect = |handle: std::thread::JoinHandle<String>| {
            if handle.is_finished() {
                handle.join().unwrap_or_default()
            } else {
                "[потік залишився відкритим після завершення команди]".into()
            }
        };
        let stdout = collect(out);
        let stderr = collect(err);
        let head = match status {
            Some(s) => format!(
                "$ {cmd}\nкод виходу {} за {:.1} с",
                s.code().map(|c| c.to_string()).unwrap_or_else(|| "сигнал".into()),
                started.elapsed().as_secs_f32()
            ),
            None => format!("$ {cmd}\nперервано: {stopped}"),
        };
        let important = if stdout_summary && !stdout.trim().is_empty() {
            stdout.clone()
        } else {
            diagnostics(&stdout, &stderr)
        };
        Ok((CommandResult {
            ok: status.is_some_and(|s| s.success()),
            summary: format!("{head}\n{}", super::tools::clip(&important, max_chars.saturating_sub(head.chars().count() + 1))),
            log: format!("{head}\n\n[stdout]\n{stdout}\n[stderr]\n{stderr}"),
        }, stdout))
    }

}

/// Команда стає лідером своєї групи процесів, щоб її можна було зупинити разом із нащадками.
fn own_process_group(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(not(unix))]
    let _ = cmd;
}

/// Обмежує пам'ять кожного процесу команди: чужий код не повинен забрати пам'ять у моделі.
fn limit_memory(cmd: &mut Command, bytes: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: між fork і exec викликається лише setrlimit, який це дозволяє.
        unsafe {
            cmd.pre_exec(move || {
                let limit = libc::rlimit { rlim_cur: bytes as libc::rlim_t, rlim_max: bytes as libc::rlim_t };
                if libc::setrlimit(libc::RLIMIT_AS, &limit) == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (cmd, bytes);
}

/// Час процесора, який витратила група процесів команди. Якщо він змінюється, команда працює,
/// навіть коли нічого не друкує (довга компіляція). None — система не дає цих даних.
fn group_cpu_time(group: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut total = 0;
        for entry in std::fs::read_dir("/proc").ok()?.flatten() {
            if !entry.file_name().as_encoded_bytes().first().is_some_and(u8::is_ascii_digit) {
                continue;
            }
            let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else { continue };
            // Ім'я процесу в дужках може містити пробіли, тож поля рахуються після останньої «)».
            let Some((_, fields)) = stat.rsplit_once(')') else { continue };
            let fields: Vec<&str> = fields.split_whitespace().collect();
            if fields.get(2).and_then(|v| v.parse().ok()) == Some(group) {
                // utime, stime і час уже завершених нащадків.
                total += fields.iter().skip(11).take(4).filter_map(|v| v.parse::<u64>().ok()).sum::<u64>();
            }
        }
        Some(total)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = group;
        None
    }
}

/// Зупиняє команду й процеси, які вона запустила (cargo → rustc і самі тести).
fn kill_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    // Нащадок ще не зібраний через wait, тож його pid і група не можуть належати чужому процесу.
    unsafe {
        libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL);
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[derive(Debug)]
pub struct CommandResult {
    pub summary: String,
    pub log: String,
    pub ok: bool,
}

fn capture(mut reader: impl Read, received: &AtomicU64) -> String {
    const HALF: usize = 32 * 1024;
    let mut head = Vec::new();
    let mut tail = std::collections::VecDeque::new();
    let mut omitted = false;
    let mut buf = [0; 8192];
    while let Ok(n) = reader.read(&mut buf) {
        if n == 0 {
            break;
        }
        received.fetch_add(n as u64, Ordering::Relaxed);
        let keep = (HALF - head.len()).min(n);
        head.extend_from_slice(&buf[..keep]);
        let drop = (tail.len() + n - keep).saturating_sub(HALF);
        if drop > 0 {
            omitted = true;
            tail.drain(..drop);
        }
        tail.extend(&buf[keep..n]);
    }
    if omitted {
        format!("{}\n[… середину логу обрізано …]\n{}", String::from_utf8_lossy(&head), String::from_utf8_lossy(tail.make_contiguous()))
    } else {
        head.extend(tail);
        String::from_utf8_lossy(&head).into_owned()
    }
}

fn diagnostics(stdout: &str, stderr: &str) -> String {
    let mut important = Vec::new();
    for text in [stderr, stdout] {
        let mut following: usize = 0;
        for line in text.lines() {
            let line = line.trim();
            let significant = line.starts_with("error") || line.starts_with("E  ")
                || line.starts_with("thread ") || line.starts_with("FAILED")
                || line.starts_with("test result:") || line.contains("AssertionError")
                || line.contains(" ... FAILED");
            if significant || following > 0 {
                if !line.is_empty() && !important.contains(&line) {
                    important.push(line);
                }
                if important.len() == 14 {
                    return important.join("\n");
                }
            }
            following = if significant { 3 } else { following.saturating_sub(1) };
        }
    }
    if important.is_empty() {
        let text = if stdout.trim().is_empty() { stderr } else { stdout };
        let lines: Vec<_> = text.lines().rev().take(6).collect();
        return lines.into_iter().rev().collect::<Vec<_>>().join("\n");
    }
    important.join("\n")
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
    fn wrong_old_fragment_is_answered_with_the_real_line() {
        let file = "def f(text):\n    return text.lower()\n";
        let error = edit_text("a.py", Some(file), "    return text.lower().strip()", "x").unwrap_err().to_string();
        assert!(error.ends_with("Найближчий рядок зараз:\n    return text.lower()"), "{error}");
        let error = edit_text("a.py", Some(file), "import os", "x").unwrap_err().to_string();
        assert!(!error.contains("Найближчий"), "{error}");
    }

    #[test]
    fn paths_stay_inside_project() {
        let (d, c) = project("paths");
        for bad in ["../x", "/etc/passwd", ".env", "src/../../x", ".git/config"] {
            assert!(c.path(bad, false).is_err(), "{bad}");
        }
        assert!(c.path("src/lib.rs", true).is_ok());
        assert!(c.path("src/new.rs", false).is_ok());
        let within = c.root.join("src/new.rs");
        assert_eq!(c.path(within.to_str().unwrap(), false).unwrap(), within);
        let escape = c.root.join("../other/new.rs");
        assert!(c.path(escape.to_str().unwrap(), false).is_err());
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
    fn symbol_search_prioritizes_exact_definitions_in_workspace() {
        let (dir, code) = project("symbols");
        std::fs::write(
            dir.join("src/a.rs"),
            "// add()\nfn add_extra() {}\nfn caller() { add(1, 2); }\n",
        ).unwrap();
        let result = code.symbol_context("add", "src", false).unwrap();
        assert!(result.starts_with("Визначення src/lib.rs:1:"), "{result}");
        assert!(result.contains("Згадка src/a.rs:3:"), "{result}");
        assert!(!result.contains("add_extra") && !result.contains("src/a.rs:1:"));
        assert!(code.symbol_context("add", "../", false).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn symbol_context_refreshes_changed_files_and_respects_ignore() {
        let (dir, code) = project("symbol-context");
        std::fs::write(dir.join(".gitignore"), "hidden.rs\n").unwrap();
        std::fs::write(dir.join("src/hidden.rs"), "fn add() {}\n").unwrap();
        std::fs::write(dir.join("src/use.rs"), "fn caller() { add(1, 2); }\nfn test_add_all() { add(0, 0); }\n").unwrap();
        let result = code.symbol_context("add", "src", true).unwrap();
        assert!(result.contains("Визначення src/lib.rs:1"), "{result}");
        assert!(result.contains("Згадка src/use.rs:1"), "{result}");
        assert!(result.contains("Можливий тест src/use.rs:2"), "{result}");
        assert!(result.contains("2|     a - b"));
        assert!(!result.contains("hidden.rs"));
        assert!(!code.search("fn add()", "", false).unwrap().contains("hidden.rs"));
        std::fs::write(dir.join("src/use.rs"), "fn caller() { sub(1, 2); }\n").unwrap();
        assert!(!code.symbol_context("add", "src", true).unwrap().contains("src/use.rs"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn selects_nearest_cargo_package_and_python_node() {
        let (dir, code) = project("targeted-test");
        std::fs::create_dir_all(dir.join("nested/tests")).unwrap();
        std::fs::write(dir.join("nested/Cargo.toml"), "[package]\nname = \"nested\"\n").unwrap();
        std::fs::write(dir.join("nested/tests/basic.rs"), "").unwrap();
        std::fs::write(dir.join("nested/tests/test_basic.py"), "").unwrap();
        assert_eq!(code.test_command("nested/tests/basic.rs", Some("works")).unwrap(),
            "cargo test --manifest-path './nested/Cargo.toml' --test 'basic' works");
        assert_eq!(code.test_command("nested/tests/test_basic.py", Some("test_works")).unwrap(),
            "pytest './nested/tests/test_basic.py::test_works'");
        assert!(code.test_command("nested/tests/test_basic.py", Some("--help")).is_err());
        let _ = std::fs::remove_dir_all(dir);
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
    fn diagnostic_highlights_compile_errors_and_locations() {
        let stderr = "noise\nerror[E0308]: mismatched types\n --> src/lib.rs:4:2\nexpected integer\n";
        let summary = diagnostics("test result: FAILED", stderr);
        assert!(summary.contains("error[E0308]"));
        assert!(summary.contains("src/lib.rs:4:2"));
        assert!(summary.contains("test result: FAILED"));
        assert!(!summary.contains("noise"));
    }

    #[cfg(unix)]
    #[test]
    fn timeout_stops_descendants_too() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Makefile"), "test:\n\t@(sleep 2; touch survived) & sleep 20\n").unwrap();
        let code = CodeConfig::new(dir.path(), &[], Duration::from_millis(500)).unwrap();
        let out = code.run("make test", 500).unwrap();
        assert!(out.contains("тайм-аут") && !out.contains("потік залишився"), "{out}");
        std::thread::sleep(Duration::from_millis(2500));
        assert!(!dir.path().join("survived").exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn busy_command_outlives_the_idle_timeout_but_not_the_cap() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Makefile"),
            "test:\n\t@end=$$(($$(date +%s) + 4)); while [ $$(date +%s) -lt $$end ]; do :; done; echo finished\n").unwrap();
        let mut code = CodeConfig::new(dir.path(), &[], Duration::from_millis(1500)).unwrap();
        // Мовчить довше за тайм-аут, але рахує.
        let out = code.run("make test", 500).unwrap();
        assert!(out.contains("код виходу 0") && out.contains("finished"), "{out}");
        code.max_time = Duration::from_millis(1000);
        let out = code.run("make test", 500).unwrap();
        assert!(out.contains("довше за"), "{out}");
    }
}
