//! Інструменти агента: опис для моделі й виконання.
//!
//! Кожен інструмент приймає JSON-об'єкт аргументів і повертає текст (observation), який
//! додається в контекст моделі. Небезпечні дії (перезапис чи видалення файлу, видалення задачі)
//! без підтвердження користувача не виконуються: повертається [`ToolOutcome::NeedsConfirm`].

use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Datelike, Local};
use serde::Serialize;
use serde_json::Value;

use super::calc;
use super::code::CodeConfig;
use super::tasks::TaskStore;
use super::undo::Journal;
use crate::memory::{looks_like_code, MemoryStore, AGENT_KEY};
use crate::web::{SearchHit, WebClient};

/// Максимум символів результату інструмента, які бачить модель.
pub const MAX_OBSERVATION: usize = 2000;
const MAX_FILE_BYTES: usize = 256 * 1024;
const MAX_SANDBOX_BYTES: u64 = 10 * 1024 * 1024;
const MAX_FILES: usize = 200;
/// Тека зі статтями у проєкті чату.
const PAPERS_DIR: &str = "статті";

#[derive(Clone, Debug, Serialize)]
pub struct ToolSpec {
    pub name: &'static str,
    /// Аргументи у вигляді JSON-схеми «на пальцях», як їх бачить модель.
    pub args: &'static str,
    pub description: &'static str,
    /// Може вимагати підтвердження користувача.
    pub dangerous: bool,
    /// Потребує доступу до інтернету (--web).
    pub web: bool,
    /// Працює з проєктом коду (--agent-workspace).
    pub code: bool,
}

const SPECS: &[ToolSpec] = &[
    ToolSpec {
        name: "calc",
        args: r#"{"expr": "2350*17/100"}"#,
        description: "evaluate arithmetic: + - * / % ^, parentheses, sqrt, abs, ln, log, sin, cos, round(x, digits), min, max, pi, e",
        dangerous: false,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "now",
        args: "{}",
        description: "current local date, time and weekday",
        dangerous: false,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "web_search",
        args: r#"{"query": "..."}"#,
        description: "search the internet, returns numbered sources with snippets",
        dangerous: false,
        web: true,
        code: false,
    },
    ToolSpec {
        name: "fetch",
        args: r#"{"url": "source number or https://...", "query": "what to look for (optional)"}"#,
        description: "download a web page and return its text (the most relevant parts if query is given)",
        dangerous: false,
        web: true,
        code: false,
    },
    ToolSpec {
        name: "paper_search",
        args: r#"{"query": "3-6 English terms, as in titles of papers"}"#,
        description: "find scientific papers in arXiv, Semantic Scholar, PubMed and OpenAlex, returns numbered papers with key sentences of the abstract; add \"from_year\": YYYY only if the user asks for recent papers",
        dangerous: false,
        web: true,
        code: false,
    },
    ToolSpec {
        name: "paper_read",
        args: r#"{"paper": "paper number, DOI or arXiv id", "query": "what to look for, in the language of the paper (optional)"}"#,
        description: "download the open PDF of a paper into the user's documents and return its notes or matching passages with pages",
        dangerous: false,
        web: true,
        code: false,
    },
    ToolSpec {
        name: "memory_find",
        args: r#"{"query": "..."}"#,
        description: "search long-term memory about the user",
        dangerous: false,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "memory_save",
        args: r#"{"fact": "..."}"#,
        description: "remember a personal fact about the user for future conversations; never code, files or task progress",
        dangerous: false,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "task_add",
        args: r#"{"title": "...", "due": "YYYY-MM-DD HH:MM | YYYY-MM-DD | +2h | +3d (optional)"}"#,
        description: "add a task or reminder to the user's to-do list",
        dangerous: false,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "task_list",
        args: r#"{"filter": "open | overdue | today | week | done | all"}"#,
        description: "show the user's tasks with ids and deadlines",
        dangerous: false,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "task_done",
        args: r#"{"id": 1}"#,
        description: "mark a task as completed",
        dangerous: false,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "task_delete",
        args: r#"{"id": 1}"#,
        description: "delete a task (asks the user for confirmation)",
        dangerous: true,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "list_files",
        args: "{}",
        description: "list files in the agent's workspace",
        dangerous: false,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "read_file",
        args: r#"{"path": "notes.md"}"#,
        description: "read a text file from the workspace",
        dangerous: false,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "write_file",
        args: r#"{"path": "notes.md", "content": {"text":true}, "append": false}"#,
        description: "write a text file in the workspace (overwriting asks the user for confirmation)",
        dangerous: true,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "delete_file",
        args: r#"{"path": "notes.md"}"#,
        description: "delete a file from the workspace (asks the user for confirmation)",
        dangerous: true,
        web: false,
        code: false,
    },
    ToolSpec {
        name: "doc_list",
        args: "{}",
        description: "list the user's documents (PDF, Word, Excel, CSV, text)",
        dangerous: false, web: false, code: false,
    },
    ToolSpec {
        name: "doc_search",
        args: r#"{"query": "...", "path": "contract.pdf (optional)"}"#,
        description: "find passages in the documents, returns [file, page] and text",
        dangerous: false, web: false, code: false,
    },
    ToolSpec {
        name: "doc_summary",
        args: r#"{"path": "contract.pdf"}"#,
        description: "key sentences from the whole document, or columns and totals of a table",
        dangerous: false, web: false, code: false,
    },
    ToolSpec {
        name: "doc_read",
        args: r#"{"path": "contract.pdf", "part": 1}"#,
        description: "read a document in order, part by part",
        dangerous: false, web: false, code: false,
    },
    ToolSpec {
        name: "doc_compare",
        args: r#"{"paths": ["a.pdf", "b.pdf"], "query": "(optional)"}"#,
        description: "goal, method, results and limits of 2-4 papers side by side, with pages",
        dangerous: false, web: false, code: false,
    },
    ToolSpec {
        name: "doc_table",
        args: r#"{"path": "paper.pdf", "table": 2}"#,
        description: "extract a table from a PDF by its number; without the number lists the tables",
        dangerous: false, web: false, code: false,
    },
    ToolSpec {
        name: "table_query",
        args: r#"{"path": "sales.xlsx", "op": "sum | avg | min | max | count | list", "column": "Сума", "group_by": "Місто (optional)", "where": "Сума>100; Місто=Київ (optional)", "sheet": "(optional)"}"#,
        description: "compute exact numbers from a spreadsheet or CSV",
        dangerous: false, web: false, code: false,
    },
    ToolSpec {
        name: "code_tree",
        args: r#"{"path": "src", "depth": 2}"#,
        description: "show the project's directory tree",
        dangerous: false,
        web: false,
        code: true,
    },
    ToolSpec {
        name: "code_search",
        args: r#"{"pattern": "fn parse", "path": "src (optional)", "regex": false}"#,
        description: "find text in the project's files, returns file:line: text",
        dangerous: false,
        web: false,
        code: true,
    },
    ToolSpec {
        name: "code_symbol",
        args: r#"{"name":"parse","path":"src","context":true}"#,
        description: "find an exact identifier; context=true adds definition, usage and test snippets; for semantic Rust results give a Rust file path and 1-based line (optional 1-based column)",
        dangerous: false,
        web: false,
        code: true,
    },
    ToolSpec {
        name: "code_read",
        args: r#"{"path": "src/main.rs", "start": 1, "end": 80}"#,
        description: "read a project file with line numbers (up to 80 lines per call)",
        dangerous: false,
        web: false,
        code: true,
    },
    ToolSpec {
        name: "code_edit",
        args: r#"{"path": "src/main.rs", "old": {"text":true}, "new": {"text":true}}"#,
        description: "replace a unique fragment of a project file (copy old exactly from code_read, without line numbers); empty old creates a new file; the user confirms the diff",
        dangerous: true,
        web: false,
        code: true,
    },
    ToolSpec {
        name: "code_edit_batch",
        args: r#"{"edits":[{"path":"Cargo.toml","old":"","new":{"text":true}},{"path":"src/main.rs","old":"","new":{"text":true}}]}"#,
        description: "create or edit multiple project files with one confirmation; use the same path, old and new as code_edit, once per file",
        dangerous: true,
        web: false,
        code: true,
    },
    ToolSpec {
        name: "run_test",
        args: r#"{"path":"src/lib.rs","test":"test_add"}"#,
        description: "run the named Cargo or pytest test selected from a workspace source or test path; omit test to check the containing package or Python test file",
        dangerous: false,
        web: false,
        code: true,
    },
    ToolSpec {
        name: "review_diff",
        args: r#"{"path":"src (optional)"}"#,
        description: "read the local staged and unstaged tracked diff against HEAD in the workspace",
        dangerous: false, web: false, code: true,
    },
    ToolSpec {
        name: "dependency_info",
        args: r#"{"manifest":"Cargo.toml","name":"serde (optional)"}"#,
        description: "inspect Cargo manifest declarations, a named dependency's locked versions and reverse dependencies",
        dangerous: false, web: false, code: true,
    },
    ToolSpec {
        name: "benchmark_compare",
        args: r#"{"baseline":"before.json","candidate":"after.json"}"#,
        description: "compare matching bench_agent.py reports, including correctness, elapsed time, tokens/s and peak RSS",
        dangerous: false, web: false, code: true,
    },
    ToolSpec {
        name: "benchmark_run",
        args: r#"{"binary":"builds/baseline","candidate":"builds/candidate (optional)","model":"models/local","case":"failing_test (optional)","quant":"auto (optional)"}"#,
        description: "run bench_agent.py with a local model and one or two local binaries; compare the pair with an identical scenario; requires confirmation",
        dangerous: true, web: false, code: true,
    },
    ToolSpec {
        name: "run",
        args: r#"{"command": "cargo test"}"#,
        description: "run an allowed command in the project (cargo check/test/clippy, pytest, npm test, go test, git status/diff/log) and get the exit code and output",
        dangerous: false,
        web: false,
        code: true,
    },
];

/// Інструменти, доступні з цими налаштуваннями.
pub fn specs(web: bool, code: bool) -> Vec<ToolSpec> {
    SPECS
        .iter()
        .filter(|s| (web || !s.web) && (code || !s.code) && !(code && sandbox_file_tool(s.name)))
        .cloned()
        .collect()
}

pub(super) fn sandbox_file_tool(name: &str) -> bool {
    matches!(name, "list_files" | "read_file" | "write_file" | "delete_file")
}

/// Результат виклику.
#[derive(Debug)]
pub enum ToolOutcome {
    Done(String),
    /// Знайдені сторінки. Агент нумерує їх і не показує моделі адрес.
    Found(Vec<SearchHit>),
    /// Знайдені наукові статті, ще без номерів.
    Papers(crate::papers::Found),
    Report(super::code::CommandResult),
    /// Дія небезпечна: потрібне підтвердження користувача (опис дії).
    NeedsConfirm(String),
    NeedsBatchConfirm(super::code::PreparedBatch),
}

/// Усе, до чого мають доступ інструменти одного користувача.
pub struct ToolEnv<'a> {
    pub memory: &'a mut MemoryStore,
    pub web: Option<&'a WebClient>,
    /// Пісочниця для файлів: інструменти не бачать нічого поза нею.
    pub sandbox: PathBuf,
    /// Документи, які додав користувач. Агент їх лише читає.
    pub documents: PathBuf,
    pub tasks_path: PathBuf,
    /// Перелік статей з останнього пошуку в цьому чаті.
    pub papers: PathBuf,
    pub now: DateTime<Local>,
    /// Проєкт коду (None — інструменти коду вимкнені).
    pub code: Option<&'a CodeConfig>,
    /// Куди записувати зміни файлів для відкату (None — власна дія користувача).
    pub journal: Option<Journal>,
}

impl ToolEnv<'_> {
    /// Український запит до англійських статей нічого не знайде: краще одразу сказати про це моделі.
    pub(crate) fn foreign_query(&self, tool: &str, args: &Value) -> Option<&'static str> {
        const HINT: &str = "the papers are in English. Repeat the call with \"query\" translated into 2-5 English keywords";
        let query = args["query"].as_str()?;
        if !query.chars().any(|c| ('\u{400}'..='\u{52f}').contains(&c)) {
            return None;
        }
        let library = super::docs::Library { uploads: &self.documents, project: self.code };
        (tool == "paper_search" || tool == "doc_search" && super::docs::needs_translation(library, args["path"].as_str(), query)).then_some(HINT)
    }
}

/// Результат пошуку для людини, з адресами.
pub fn found_text(hits: &[SearchHit]) -> String {
    hits.iter().enumerate().map(|(i, h)| format!("[{}] {}\n{}\n{}", i + 1, h.title, h.url, clip(&h.snippet, 300))).collect::<Vec<_>>().join("\n\n")
}

fn s_arg<'v>(args: &'v Value, k: &str) -> Result<&'v str> {
    args.get(k)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .with_context(|| format!("потрібен рядковий аргумент \"{k}\""))
}

fn id_arg(args: &Value) -> Result<u32> {
    let v = args.get("id").context("потрібен аргумент \"id\"")?;
    v.as_u64()
        .or_else(|| {
            v.as_str()
                .and_then(|s| s.trim().trim_start_matches('#').parse().ok())
        })
        .map(|x| x as u32)
        .context("\"id\" має бути числом")
}

/// Обрізає текст до `n` символів.
pub fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(n).collect();
        t.push_str(" …[обрізано]");
        t
    }
}

/// Безпечний шлях усередині пісочниці: лише відносні компоненти без «..».
pub fn sandbox_path(root: &Path, rel: &str) -> Result<PathBuf> {
    let rel = rel.trim().trim_start_matches("./");
    if rel.is_empty() || rel.len() > 200 {
        bail!("порожній або задовгий шлях");
    }
    let p = Path::new(rel);
    let mut out = root.to_path_buf();
    let mut depth = 0;
    for c in p.components() {
        match c {
            Component::Normal(s) => {
                let s = s.to_str().context("шлях має бути UTF-8")?;
                if s.starts_with('.') {
                    bail!("приховані файли заборонені");
                }
                out.push(s);
                depth += 1;
            }
            _ => bail!("дозволені лише відносні шляхи всередині робочої теки (без «..» і «/»)"),
        }
    }
    if depth > 4 {
        bail!("надто глибока вкладеність тек");
    }
    Ok(out)
}

fn walk(dir: &Path, root: &Path, out: &mut Vec<(String, u64)>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let Ok(md) = e.metadata() else { continue };
        let p = e.path();
        if md.is_dir() {
            walk(&p, root, out);
        } else if md.is_file() {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .to_string();
            out.push((rel, md.len()));
        }
        if out.len() > MAX_FILES * 2 {
            return;
        }
    }
}

pub fn list_sandbox(root: &Path) -> Vec<(String, u64)> {
    let mut v = Vec::new();
    walk(root, root, &mut v);
    v.sort();
    v
}

const WEEKDAYS: [&str; 7] = [
    "понеділок",
    "вівторок",
    "середа",
    "четвер",
    "п'ятниця",
    "субота",
    "неділя",
];

pub fn now_line(now: DateTime<Local>) -> String {
    format!(
        "{} ({}), часовий пояс UTC{}",
        now.format("%Y-%m-%d %H:%M"),
        WEEKDAYS[now.weekday().num_days_from_monday() as usize],
        now.format("%:z")
    )
}

/// Термін для людини: «23.12.2026 (середа), 09:00».
pub fn day_line(due: chrono::NaiveDateTime) -> String {
    let day = format!("{} ({})", due.format("%d.%m.%Y"), WEEKDAYS[due.weekday().num_days_from_monday() as usize]);
    // Дата без часу зберігається як кінець дня.
    if due.format("%H:%M").to_string() == "23:59" { day } else { format!("{day}, {}", due.format("%H:%M")) }
}

/// Завантажує статтю в бібліотеку: у теку `статті` вибраного проєкту або до файлів користувача.
/// Повертає назву документа.
pub(crate) fn add_paper(env: &ToolEnv, reference: &crate::papers::Reference, known: &[crate::papers::Paper]) -> Result<String> {
    let web = env.web.context("доступ до інтернету вимкнено (запустіть сервер з --web)")?;
    let paper = crate::papers::lookup(web, reference, known)?;
    let dir = match env.code {
        Some(project) => project.path(PAPERS_DIR, false)?,
        None => env.documents.clone(),
    };
    let path = crate::papers::download(web, &paper, &dir)?;
    let name = path.file_name().and_then(|n| n.to_str()).context("некоректна назва файлу")?;
    Ok(if env.code.is_some() { format!("{PAPERS_DIR}/{name}") } else { name.to_owned() })
}

/// Виконує інструмент. `confirmed` — користувач уже дозволив небезпечну дію.
pub(super) fn command_for_tool(
    code: &super::code::CodeConfig,
    name: &str,
    args: &Value,
) -> Result<String> {
    if name == "run_test" {
        let test = args.get("test").map(|value| value.as_str().context("test має бути рядком")).transpose()?;
        code.test_command(s_arg(args, "path")?, test)
    } else {
        let command = s_arg(args, "command")?;
        code.parse_command(command)?;
        Ok(command.to_owned())
    }
}

pub fn run_tool(
    env: &mut ToolEnv,
    name: &str,
    args: &Value,
    confirmed: bool,
) -> Result<ToolOutcome> {
    let done = |s: String| Ok(ToolOutcome::Done(s));
    match name {
        "calc" => {
            let e = s_arg(args, "expr")?;
            done(format!("{e} = {}", calc::format(calc::eval(e)?)))
        }
        "now" => done(now_line(env.now)),
        "web_search" => {
            let w = env
                .web
                .context("доступ до інтернету вимкнено (запустіть сервер з --web)")?;
            let hits = w.search(s_arg(args, "query")?)?;
            if hits.is_empty() {
                return done("нічого не знайдено".into());
            }
            Ok(ToolOutcome::Found(hits))
        }
        "fetch" => {
            let w = env
                .web
                .context("доступ до інтернету вимкнено (запустіть сервер з --web)")?;
            let url = s_arg(args, "url")?;
            let (title, text) = w.fetch(url)?;
            let text = match args
                .get("query")
                .and_then(Value::as_str)
                .filter(|q| !q.trim().is_empty())
            {
                Some(q) => crate::sources::from_page(q, url, &text),
                None => text,
            };
            done(format!("{title}\n{}", clip(&text, MAX_OBSERVATION - 100)))
        }
        "paper_search" => {
            let w = env.web.context("доступ до інтернету вимкнено (запустіть сервер з --web)")?;
            let from = args["from_year"].as_i64().or_else(|| args["from_year"].as_str()?.trim().parse().ok()).and_then(|y| i32::try_from(y).ok());
            Ok(ToolOutcome::Papers(crate::papers::search(w, s_arg(args, "query")?, from)?))
        }
        "paper_read" => {
            let wanted = match &args["paper"] {
                Value::Number(n) => n.to_string(),
                _ => s_arg(args, "paper")?.trim_matches(['[', ']', '#']).to_owned(),
            };
            let known = crate::papers::load(&env.papers);
            let reference = match wanted.parse() {
                Ok(number) => crate::papers::Reference::Number(number),
                Err(_) => crate::papers::references(&wanted, &[]).pop().or_else(|| crate::papers::references(&format!("arxiv:{wanted}"), &[]).pop())
                    .context("\"paper\" має бути номером знайденої статті, DOI або номером arXiv")?,
            };
            let name = add_paper(env, &reference, &known)?;
            let library = super::docs::Library { uploads: &env.documents, project: env.code };
            let text = match args["query"].as_str().filter(|q| !q.trim().is_empty()) {
                Some(query) => super::docs::run(library, "doc_search", &serde_json::json!({"path": name, "query": query}))?,
                None => super::docs::run(library, "doc_summary", &serde_json::json!({"path": name}))?,
            };
            done(clip(&text, MAX_OBSERVATION))
        }
        "memory_find" => {
            let found = env.memory.retrieve(s_arg(args, "query")?, 5);
            if found.is_empty() {
                return done("у пам'яті нічого релевантного".into());
            }
            done(
                found
                    .iter()
                    .map(|f| format!("- {}", f.text))
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        }
        "memory_save" => {
            let fact = s_arg(args, "fact")?;
            // Пам'ять спільна для всіх чатів: код звідси потрапляв би у відповіді на інші теми.
            if looks_like_code(fact) {
                bail!("це код, а не факт про користувача. Код зберігають у файл");
            }
            // Ім'я, місто, вік мають свій ключ: нове значення замінює старе.
            let saved: Vec<String> = crate::memory::facts_to_keep(fact).into_iter().map(|(kind, text)| {
                let (key, multi) = kind.unwrap_or_else(|| (format!("{AGENT_KEY}{}", text.to_lowercase()), true));
                let o = env.memory.write(&key, &clip(&text, 300), multi);
                format!("збережено ({o:?})")
            }).collect();
            done(saved.join("\n"))
        }
        "task_add" | "task_list" | "task_done" | "task_delete" => {
            let mut store = TaskStore::load(&env.tasks_path);
            let now = env.now.naive_local();
            let out = match name {
                "task_add" => {
                    let due = args.get("due").and_then(Value::as_str);
                    let t = store.add(s_arg(args, "title")?, due, env.now)?;
                    format!("додано {}", t.line(now))
                }
                "task_list" => {
                    let filter = args.get("filter").and_then(Value::as_str).unwrap_or("open");
                    let list: Vec<_> = match filter {
                        "done" => store.tasks.iter().filter(|t| t.done).cloned().collect(),
                        "all" => store.tasks.clone(),
                        "overdue" => store.open_sorted().into_iter().filter(|t| t.overdue(now)).collect(),
                        "today" | "week" => {
                            let days = if filter == "today" { 0 } else { 6 };
                            let last = now.date() + chrono::Duration::days(days);
                            store.open_sorted().into_iter().filter(|t| t.due_at().is_some_and(|d| d.date() <= last)).collect()
                        }
                        _ => store.open_sorted(),
                    };
                    if list.is_empty() {
                        return done(match filter {
                            "overdue" => "прострочених задач немає",
                            "today" => "на сьогодні задач немає",
                            "week" => "на найближчі 7 днів задач немає",
                            "done" => "виконаних задач немає",
                            _ => "задач немає",
                        }.into());
                    }
                    list.iter()
                        .map(|t| t.line(now))
                        .collect::<Vec<_>>()
                        .join("\n")
                }
                "task_done" => format!(
                    "виконано: {}",
                    store.complete(id_arg(args)?, env.now)?.line(now)
                ),
                _ => {
                    let id = id_arg(args)?;
                    let t = store
                        .tasks
                        .iter()
                        .find(|t| t.id == id)
                        .with_context(|| format!("задачі #{id} немає"))?;
                    if !confirmed {
                        return Ok(ToolOutcome::NeedsConfirm(format!(
                            "Видалити задачу {}",
                            t.line(now)
                        )));
                    }
                    format!("видалено {}", store.delete(id)?.line(now))
                }
            };
            store.save(&env.tasks_path)?;
            done(out)
        }
        _ if super::docs::TOOLS.contains(&name) => {
            let library = super::docs::Library { uploads: &env.documents, project: env.code };
            done(clip(&super::docs::run(library, name, args)?, MAX_OBSERVATION))
        }
        "list_files" => {
            let files = list_sandbox(&env.sandbox);
            if files.is_empty() {
                return done("робоча тека порожня".into());
            }
            done(
                files
                    .iter()
                    .map(|(p, n)| format!("{p} ({n} байт)"))
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        }
        "read_file" => {
            let p = sandbox_path(&env.sandbox, s_arg(args, "path")?)?;
            let bytes = std::fs::read(&p).context("файл не знайдено")?;
            done(clip(&String::from_utf8_lossy(&bytes), MAX_OBSERVATION))
        }
        "write_file" => {
            let rel = s_arg(args, "path")?;
            let p = sandbox_path(&env.sandbox, rel)?;
            let content = args
                .get("content")
                .and_then(Value::as_str)
                .context("потрібен аргумент \"content\"")?;
            let append = args.get("append").and_then(Value::as_bool).unwrap_or(false);
            let exists = p.is_file();
            let old_len = if exists {
                std::fs::metadata(&p)?.len()
            } else {
                0
            };
            let new_len = if append {
                old_len as usize + content.len()
            } else {
                content.len()
            };
            if new_len > MAX_FILE_BYTES {
                bail!("файл більший за {} КБ", MAX_FILE_BYTES / 1024);
            }
            let files = list_sandbox(&env.sandbox);
            let total: u64 = files.iter().map(|f| f.1).sum::<u64>() - old_len + new_len as u64;
            if total > MAX_SANDBOX_BYTES {
                bail!(
                    "робоча тека переповнена (ліміт {} МБ)",
                    MAX_SANDBOX_BYTES / 1024 / 1024
                );
            }
            if !exists && files.len() >= MAX_FILES {
                bail!("забагато файлів (ліміт {MAX_FILES})");
            }
            if exists && !append && !confirmed {
                return Ok(ToolOutcome::NeedsConfirm(format!(
                    "Перезаписати файл {rel} ({old_len} байт) новим вмістом ({} байт)",
                    content.len()
                )));
            }
            let mut body = if append && exists { std::fs::read(&p)? } else { vec![] };
            body.extend_from_slice(content.as_bytes());
            std::fs::create_dir_all(&env.sandbox)?;
            Journal::write(env.journal.as_ref(), &env.sandbox, &[(&p, Some(&body))], || {
                if let Some(d) = p.parent() {
                    std::fs::create_dir_all(d)?;
                }
                Ok(std::fs::write(&p, &body)?)
            })?;
            done(format!(
                "{} {rel} ({new_len} байт)",
                if append {
                    "дописано у"
                } else if exists {
                    "перезаписано"
                } else {
                    "створено"
                }
            ))
        }
        "delete_file" => {
            let rel = s_arg(args, "path")?;
            let p = sandbox_path(&env.sandbox, rel)?;
            if !p.is_file() {
                bail!("файл {rel} не знайдено");
            }
            if !confirmed {
                return Ok(ToolOutcome::NeedsConfirm(format!("Видалити файл {rel}")));
            }
            Journal::write(env.journal.as_ref(), &env.sandbox, &[(&p, None)], || Ok(std::fs::remove_file(&p)?))?;
            done(format!("видалено {rel}"))
        }
        "code_tree" | "code_search" | "code_symbol" | "code_read" | "code_edit" | "code_edit_batch" | "run" | "run_test"
        | "review_diff" | "dependency_info" | "benchmark_compare" | "benchmark_run" => {
            let c = env
                .code
                .context("інструменти коду вимкнені: виберіть проєкт у чаті або запустіть сервер з --agent-workspace DIR")?;
            let path = args.get("path").and_then(Value::as_str).unwrap_or("");
            let num = |k: &str| {
                args.get(k).and_then(|v| {
                    v.as_u64()
                        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
                })
            };
            match name {
                "review_diff" => {
                    let scope = c.path(path, false)?;
                    let rel = scope.strip_prefix(&c.root)?.to_str().context("некоректний шлях")?;
                    let cmd = ["git", "--no-pager", "--literal-pathspecs", "diff", "--no-color",
                        "--no-ext-diff", "--no-textconv", "--ignore-submodules=all", "HEAD", "--", rel]
                        .map(str::to_owned);
                    let mut args = cmd.to_vec();
                    if rel.is_empty() { args.pop(); }
                    let mut report = c.run_argv(&args, "git diff HEAD (tracked files)", MAX_OBSERVATION, true)?;
                    if report.ok && !report.log.contains("diff --git") {
                        report.summary.push_str("\nНемає змін у відстежуваних файлах для цього шляху. Нові невідстежувані файли не входять у diff.");
                    }
                    Ok(ToolOutcome::Report(report))
                }
                "dependency_info" => {
                    let manifest = args["manifest"].as_str().unwrap_or("Cargo.toml");
                    done(clip(&super::project_reports::dependencies(c, manifest, args["name"].as_str())?, MAX_OBSERVATION))
                }
                "benchmark_compare" => done(clip(&super::project_reports::compare(
                    c, s_arg(args, "baseline")?, s_arg(args, "candidate")?,
                )?, MAX_OBSERVATION)),
                "benchmark_run" => {
                    let script = c.path("scripts/bench_agent.py", true)?;
                    let binary = c.path(s_arg(args, "binary")?, true)?;
                    let model = c.path(s_arg(args, "model")?, true)?;
                    anyhow::ensure!(script.is_file() && binary.is_file() && model.is_dir(), "потрібні файл скрипту, бінарник і тека моделі");
                    let case = args["case"].as_str();
                    let quant = args["quant"].as_str().unwrap_or("auto");
                    anyhow::ensure!(case.is_none_or(|v| matches!(v, "scaffold" | "failing_test" | "issue")), "невідомий сценарій");
                    anyhow::ensure!(matches!(quant, "auto" | "none" | "int8" | "int4"), "невідома квантизація");
                    let mut argv = vec!["python3".into(), script.display().to_string(), "--binary".into(),
                        binary.display().to_string(), "--model".into(), model.display().to_string(),
                        "--quant".into(), quant.into()];
                    if let Some(case) = case {
                        argv.extend(["--case".into(), case.into()]);
                    }
                    let candidate = args.get("candidate").map(|value| {
                        let path = c.path(value.as_str().context("candidate має бути шляхом")?, true)?;
                        anyhow::ensure!(path.is_file(), "candidate має бути файлом");
                        Ok::<_, anyhow::Error>(path)
                    }).transpose()?;
                    let description = match &candidate {
                        Some(other) => format!("Порівняти benchmark у {}: {} і {}", c.root.display(), argv.join(" "), other.display()),
                        None => format!("Запустити benchmark у {}: {}", c.root.display(), argv.join(" ")),
                    };
                    if !confirmed {
                        return Ok(ToolOutcome::NeedsConfirm(description));
                    }
                    let Some(candidate) = candidate else {
                        return Ok(ToolOutcome::Report(c.run_argv(&argv, &description, MAX_OBSERVATION, true)?));
                    };
                    let (before_report, before) = c.run_argv_capture(&argv, "Benchmark baseline", MAX_OBSERVATION, true)?;
                    let before: Value = match serde_json::from_str(&before) {
                        Ok(value) => value,
                        Err(_) => return Ok(ToolOutcome::Report(before_report)),
                    };
                    argv[3] = candidate.display().to_string();
                    let (after_report, after) = c.run_argv_capture(&argv, "Benchmark candidate", MAX_OBSERVATION, true)?;
                    let summary = serde_json::from_str(&after).map_err(anyhow::Error::from)
                        .and_then(|after| super::project_reports::compare_results(&before, &after));
                    Ok(ToolOutcome::Report(super::code::CommandResult {
                        ok: before_report.ok && after_report.ok && summary.is_ok(),
                        summary: summary.unwrap_or_else(|err| format!("Не вдалося порівняти звіти: {err:#}")),
                        log: format!("{}\n\n{}", before_report.log, after_report.log),
                    }))
                }
                "code_tree" => done(clip(
                    &c.tree(path, num("depth").unwrap_or(2) as usize)?,
                    MAX_OBSERVATION,
                )),
                "code_search" => {
                    let re = args.get("regex").and_then(Value::as_bool).unwrap_or(false);
                    done(clip(
                        &c.search(s_arg(args, "pattern")?, path, re)?,
                        MAX_OBSERVATION,
                    ))
                }
                "code_symbol" => {
                    let symbol = s_arg(args, "name")?;
                    let context = args["context"].as_bool().unwrap_or(false);
                    let text = match num("line") {
                        Some(line) => c.semantic_symbol(symbol, path, line as usize, num("column").map(|n| n as usize), context)?,
                        None => c.symbol_context(symbol, path, context)?,
                    };
                    done(clip(&text, MAX_OBSERVATION))
                }
                "code_read" => {
                    let start = num("start").unwrap_or(1) as usize;
                    let end = num("end").map(|e| e as usize);
                    done(clip(
                        &c.read(s_arg(args, "path")?, start, end)?,
                        MAX_OBSERVATION,
                    ))
                }
                "code_edit_batch" => {
                    let edits = serde_json::from_value(args["edits"].clone())
                        .context("потрібен масив edits з полями path, old і new")?;
                    let batch = c.prepare_batch(edits)?;
                    if confirmed {
                        let log = batch.preview.clone();
                        Ok(ToolOutcome::Report(super::code::CommandResult {
                            summary: batch.apply(Some(c), env.journal.as_ref())?,
                            log,
                            ok: true,
                        }))
                    } else {
                        Ok(ToolOutcome::NeedsBatchConfirm(batch))
                    }
                }
                "code_edit" => {
                    let rel = s_arg(args, "path")?;
                    let path = c.path(rel, false)?;
                    anyhow::ensure!(path != c.root, "path має вказувати на файл у workspace");
                    let rel = path.strip_prefix(&c.root)?.to_str().context("некоректний шлях UTF-8")?;
                    let old = args.get("old").and_then(Value::as_str).unwrap_or("");
                    let new = args
                        .get("new")
                        .and_then(Value::as_str)
                        .with_context(|| format!(
                            "code_edit path={rel} потребує рядка new із текстом заміни. Для створення задайте old=\"\" і повний вміст у new. Для зміни прочитайте {rel} через code_read. Якщо файл уже записано і більше змін не потрібно, дайте фінальну відповідь."
                        ))?;
                    if old.is_empty()
                        && path.metadata().is_ok_and(|m| m.is_file() && m.len() == new.len() as u64)
                        && std::fs::read_to_string(&path).is_ok_and(|text| text == new)
                    {
                        return done(format!("Файл {rel} уже містить цей текст. Повторний запис пропущено."));
                    }
                    let (p, body, diff) = c.prepare_edit(rel, old, new)?;
                    if !confirmed {
                        return Ok(ToolOutcome::NeedsConfirm(format!("{}\n{}", p.display(), clip(&diff, 1500))));
                    }
                    Journal::write(env.journal.as_ref(), &c.root, &[(&p, Some(body.as_bytes()))], || {
                        if let Some(d) = p.parent() {
                            std::fs::create_dir_all(d)?;
                        }
                        Ok(std::fs::write(&p, &body)?)
                    })?;
                    Ok(ToolOutcome::Report(super::code::CommandResult {
                        summary: format!("Записано {rel}"),
                        log: diff,
                        ok: true,
                    }))
                }
                _ => {
                    let command = command_for_tool(c, name, args)?;
                    let mut report = c.run_diagnostic(&command, MAX_OBSERVATION)?;
                    if name == "run_test" && report.ok && command.starts_with("cargo test")
                        && !report.log.lines().any(|line| {
                            line.strip_prefix("test result: ok. ").and_then(|rest| rest.split_once(" passed"))
                                .and_then(|(count, _)| count.parse::<usize>().ok()).is_some_and(|n| n > 0)
                        })
                    {
                        report.ok = false;
                        report.summary.push_str("\nНе виконано жодного тесту. Перевірте ім'я та шлях.");
                    }
                    if name == "run_test" && !report.ok && report.log.contains("no tests ran") {
                        // Без цього мала модель сприймає порожній запуск як помилку й дописує тести у файл із кодом.
                        report.summary = format!(
                            "{command}\nТут немає тестів. Новий тест потрібен, лише якщо про нього просили. Інакше завершіть завдання й скажіть, що зміни не перевірено тестами."
                        );
                    }
                    Ok(ToolOutcome::Report(report))
                }
            }
        }
        _ => bail!(
            "невідомий інструмент «{name}»; доступні: {}",
            specs(env.web.is_some(), env.code.is_some())
                .iter()
                .map(|s| s.name)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn env<'a>(dir: &Path, mem: &'a mut MemoryStore) -> ToolEnv<'a> {
        ToolEnv {
            memory: mem,
            web: None,
            sandbox: dir.join("files"),
            documents: dir.join("docs"),
            tasks_path: dir.join("tasks.json"),
            papers: dir.join("papers.json"),
            now: Local::now(),
            code: None,
            journal: None,
        }
    }

    fn ok(o: Result<ToolOutcome>) -> String {
        match o.unwrap() {
            ToolOutcome::Done(s) => s,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn sandbox_rejects_escapes() {
        let root = Path::new("/tmp/x");
        for bad in ["../etc/passwd", "/etc/passwd", "a/../../b", ".ssh/key", ""] {
            assert!(sandbox_path(root, bad).is_err(), "{bad}");
        }
        assert_eq!(
            sandbox_path(root, "notes/a.md").unwrap(),
            root.join("notes/a.md")
        );
    }

    #[test]
    fn files_tasks_and_confirmation() {
        let dir = std::env::temp_dir().join(format!("kerno-tools-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut mem = MemoryStore::new(64);
        let mut e = env(&dir, &mut mem);

        assert_eq!(
            ok(run_tool(
                &mut e,
                "calc",
                &json!({"expr": "2350*17/100"}),
                false
            )),
            "2350*17/100 = 399.5"
        );
        assert!(ok(run_tool(
            &mut e,
            "write_file",
            &json!({"path": "a.md", "content": "hello"}),
            false
        ))
        .contains("створено"));
        assert!(ok(run_tool(
            &mut e,
            "write_file",
            &json!({"path": "a.md", "content": " world", "append": true}),
            false
        ))
        .contains("дописано"));
        assert_eq!(
            ok(run_tool(
                &mut e,
                "read_file",
                &json!({"path": "a.md"}),
                false
            )),
            "hello world"
        );
        // перезапис і видалення — лише з підтвердженням
        assert!(matches!(
            run_tool(
                &mut e,
                "write_file",
                &json!({"path": "a.md", "content": "x"}),
                false
            )
            .unwrap(),
            ToolOutcome::NeedsConfirm(_)
        ));
        assert_eq!(
            ok(run_tool(
                &mut e,
                "read_file",
                &json!({"path": "a.md"}),
                false
            )),
            "hello world"
        );
        assert!(matches!(
            run_tool(&mut e, "delete_file", &json!({"path": "a.md"}), false).unwrap(),
            ToolOutcome::NeedsConfirm(_)
        ));
        ok(run_tool(
            &mut e,
            "delete_file",
            &json!({"path": "a.md"}),
            true,
        ));
        assert!(run_tool(&mut e, "read_file", &json!({"path": "a.md"}), false).is_err());
        assert!(run_tool(
            &mut e,
            "read_file",
            &json!({"path": "../tasks.json"}),
            false
        )
        .is_err());

        assert!(ok(run_tool(
            &mut e,
            "task_add",
            &json!({"title": "Здати звіт", "due": "+2h"}),
            false
        ))
        .contains("#1 Здати звіт"));
        ok(run_tool(
            &mut e,
            "task_add",
            &json!({"title": "Купити хліб"}),
            false,
        ));
        let list = ok(run_tool(&mut e, "task_list", &json!({}), false));
        assert!(list.contains("#1") && list.contains("#2"), "{list}");
        ok(run_tool(&mut e, "task_done", &json!({"id": "#1"}), false));
        assert!(!ok(run_tool(
            &mut e,
            "task_list",
            &json!({"filter": "open"}),
            false
        ))
        .contains("#1"));
        assert!(matches!(
            run_tool(&mut e, "task_delete", &json!({"id": 2}), false).unwrap(),
            ToolOutcome::NeedsConfirm(_)
        ));

        ok(run_tool(
            &mut e,
            "memory_save",
            &json!({"fact": "Користувач любить каву"}),
            false,
        ));
        assert!(ok(run_tool(
            &mut e,
            "memory_find",
            &json!({"query": "любить каву"}),
            false
        ))
        .contains("каву"));
        assert!(run_tool(&mut e, "web_search", &json!({"query": "x"}), false).is_err());
        assert!(run_tool(&mut e, "rm", &json!({}), false).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
