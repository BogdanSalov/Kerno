//! Перевірка коду, який написала модель: збирання без запуску.
//!
//! - C, C++ і Rust перевіряє компілятор із цього комп'ютера (`g++ -fsyntax-only`, `rustc --emit=metadata`):
//!   він знаходить і пропущені `#include`, і помилки типів, але програми не створює.
//! - Python розбирає сам `python3`, не виконуючи.
//! - Решту мов, уривки коду й код зі сторонніми бібліотеками перевіряє вбудований tree-sitter:
//!   лише синтаксис, зате нічого встановлювати не треба.
//!
//! Помилки, для яких компілятор сам називає виправлення (`#include`, `use`, `;`), виправляє сервер.
//! Решту отримує модель. Код замінюється, лише коли виправлений варіант пройшов перевірку.

use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use serde_json::Value;

use super::code::CodeConfig;
use super::save::code_blocks;

/// Скільки разів за одну відповідь модель переписує код. На ноутбуці кожен раз — це хвилини.
const MAX_REWRITES: usize = 2;
/// Скільки разів поспіль сервер застосовує підказки компілятора: нові помилки видно лише після попередніх.
const MAX_HINT_ROUNDS: usize = 4;
const MAX_ERRORS: usize = 5;
const TIMEOUT: Duration = Duration::from_secs(20);
const MAX_MEMORY: u64 = 3 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Language {
    C,
    Cpp,
    Rust,
    Python,
    JavaScript,
    TypeScript,
    Tsx,
    Java,
    Go,
    Bash,
    CSharp,
}

use Language::*;

/// Мови програмування, для яких перевірки немає: про це треба сказати, а не мовчати.
const UNSUPPORTED: &[(&str, &str)] = &[
    ("kotlin", "Kotlin"), ("kt", "Kotlin"), ("swift", "Swift"), ("php", "PHP"), ("ruby", "Ruby"), ("rb", "Ruby"), ("lua", "Lua"),
    ("scala", "Scala"), ("dart", "Dart"), ("zig", "Zig"), ("haskell", "Haskell"), ("r", "R"), ("perl", "Perl"), ("pascal", "Pascal"), ("sql", "SQL"),
];

static MAIN: LazyLock<Regex> = LazyLock::new(|| regex(r"(?m)^\s*(?:int|auto|void)\s+main\s*\("));
static RUST_MAIN: LazyLock<Regex> = LazyLock::new(|| regex(r"(?m)^\s*(?:pub\s+)?fn\s+main\s*\("));
static RUST_USE: LazyLock<Regex> = LazyLock::new(|| regex(r"(?m)^\s*use\s+\w+"));
static INCLUDE: LazyLock<Regex> = LazyLock::new(|| regex(r"(?m)^[ \t]*#[ \t]*(?:include|include_next|import|embed)\b[ \t]*(.*)$"));
static PLAIN_HEADER: LazyLock<Regex> = LazyLock::new(|| regex(r#"^[<"][\w+-][\w./+-]*[>"]"#));
static READS_FILES: LazyLock<Regex> = LazyLock::new(|| regex(r"\binclude(?:_str|_bytes)?\s*!|\bpath\s*="));
/// Повідомлення g++, clang і нашого сценарію для Python.
static ERROR: LazyLock<Regex> = LazyLock::new(|| regex(r"^code\.\w+:(\d+):(?:\d+:)? (?:fatal )?error: (.*)$"));
static FIXIT: LazyLock<Regex> = LazyLock::new(|| regex(r#"^fix-it:"code\.\w+":\{(\d+):(\d+)-(\d+):(\d+)\}:"(.*)"$"#));
static HEADER: LazyLock<Regex> = LazyLock::new(|| regex(r"#include (<[\w./]+>)|include (?:the header )?'?(<[\w./]+>)"));
static NAME: LazyLock<Regex> = LazyLock::new(|| {
    regex(r"^(?:no matching function for call to '(?:std::)?(\w+)|'(\w+)' is not a member of 'std'|no member named '(\w+)' in namespace 'std'|'(\w+)' was not declared|use of undeclared identifier '(\w+)')")
});

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("вираз перевірено тестами")
}

/// Імена, для яких компілятори не підказують заголовок (перевірено на g++ 13 і clang 18).
const HEADERS: &[(&str, &[&str])] = &[
    ("<algorithm>", &[
        "find", "find_if", "find_if_not", "sort", "stable_sort", "partial_sort", "nth_element", "is_sorted", "reverse", "rotate", "unique", "count",
        "count_if", "copy", "copy_if", "copy_n", "transform", "fill", "fill_n", "generate", "remove", "remove_if", "replace", "replace_if", "for_each",
        "all_of", "any_of", "none_of", "max_element", "min_element", "minmax_element", "minmax", "min", "max", "clamp", "binary_search", "lower_bound",
        "upper_bound", "equal_range", "merge", "set_union", "set_intersection", "set_difference", "includes", "next_permutation", "prev_permutation",
        "make_heap", "push_heap", "pop_heap", "sort_heap", "shuffle", "partition", "stable_partition", "search", "adjacent_find", "equal", "mismatch",
    ]),
    ("<numeric>", &["accumulate", "iota", "inner_product", "partial_sum", "adjacent_difference", "reduce", "gcd", "lcm"]),
    ("<cmath>", &["sqrt", "pow", "abs", "fabs", "floor", "ceil", "round", "sin", "cos", "tan", "exp", "log", "log2", "log10", "hypot", "fmod"]),
];

impl Language {
    fn from_label(label: &str) -> Option<Self> {
        Some(match label {
            "c" => C,
            "cpp" | "c++" | "cc" | "cxx" | "hpp" | "с++" => Cpp,
            "rust" | "rs" => Rust,
            "python" | "py" | "python3" => Python,
            "javascript" | "js" | "jsx" | "mjs" => JavaScript,
            "typescript" | "ts" => TypeScript,
            "tsx" => Tsx,
            "java" => Java,
            "go" | "golang" => Go,
            "bash" | "sh" | "shell" => Bash,
            "csharp" | "cs" | "c#" | "с#" => CSharp,
            _ => return None,
        })
    }

    /// Мова блоку без підпису, якщо її видно з першого погляду.
    fn guess(code: &str) -> Option<Self> {
        if code.contains("#include") {
            let cpp = ["std::", "using namespace", "<iostream>", "template", "class "].iter().any(|sign| code.contains(sign));
            Some(if cpp { Cpp } else { C })
        } else {
            RUST_MAIN.is_match(code).then_some(Rust)
        }
    }

    fn from_path(path: &str) -> Option<Self> {
        match path.rsplit_once('.')?.1 {
            // Заголовок .h буває і C, і C++, а окремо його не збирають.
            "h" | "hpp" => None,
            extension => Self::from_label(extension),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            C => "C",
            Cpp => "C++",
            Rust => "Rust",
            Python => "Python",
            JavaScript => "JavaScript",
            TypeScript | Tsx => "TypeScript",
            Java => "Java",
            Go => "Go",
            Bash => "Bash",
            CSharp => "C#",
        }
    }

    fn grammar(self) -> tree_sitter::Language {
        match self {
            C => tree_sitter_c::LANGUAGE.into(),
            Cpp => tree_sitter_cpp::LANGUAGE.into(),
            Rust => tree_sitter_rust::LANGUAGE.into(),
            Python => tree_sitter_python::LANGUAGE.into(),
            JavaScript => tree_sitter_javascript::LANGUAGE.into(),
            TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
            Java => tree_sitter_java::LANGUAGE.into(),
            Go => tree_sitter_go::LANGUAGE.into(),
            Bash => tree_sitter_bash::LANGUAGE.into(),
            CSharp => tree_sitter_c_sharp::LANGUAGE.into(),
        }
    }

    /// Компілятори в порядку спроб і файл, який вони перевіряють.
    fn compilers(self) -> (&'static [&'static str], &'static str) {
        match self {
            C => (&["gcc", "clang", "cc"], "code.c"),
            Cpp => (&["g++", "clang++", "c++"], "code.cpp"),
            Rust => (&["rustc"], "code.rs"),
            Python => (&["python3", "python"], "code.py"),
            _ => (&[], ""),
        }
    }

    /// Чи можна зібрати код окремо. Уривок посилається на те, чого в ньому немає,
    /// і компілятор знайшов би помилки там, де їх немає. `only` — іншого коду цією мовою поруч немає.
    fn complete(self, code: &str, only: bool) -> bool {
        match self {
            C | Cpp => MAIN.is_match(code) || only && code.contains("#include"),
            Rust => RUST_MAIN.is_match(code) || only && RUST_USE.is_match(code),
            _ => true,
        }
    }

    /// Чи просить код компілятор прочитати сторонні файли комп'ютера.
    fn reads_files(self, code: &str) -> bool {
        match self {
            C | Cpp => INCLUDE.captures_iter(code).any(|c| !PLAIN_HEADER.is_match(&c[1]) || c[1].contains("..")),
            Rust => READS_FILES.is_match(code),
            _ => false,
        }
    }
}

/// Виправлення, яке назвав сам компілятор.
#[derive(Clone, Debug, PartialEq)]
enum Hint {
    Include(String),
    /// Заміна байтів `start..end`; одна підказка може мати кілька таких частин.
    Edit(Vec<(usize, usize, String)>),
}

#[derive(Debug, Default)]
pub(crate) struct Report {
    /// Програма, яка перевіряла; None — лише синтаксис через tree-sitter.
    tool: Option<&'static str>,
    pub(crate) errors: Vec<String>,
    total: usize,
    hints: Vec<Hint>,
    /// Що варто знати про успішну перевірку.
    note: &'static str,
}

impl Report {
    pub(crate) fn ok(&self) -> bool {
        self.total == 0
    }

    fn found(tool: Option<&'static str>, mut errors: Vec<String>, hints: Vec<Hint>) -> Self {
        errors.dedup();
        let total = errors.len();
        errors.truncate(MAX_ERRORS);
        Self { tool, errors, total, hints, note: "" }
    }

    /// Перевірка без зауважень, словами для людини.
    pub(crate) fn passed(&self) -> String {
        match self.tool {
            Some("python3" | "python") => "синтаксис правильний (python3, без запуску)".into(),
            Some(tool) => format!("код збирається ({tool}, без запуску){}", self.note),
            None => format!("синтаксис правильний{}", if self.note.is_empty() { ". Типи й бібліотеки не перевірено" } else { self.note }),
        }
    }

    fn failed(&self) -> &'static str {
        match self.tool {
            Some("python3" | "python") | None => "у коді є синтаксичні помилки",
            Some(_) => "код не збирається",
        }
    }
}

/// Чому компілятор не дав відповіді про сам код.
enum Unavailable {
    NoTool,
    /// Коду бракує сторонньої бібліотеки або сусіднього файлу.
    Dependency,
    /// Тайм-аут, «Стоп» або збій самого компілятора.
    Broken,
}

/// Перевіряє код. `beside` — тека, де лежать його власні заголовки; `only` — див. [`Language::complete`].
fn check(language: Language, code: &str, beside: Option<&Path>, only: bool) -> Report {
    let (tools, _) = language.compilers();
    let note = if tools.is_empty() {
        ""
    } else if !language.complete(code, only) {
        ". Це уривок, тож компілятор його не перевіряв"
    } else if language.reads_files(code) {
        ". Код читає сторонні файли, тож компілятор його не перевіряв"
    } else {
        match compile(language, code, beside) {
            Ok(report) => return report,
            Err(Unavailable::NoTool) => ". Компілятора на комп'ютері немає, тож решту не перевірено",
            Err(Unavailable::Dependency) => ". Потрібних бібліотек чи файлів немає, тож компілятор решту не перевірив",
            Err(Unavailable::Broken) => ". Компілятор не завершив перевірку",
        }
    };
    let mut report = syntax(language, code);
    report.note = note;
    report
}

/// Синтаксис через tree-sitter.
fn syntax(language: Language, code: &str) -> Report {
    let mut parser = tree_sitter::Parser::new();
    let mut parse = |code: &str| {
        parser.set_language(&language.grammar()).expect("версія граматики підходить до tree-sitter");
        parser.parse(code, None).expect("мову задано, а час не обмежено")
    };
    let mut tree = parse(code);
    if !tree.root_node().has_error() {
        return Report::default();
    }
    // Команди Go поза функцією — звичайний уривок.
    if language == Go && !code.contains("package ") {
        let wrapped = parse(&format!("package main; func _() {{ {code}\n}}"));
        if !wrapped.root_node().has_error() {
            return Report::default();
        }
        if !code.contains("func ") {
            tree = wrapped;
        }
    }
    let mut errors = Vec::new();
    broken_nodes(tree.root_node(), &mut errors);
    Report::found(None, errors, vec![])
}

fn broken_nodes(node: tree_sitter::Node, errors: &mut Vec<String>) {
    let line = node.start_position().row + 1;
    if node.is_missing() {
        errors.push(format!("рядок {line}: бракує «{}»", node.kind()));
        return;
    }
    let before = errors.len();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor).filter(|child| child.has_error()) {
        broken_nodes(child, errors);
    }
    // Найглибша помилка найточніша.
    if node.is_error() && errors.len() == before {
        let end = node.end_position().row + 1;
        errors.push(if end > line { format!("рядки {line}–{end}: синтаксична помилка") } else { format!("рядок {line}: синтаксична помилка") });
    }
}

const PYTHON: &str = "import ast, sys, textwrap\n\
try:\n    ast.parse(textwrap.dedent(open('code.py', encoding='utf-8').read()))\n\
except SyntaxError as e:\n    print(f'code.py:{e.lineno or 1}: error: {e.msg}')\n    sys.exit(1)\n";

fn compile(language: Language, code: &str, beside: Option<&Path>) -> Result<Report, Unavailable> {
    let (tools, file) = language.compilers();
    let dir = tempfile::tempdir().map_err(|_| Unavailable::Broken)?;
    std::fs::write(dir.path().join(file), code).map_err(|_| Unavailable::Broken)?;
    let mut place = CodeConfig::new(dir.path(), &[], TIMEOUT).map_err(|_| Unavailable::Broken)?;
    place.max_time = TIMEOUT * 2;
    place.max_memory = Some(MAX_MEMORY);
    for &tool in tools {
        let run = |extra: &[&str]| -> Option<(bool, String)> {
            let args: &[&str] = match language {
                Rust => &["--edition=2021", "--emit=metadata", "--error-format=json", "--cap-lints=allow", file],
                Python => &["-I", "-S", "-W", "ignore", "-c", PYTHON],
                // З -w gcc замовчав би й невідому функцію.
                C => &["-fsyntax-only", "-Werror=implicit-function-declaration", "-fdiagnostics-parseable-fixits", file],
                _ => &["-fsyntax-only", "-w", "-fdiagnostics-parseable-fixits", file],
            };
            let mut argv: Vec<String> = [tool].iter().chain(args).chain(extra).map(|s| s.to_string()).collect();
            if language == Rust && !RUST_MAIN.is_match(code) {
                argv.push("--crate-type=lib".into());
            }
            if let (C | Cpp, Some(beside)) = (language, beside) {
                argv.extend(["-iquote".into(), beside.display().to_string()]);
            }
            // Err — такої програми немає або завдання зупинили.
            place.run_argv(&argv, tool, 0, false).ok().map(|report| (report.ok, report.log))
        };
        let Some((ok, log)) = run(&[]) else {
            if crate::progress::check().is_err() {
                return Err(Unavailable::Broken);
            }
            continue;
        };
        if ok {
            return Ok(Report { tool: Some(tool), ..Report::default() });
        }
        let (errors, hints) = if language == Rust { rust_errors(&log)? } else { errors(language, code, &log)? };
        if errors.is_empty() {
            // Компілятор не запрацював (наприклад, rustup без набору інструментів), а код ні до чого.
            return Err(Unavailable::Broken);
        }
        if language == Cpp && run(&["-std=c++20"]).is_some_and(|(ok, _)| ok) {
            return Ok(Report { tool: Some(tool), note: ". Для збирання додайте -std=c++20", ..Report::default() });
        }
        return Ok(Report::found(Some(tool), errors, hints));
    }
    Err(Unavailable::NoTool)
}

type Found = (Vec<String>, Vec<Hint>);

fn errors(language: Language, code: &str, log: &str) -> Result<Found, Unavailable> {
    let (mut errors, mut hints) = (Vec::new(), Vec::new());
    for line in log.lines() {
        if let Some(found) = ERROR.captures(line) {
            let text = &found[2];
            if text.ends_with("No such file or directory") || text.ends_with("file not found") {
                return Err(Unavailable::Dependency);
            }
            errors.push(format!("рядок {}: {text}", &found[1]));
            let name = NAME.captures(text).and_then(|c| c.iter().skip(1).flatten().next());
            if let Some((header, _)) = name.filter(|_| language == Cpp).and_then(|name| HEADERS.iter().find(|(_, names)| names.contains(&name.as_str()))) {
                hints.push(Hint::Include(header.to_string()));
            }
        } else if let Some(found) = FIXIT.captures(line) {
            // Приймається тільки вставка «;»: решта підказок («можливо, ви мали на увазі…») лише здогади.
            if found[5] == *";" && found[1] == found[3] && found[2] == found[4] {
                let number = |i: usize| found[i].parse::<usize>().unwrap_or(1).max(1) - 1;
                // Стовпець g++ рахує в байтах.
                let at = code.split_inclusive('\n').take(number(1)).map(str::len).sum::<usize>() + number(2);
                hints.push(Hint::Edit(vec![(at, at, ";".into())]));
            }
        }
        if let Some(found) = HEADER.captures(line).filter(|_| matches!(language, C | Cpp) && line.contains(" note: ")) {
            hints.push(Hint::Include(found.get(1).or(found.get(2)).map_or("", |m| m.as_str()).to_owned()));
        }
    }
    Ok((errors, hints))
}

fn rust_errors(log: &str) -> Result<Found, Unavailable> {
    let (mut errors, mut hints) = (Vec::new(), Vec::new());
    for line in log.lines().filter(|line| line.starts_with('{')) {
        let Ok(message) = serde_json::from_str::<Value>(line) else { continue };
        let spans = message["spans"].as_array().map_or(&[][..], Vec::as_slice);
        // Підсумкові рядки («aborting due to…») місця в коді не мають.
        let Some(at) = spans.iter().find(|s| s["is_primary"] == true).filter(|_| message["level"] == "error") else { continue };
        let children = message["children"].as_array().map_or(&[][..], Vec::as_slice);
        let hint = children.iter().find_map(rust_hint);
        let missing = |v: &Value| v["message"].as_str().is_some_and(|m| m.contains("missing a crate") || m.contains("missing crate"));
        let code = message["code"]["code"].as_str().unwrap_or_default();
        if matches!(code, "E0463" | "E0583") || hint.is_none() && (missing(&message) || children.iter().any(missing)
            || spans.iter().any(|s| s["label"].as_str().is_some_and(|l| l.contains("missing crate")))) {
            return Err(Unavailable::Dependency);
        }
        let text = message["message"].as_str().unwrap_or_default();
        // Порада rustc часто і є виправленням; мала модель сама до нього не здогадується.
        let advice = children.iter().filter(|c| c["level"] == "help").find_map(|c| {
            let new = c["spans"].as_array()?.iter().find_map(|s| s["suggested_replacement"].as_str())?.trim_matches([' ', ':', '\n']);
            Some(format!(" ({}: {new})", c["message"].as_str()?.lines().next()?))
        }).unwrap_or_default();
        errors.push(format!("рядок {}: {text}{advice}", at["line_start"]));
        hints.extend(hint);
    }
    Ok((errors, hints))
}

/// Підказка rustc, яку можна застосувати без роздумів: позначена як безпечна або єдиний можливий `use`.
fn rust_hint(child: &Value) -> Option<Hint> {
    let spans = child["spans"].as_array()?;
    let parts: Vec<_> = spans.iter().map(|s| {
        let text = s["suggested_replacement"].as_str()?;
        let import = spans.len() == 1 && text.trim_start().starts_with("use ");
        let place = |key: &str| s[key].as_u64().map(|n| n as usize);
        (import || s["suggestion_applicability"] == "MachineApplicable")
            .then_some((place("byte_start")?, place("byte_end")?, text.to_owned()))
    }).collect::<Option<_>>()?;
    (!spans.is_empty()).then_some(Hint::Edit(parts))
}

/// Застосовує підказки. Повертає новий код і назви доданих заголовків чи `use`.
fn apply(code: &str, hints: &[Hint]) -> (String, Vec<String>) {
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut headers: Vec<&str> = Vec::new();
    for hint in hints {
        match hint {
            Hint::Include(header) => {
                if !headers.contains(&header.as_str()) && !code.contains(&format!("#include {header}")) {
                    headers.push(header);
                }
            }
            Hint::Edit(parts) => {
                let fits = parts.iter().all(|(a, b, _)| a <= b && code.is_char_boundary(*a) && code.is_char_boundary(*b)
                    && edits.iter().all(|(x, y, _)| b < x || a > y));
                if fits {
                    edits.extend(parts.iter().cloned());
                }
            }
        }
    }
    let mut added: Vec<String> = headers.iter().map(|h| format!("#include {h}")).collect();
    if !headers.is_empty() {
        let mut at = 0;
        let mut place = 0;
        for line in code.split_inclusive('\n') {
            at += line.len();
            if line.trim_start().starts_with("#include") {
                place = at;
            }
        }
        edits.push((place, place, added.iter().map(|line| format!("{line}\n")).collect()));
    }
    added.extend(edits.iter().map(|(_, _, text)| text.trim().trim_end_matches(';')).filter(|text| text.starts_with("use ")).map(str::to_owned));
    edits.sort_by_key(|edit| std::cmp::Reverse(edit.0));
    let mut fixed = code.to_owned();
    for (start, end, text) in edits {
        fixed.replace_range(start..end, &text);
    }
    (fixed, added)
}

/// Виправляє те, що компілятор назвав сам, доки помилок меншає.
fn apply_hints(language: Language, code: &mut String, report: &mut Report, only: bool) -> Vec<String> {
    let mut all = Vec::new();
    for _ in 0..MAX_HINT_ROUNDS {
        if report.ok() || report.hints.is_empty() {
            break;
        }
        let (fixed, added) = apply(code, &report.hints);
        let next = check(language, &fixed, None, only);
        // Синтаксична перевірка замість компілятора нічого не доводить.
        if next.tool != report.tool || next.total >= report.total {
            break;
        }
        all.extend(added);
        *code = fixed;
        *report = next;
    }
    all
}

/// Що показати під відповіддю.
#[derive(Debug, Default)]
pub(crate) struct Review {
    pub notes: Vec<String>,
    pub warnings: Vec<String>,
}

/// Перевіряє блоки коду у відповіді моделі й виправляє їх на місці. `ask` передає моделі прохання
/// виправити код (разом зі словами, які бачить користувач) і повертає її відповідь.
pub(crate) fn review(reply: &mut String, message: &str, mut ask: impl FnMut(&str) -> Option<String>) -> Review {
    let mut review = Review::default();
    let mut rewrites = 0;
    let blocks = code_blocks(reply);
    let languages: Vec<_> = blocks.iter().map(|b| {
        if b.language.is_empty() { Language::guess(&b.code) } else { Language::from_label(&b.language) }
    }).collect();
    let mut changes = Vec::new();
    for (block, language) in blocks.iter().zip(&languages) {
        if crate::progress::check().is_err() {
            break;
        }
        // Код користувача модель лише цитує, а «...» означає пропущене.
        let elided = block.code.lines().any(|line| matches!(line.trim(), "..." | "…"));
        let session = block.code.lines().any(|line| [">>> ", "$ ", "!pip", "%"].iter().any(|p| line.starts_with(p)));
        if message.contains(block.code.trim()) || elided && *language != Some(Python) || session {
            continue;
        }
        let Some(language) = *language else {
            if let Some((_, name)) = UNSUPPORTED.iter().find(|(label, _)| *label == block.language) {
                review.notes.push(format!("{name}: код не перевірено, бо Kerno не має для цього інструмента."));
            }
            continue;
        };
        let name = language.name();
        crate::progress::emit(|| serde_json::json!({"kind":"stage", "text":format!("Перевіряю код · {name}")}));
        let only = languages.iter().filter(|other| **other == Some(language)).count() == 1;
        let mut code = block.code.clone();
        let mut report = check(language, &code, None, only);
        let tool = report.tool;
        let first = report.errors.first().cloned().unwrap_or_default();
        let mut added = apply_hints(language, &mut code, &mut report, only);
        let by_hints = report.ok();
        // Що залишиться у відповіді, якщо модель не впорається.
        let (best, best_errors, failed) = (code.clone(), report.errors.clone(), report.failed());
        let mut written = block.code.clone();
        while !report.ok() && rewrites < MAX_REWRITES && crate::progress::check().is_ok() {
            rewrites += 1;
            let Some(text) = ask(&request(language, &report, &code, code != written)) else { break };
            tracing::debug!("виправлення коду {rewrites}: {:?}\n{text}", report.errors);
            let answer = code_blocks(&text).into_iter().map(|b| b.code).max_by_key(String::len);
            let Some(answer) = answer.filter(|answer| *answer != written) else { break };
            written.clone_from(&answer);
            code = answer;
            report = check(language, &code, None, only);
            added = apply_hints(language, &mut code, &mut report, only);
        }
        // Уривок замість програми проходить лише м'якшу перевірку, тож виправленням не вважається.
        let whole = report.tool == tool && code.len() * 2 >= block.code.len();
        if report.ok() && (by_hints || whole) {
            let fixed = if code == block.code {
                String::new()
            } else if !by_hints {
                format!(" Модель виправила код після помилки: {first}.")
            } else if added.is_empty() {
                format!(" Kerno виправив помилку: {first}.")
            } else {
                format!(" Kerno додав {}, бо без цього код не збирався.", added.join(", "))
            };
            review.notes.push(format!("{name}: {}.{fixed}", report.passed()));
        } else {
            code = best;
            review.warnings.push(format!("{name}: {failed}.\n{}", best_errors.join("\n")));
        }
        if code != block.code {
            let pad = " ".repeat(block.indent);
            let text = code.split_inclusive('\n').map(|line| if line.trim().is_empty() { line.to_owned() } else { format!("{pad}{line}") }).collect::<String>();
            let text = if text.ends_with('\n') { text } else { text + "\n" };
            changes.push((block.range.clone(), text));
        }
    }
    for (range, text) in changes.into_iter().rev() {
        reply.replace_range(range, &text);
    }
    review.notes.dedup();
    review
}

/// Прохання до моделі. Англійською, як і промпт агента: малі моделі так точніше тримають формат.
fn request(language: Language, report: &Report, code: &str, show: bool) -> String {
    let name = language.name();
    // Номери рядків малим моделям мало що кажуть, тож поруч стоїть сам рядок.
    let errors: Vec<_> = report.errors.iter().map(|error| {
        let line = error.split(|c: char| !c.is_ascii_digit()).find(|n| !n.is_empty()).and_then(|n| n.parse::<usize>().ok());
        match line.and_then(|n| code.lines().nth(n.checked_sub(1)?)) {
            Some(line) => format!("{error}\n    {}", line.trim()),
            None => error.clone(),
        }
    }).collect();
    let subject = match show {
        true => format!("Current {name} code:\n```\n{code}```\nIt"),
        false => format!("Your {name} code"),
    };
    format!(
        "{subject} was checked with {} and has errors:\n{}\n\n\
        Fix only these errors. Keep everything else, including comments, unchanged. \
        Reply with the complete corrected code in one code block and nothing else.",
        report.tool.unwrap_or("a syntax parser"), errors.join("\n")
    )
}

/// Перевірка файлів, які записав агент і для яких у проєкті немає тестів.
/// None — перевіряти нічого або проєкт збирається своїм способом, якого ми не знаємо.
pub(crate) fn files(code: &CodeConfig, paths: &[String]) -> Option<(bool, String)> {
    const BUILD: &[&str] = &["CMakeLists.txt", "Makefile", "meson.build", "compile_commands.json", "BUILD", "configure"];
    let mut passed = Vec::new();
    for rel in paths {
        let Some(language) = Language::from_path(rel) else { continue };
        let Some(path) = code.path(rel, true).ok().filter(|p| p.is_file()) else { continue };
        let own_build = path.ancestors().skip(1).take_while(|d| d.starts_with(&code.root)).any(|d| BUILD.iter().any(|f| d.join(f).is_file()));
        if own_build && matches!(language, C | Cpp) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        crate::progress::emit(|| serde_json::json!({"kind":"stage", "text":format!("Перевіряю код · {rel}")}));
        let report = check(language, &text, path.parent(), true);
        if !report.ok() {
            return Some((false, format!("{rel}: {}.\n{}", report.failed(), report.errors.join("\n"))));
        }
        passed.push(format!("{rel}: {}", report.passed()));
    }
    (!passed.is_empty()).then(|| (true, passed.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DUPLICATES: &str = r#"#include <iostream>
#include <vector>
#include <unordered_set>

std::vector<int> findDuplicates(std::vector<int> v) {
    std::unordered_set<int> seen;
    std::vector<int> result;
    for (int num : v) {
        if (seen.find(num) != seen.end()) {
            // Додаємо лише один раз
            if (std::find(result.begin(), result.end(), num) == result.end()) {
                result.push_back(num);
            }
        } else {
            seen.insert(num);
        }
    }
    return result;
}

int main() {
    for (int x : findDuplicates({4, 2, 4, 7, 2, 9})) std::cout << x << " ";
}
"#;

    fn has(tool: &str) -> bool {
        std::process::Command::new(tool).arg("--version").output().is_ok_and(|out| out.status.success())
    }

    fn never(_: &str) -> Option<String> {
        panic!("модель тут не потрібна")
    }

    #[test]
    fn missing_header_is_added_without_the_model() {
        if !has("g++") {
            return;
        }
        let mut reply = format!("Ось код:\n\n1. Файл:\n   ```cpp\n{}   ```\nГотово.", DUPLICATES.lines().map(|l| format!("   {l}\n")).collect::<String>());
        let seen = review(&mut reply, "оптимізуй", never);
        let fixed = DUPLICATES.replace("#include <unordered_set>\n", "#include <unordered_set>\n#include <algorithm>\n");
        assert_eq!(code_blocks(&reply)[0].code.replace(" \n", "\n"), fixed);
        assert!(reply.starts_with("Ось код:") && reply.ends_with("   ```\nГотово."), "{reply}");
        assert!(seen.warnings.is_empty() && seen.notes[0].contains("#include <algorithm>"), "{seen:?}");
    }

    #[test]
    fn compiler_hints_fix_c_cpp_and_rust() {
        let fixed = |language, code: &str| {
            let mut code = code.to_owned();
            let mut report = check(language, &code, None, true);
            assert!(!report.ok());
            apply_hints(language, &mut code, &mut report, true);
            assert!(report.ok(), "{code}\n{report:?}");
            code
        };
        if has("g++") {
            let code = fixed(Cpp, "#include <iostream>\nint main() {\n    std::vector<int> v{3, 1};\n    std::sort(v.begin(), v.end());\n    std::map<int, int> m;\n    return std::accumulate(v.begin(), v.end(), 0);\n}\n");
            assert!(["<vector>", "<algorithm>", "<map>", "<numeric>"].iter().all(|h| code.contains(h)), "{code}");
        }
        if has("gcc") {
            let code = fixed(C, "#include <stdio.h>\nint main(void) {\n    int *p = malloc(4);\n    printf(\"ї %p\", p)\n    return 0;\n}\n");
            assert!(code.contains("#include <stdlib.h>\n") && code.contains("p);\n"), "{code}");
        }
        if has("rustc") {
            let code = fixed(Rust, "fn main() {\n    let mut m = HashMap::new();\n    m.insert(\"ї\", 1);\n    println!(\"{}\", m.len())\n}\n");
            assert!(code.contains("use std::collections::HashMap;"), "{code}");
        }
    }

    #[test]
    fn model_gets_the_errors_and_a_bad_fix_changes_nothing() {
        if !has("g++") {
            return;
        }
        let good = "#include <string>\nint main() {\n    int n = 5;\n    return n;\n}\n";
        let bad = good.replace("= 5", "= std::string(\"5\")");
        let original = format!("Код:\n```cpp\n{bad}```\n");
        let mut reply = original.clone();
        let mut asked = Vec::new();
        let seen = review(&mut reply, "", |request| {
            asked.push(request.to_owned());
            // Перша спроба лишає іншу помилку.
            Some(if asked.len() == 1 { format!("```cpp\n{}```", bad.replace("int n", "int m")) } else { format!("```cpp\n{good}```") })
        });
        assert_eq!(reply, format!("Код:\n```cpp\n{good}```\n"));
        assert!(asked[0].contains("рядок 3: ") && asked[0].contains("\n    int n = std::string") && asked.len() == 2, "{asked:?}");
        assert!(seen.warnings.is_empty() && seen.notes[0].contains("Модель виправила"), "{seen:?}");

        // Уривок без помилок — не виправлена програма; та сама відповідь — привід зупинитися.
        for answer in ["```cpp\nint n = 5;\n```".to_owned(), format!("```cpp\n{bad}```"), "Не знаю".to_owned()] {
            let mut reply = original.clone();
            let seen = review(&mut reply, "", |_| Some(answer.clone()));
            assert_eq!(reply, original);
            assert!(seen.notes.is_empty() && seen.warnings[0].contains("рядок 3: "), "{seen:?}");
        }
    }

    #[test]
    fn python_is_parsed_but_never_run() {
        if !has("python3") {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mark = dir.path().join("mark");
        assert!(check(Python, &format!("open({:?}, 'w').write('x')\n", mark.display().to_string()), None, true).ok());
        assert!(!mark.exists());
        let report = check(Python, "def f(x)\n    return x\n", None, true);
        assert_eq!((report.tool, report.errors), (Some("python3"), vec!["рядок 1: expected ':'".to_owned()]));
        assert!(check(Python, "    return x\n", None, true).ok(), "уривок із відступом");
    }

    #[test]
    fn other_languages_get_a_syntax_check() {
        for (language, good, bad) in [
            (JavaScript, "const f = async (x) => (await x)?.y ?? 3;", "function f( { return 1; }"),
            (TypeScript, "const f = <T,>(x: T): x is T => true;", "interface A { x: }"),
            (Tsx, "const f = () => <div a={1}>x</div>;", "const f = () => <div>;"),
            (Java, "int f(int a) { return a; }", "class A { void f() { int x = 5 } }"),
            (Go, "x := 5\nfmt.Println(x)", "package main\nfunc main() { x := }"),
            (Bash, "for i in 1 2; do echo $i; done", "if [ -f a ]; then echo b"),
            (CSharp, "Console.WriteLine($\"{x}\");", "class A { void F() { int x = 5 } }"),
        ] {
            assert!(check(language, good, None, true).ok(), "{good}");
            let report = check(language, bad, None, true);
            assert!(!report.ok() && report.tool.is_none() && report.errors[0].contains("ряд"), "{bad} {report:?}");
        }
    }

    #[test]
    fn fragments_and_dependencies_raise_no_false_alarm() {
        for (language, code) in [
            (Cpp, "std::sort(v.begin(), v.end());\n"),
            (Cpp, "#include <boost/no_such.hpp>\nint main() { return boost::f(); }\n"),
            (Cpp, "#include \"/etc/hostname\"\nint main() {}\n"),
            (Cpp, "#include <../../etc/hostname>\nint main() {}\n"),
            (Rust, "let x = compute(5);\n"),
            (Rust, "use rand::Rng;\nfn main() { let n: u8 = rand::rng().random(); println!(\"{n}\"); }\n"),
            (Rust, "fn main() { print!(\"{}\", include_str!(\"/etc/hostname\")); }\n"),
        ] {
            let report = check(language, code, None, true);
            assert!(report.ok() && report.tool.is_none() && !report.note.is_empty(), "{code} {report:?}");
        }
        let quoted = "Ваш код:\n```cpp\nint main() { return x }\n```\nПропущено:\n```cpp\nint f() {\n...\n}}\n```\n```bash\n$ make\n```\n```json\n{\n```\n";
        let mut reply = quoted.to_owned();
        let seen = review(&mut reply, "Де помилка?\nint main() { return x }", never);
        assert!(reply == quoted && seen.notes.is_empty() && seen.warnings.is_empty(), "{seen:?}");
        let seen = review(&mut "```kotlin\nfun main() {}\n```".to_owned(), "", never);
        assert!(seen.notes[0].starts_with("Kotlin: код не перевірено"), "{seen:?}");
    }

    #[test]
    fn newer_standard_is_named() {
        if !has("g++") {
            return;
        }
        let report = check(Cpp, "#include <vector>\n#include <ranges>\nint main() { std::vector<int> v; for (int x : v | std::views::reverse) return x; }\n", None, true);
        assert!(report.ok() && report.passed().contains("-std=c++20"), "{report:?}");
    }

    #[test]
    fn files_of_the_agent_are_checked_beside_their_headers() {
        if !has("g++") {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/a.h"), "int f();\n").unwrap();
        std::fs::write(dir.path().join("src/a.cpp"), "#include \"a.h\"\nint main() { return f(); }\n").unwrap();
        std::fs::write(dir.path().join("src/b.cpp"), "#include \"a.h\"\nint main() { return g(); }\n").unwrap();
        let code = CodeConfig::new(dir.path(), &[], TIMEOUT).unwrap();
        assert!(files(&code, &["src/a.cpp".into(), "notes.md".into()]).unwrap().0);
        let (ok, text) = files(&code, &["src/b.cpp".into()]).unwrap();
        assert!(!ok && text.starts_with("src/b.cpp: код не збирається.\nрядок 2: "), "{text}");
        std::fs::write(dir.path().join("Makefile"), "all:\n").unwrap();
        assert!(files(&code, &["src/b.cpp".into()]).is_none(), "проєкт збирається своїм способом");
    }
}
