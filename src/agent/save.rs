//! «Збережи цей код у файл sort.cpp»: код уже є в чаті, тож сервер бере його з попередньої
//! відповіді дослівно. Модель переписувала б його заново: повільно й не завжди так само.
//! Правила навмисно вузькі, як у [`super::quick`]: усе незрозуміле йде до моделі.

use std::ops::Range;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::json;

use super::text_blocks;

static SAVE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?ix)^(?:будь\s+ласка,?\s+)?(?:збережи|зберегти|запиши|save|write)\s+
        (?P<what>(?:[\p{L}\p{N}+\#'’ʼ-]+\s+){0,6}?)
        (?:у|в|до|як|to|as|into|in)\s+(?:(?:новий\s+)?файл[іу]?\s+|(?:the\s+|a\s+)?file\s+)?
        [`«\x22']?(?P<path>[\p{L}\p{N}_-][\p{L}\p{N}_./-]*\.[a-z0-9]{1,8})[`»\x22']?
        (?:,?\s+будь\s+ласка)?[.!]?$",
    )
    .expect("вираз перевірено тестами")
});

/// Слова, які лише називають код із чату. Будь-яке інше слово («тести», «без коментарів»)
/// може міняти завдання.
const NAMES: &[&str] = &[
    "це", "цей", "цю", "його", "її", "мені", "весь", "увесь", "останній", "попередній", "код", "текст", "програму", "реалізацію", "функцію",
    "клас", "скрипт", "приклад", "відповідь", "сортування", "на", "мовою", "з", "чату", "this", "that", "it", "the", "code", "program",
    "function", "script", "class", "example",
];

/// Мови блоків ``` для розширення файлу; перша назва — основна.
const LANGUAGES: &[(&[&str], &[&str])] = &[
    (&["cpp", "cc", "cxx", "hpp", "hh", "h"], &["cpp", "c++", "cc", "cxx", "hpp", "с++"]),
    (&["c", "h"], &["c"]),
    (&["cs"], &["csharp", "cs", "c#", "с#"]),
    (&["py"], &["python", "py", "python3"]),
    (&["rs"], &["rust", "rs"]),
    (&["js", "mjs", "cjs"], &["javascript", "js"]),
    (&["ts"], &["typescript", "ts"]),
    (&["jsx"], &["jsx"]),
    (&["tsx"], &["tsx"]),
    (&["java"], &["java"]),
    (&["kt", "kts"], &["kotlin", "kt"]),
    (&["go"], &["go", "golang"]),
    (&["swift"], &["swift"]),
    (&["php"], &["php"]),
    (&["rb"], &["ruby", "rb"]),
    (&["sh"], &["bash", "sh", "shell"]),
    (&["sql"], &["sql"]),
    (&["html", "htm"], &["html"]),
    (&["css"], &["css"]),
    (&["json"], &["json"]),
    (&["yaml", "yml"], &["yaml", "yml"]),
    (&["toml"], &["toml"]),
];

fn languages(path: &str) -> impl Iterator<Item = &'static str> {
    let extension = path.rsplit('.').next().unwrap_or_default().to_lowercase();
    LANGUAGES.iter().filter(move |(ext, _)| ext.contains(&extension.as_str())).flat_map(|(_, names)| names.iter().copied())
}

/// Файл, у який просять зберегти код із чату; None — прохання складніше або не про це.
pub(crate) fn target(task: &str) -> Option<String> {
    let task = task.trim();
    if task.contains('\n') || task.chars().count() > 200 {
        return None;
    }
    let found = SAVE.captures(task)?;
    let path = found["path"].trim_start_matches("./");
    let known: Vec<_> = languages(path).collect();
    let plain = found["what"].split_whitespace().all(|word| {
        let word = word.to_lowercase();
        NAMES.contains(&word.as_str()) || known.contains(&word.as_str())
    });
    (plain && !known.is_empty() && !path.split('/').any(|part| part == "..")).then(|| path.to_owned())
}

/// Закритий блок ``` з відповіді.
pub(crate) struct CodeBlock {
    /// Мова з першого рядка блоку, малими літерами; порожня, якщо її не вказано.
    pub language: String,
    pub code: String,
    /// Де в тексті відповіді стоять рядки коду (без ```) і який відступ вони мають у списку.
    pub range: Range<usize>,
    pub indent: usize,
}

pub(crate) fn code_blocks(text: &str) -> Vec<CodeBlock> {
    let mut blocks = Vec::new();
    let mut open: Option<(usize, CodeBlock)> = None;
    let mut next = 0;
    for full in text.split_inclusive('\n') {
        let start = next;
        next += full.len();
        let line = full.trim_end_matches(['\n', '\r']);
        let trimmed = line.trim_start();
        let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
        match &mut open {
            Some((fence, _)) if ticks >= *fence && trimmed[ticks..].trim().is_empty() => {
                let (_, mut block) = open.take().expect("блок відкрито");
                block.range.end = start;
                blocks.push(block);
            }
            Some((_, block)) => {
                // Блок у пункті списку має відступ, який не належить коду.
                let extra = line.len() - trimmed.len();
                block.code.push_str(&line[extra.min(block.indent)..]);
                block.code.push('\n');
            }
            None if ticks >= 3 => {
                let language = trimmed[ticks..].split_whitespace().next().unwrap_or_default().to_lowercase();
                open = Some((ticks, CodeBlock { language, code: String::new(), range: next..next, indent: line.len() - trimmed.len() }));
            }
            None => {}
        }
    }
    blocks.retain(|block| !block.code.trim().is_empty());
    blocks
}

/// Код для файлу з найновішої відповіді, де він є. None — коду немає або незрозуміло, який саме.
pub(crate) fn code(history: &[(String, String)], path: &str) -> Option<String> {
    let known: Vec<_> = languages(path).collect();
    for (_, text) in history.iter().rev().filter(|(role, _)| role == "assistant") {
        let blocks = code_blocks(text);
        let labelled = blocks.iter().any(|block| known.contains(&block.language.as_str()));
        let mut fitting = blocks.into_iter().filter(|block| {
            if labelled { known.contains(&block.language.as_str()) } else { block.language.is_empty() }
        });
        if let Some(block) = fitting.next() {
            return fitting.next().is_none().then_some(block.code);
        }
    }
    None
}

/// Код останньої відповіді для контексту моделі, якщо він там поміщається.
pub(crate) fn recent_code(history: &[(String, String)], max_chars: usize) -> Option<String> {
    let (_, text) = history.iter().rev().find(|(role, _)| role == "assistant")?;
    let code: String = code_blocks(text).into_iter().map(|b| format!("```{}\n{}```\n", b.language, b.code)).collect();
    (!code.is_empty() && code.chars().count() <= max_chars).then_some(code)
}

/// Готовий крок агента, який записує код. `existing` — теперішній вміст файлу у workspace.
pub(crate) fn step(path: &str, code: &str, existing: Option<&str>, workspace: bool) -> Option<String> {
    // Роздільник у тексті зламав би розбір кроку.
    let marker = text_blocks::END.trim();
    if code.contains(marker) || existing.is_some_and(|text| text.contains(marker)) {
        return None;
    }
    let text = json!({"text": true});
    let old = existing.filter(|text| !text.is_empty());
    let header = if workspace {
        let old_field = if old.is_some() { text.clone() } else { json!("") };
        json!({"tool": "code_edit", "args": {"path": path, "old": old_field, "new": text}})
    } else {
        json!({"tool": "write_file", "args": {"path": path, "content": text}})
    };
    let old = old.filter(|_| workspace).map(|text| format!("{text}{}", text_blocks::END)).unwrap_or_default();
    Some(format!("{header}\n{old}{code}{}", text_blocks::END))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(replies: &[&str]) -> Vec<(String, String)> {
        replies.iter().flat_map(|r| [("user".into(), "питання".into()), ("assistant".into(), r.to_string())]).collect()
    }

    #[test]
    fn plain_save_requests_name_the_file() {
        for (task, path) in [
            ("збережи текст на с++ у файл sort.cpp", "sort.cpp"),
            ("Збережи текст на c++ у файл sort.cpp", "sort.cpp"),
            ("Збережи це у файл src/sort.cpp.", "src/sort.cpp"),
            ("запиши код у sort.py", "sort.py"),
            ("Збережи у файл main.rs", "main.rs"),
            ("Будь ласка, збережи цей код як `app.js`", "app.js"),
            ("save this code to file sort.py", "sort.py"),
        ] {
            assert_eq!(target(task).as_deref(), Some(path), "{task}");
        }
        for task in [
            "збережи код без коментарів у файл sort.cpp", "збережи тести у файл sort.cpp", "збережи код на python у файл sort.cpp",
            "збережи код у файл ../sort.cpp", "збережи код у файл /etc/a.py", "збережи код у файл sort.cpp і додай меню",
            "збережи відповідь у файл notes.md", "збережи код", "напиши код у файл sort.cpp", "Не збережи це у файл a.py",
        ] {
            assert_eq!(target(task), None, "{task}");
        }
    }

    #[test]
    fn code_is_taken_verbatim_only_when_the_choice_is_clear() {
        let cpp = "Ось код:\n```cpp\nint main() {\n    return 0;\n}\n```\nЗапуск:\n```bash\ng++ sort.cpp\n```\n";
        assert_eq!(code(&chat(&[cpp]), "sort.cpp").as_deref(), Some("int main() {\n    return 0;\n}\n"));
        assert_eq!(code(&chat(&[cpp, "Будь ласка!"]), "sort.cpp").as_deref(), Some("int main() {\n    return 0;\n}\n"));
        assert_eq!(code(&chat(&[cpp]), "sort.py"), None);
        assert_eq!(code(&chat(&["```\nx = 1\n```"]), "a.py").as_deref(), Some("x = 1\n"));
        assert_eq!(code(&chat(&["1. Код:\n   ```py\n   if x:\n       y()\n   ```"]), "a.py").as_deref(), Some("if x:\n    y()\n"));
        assert_eq!(code(&chat(&["```py\na\n```\n```py\nb\n```"]), "a.py"), None, "два варіанти");
        assert_eq!(code(&chat(&["```py\nобірвано"]), "a.py"), None, "незакритий блок");
        assert_eq!(code(&[("user".into(), "```py\na\n```".into())], "a.py"), None);
    }

    #[test]
    fn prepared_step_keeps_the_text_exactly() {
        let args = |raw: &str| text_blocks::parse(raw).1.unwrap().1.unwrap()["args"].clone();
        let new = args(&step("a.py", "x = \"\\n\"\n", None, true).unwrap());
        assert_eq!((&new["old"], &new["new"]), (&json!(""), &json!("x = \"\\n\"\n")));
        let replaced = args(&step("a.py", "b\n", Some("a\n"), true).unwrap());
        assert_eq!((&replaced["old"], &replaced["new"]), (&json!("a\n"), &json!("b\n")));
        assert_eq!(args(&step("a.py", "b\n", None, false).unwrap())["content"], "b\n");
        assert!(step("a.py", "<<<KERNO_END>>>\n", None, true).is_none());
    }
}
