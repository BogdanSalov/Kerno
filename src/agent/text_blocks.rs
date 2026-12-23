//! File contents in model output are UTF-8 blocks following the JSON tool header.
use anyhow::{ensure, Context, Result};
use serde_json::Value;

pub(super) const END: &str = "\n<<<KERNO_END>>>\n";
pub(super) const INSTRUCTIONS: &str = concat!(
    "\nFile text never goes inside the JSON. In old, new or content put {\"text\":true}, close the JSON on the same line, start a new line and write the text itself: ",
    "literally, without Markdown fences, file names or extra indentation. End each block with a line containing only <<<KERNO_END>>>. ",
    "Leave an empty line before it if the file should end with a newline. ",
    "Blocks go in the order of the fields: first old, the text exactly as it is in the file now, then new, the changed text; edit after edit. Use old=\"\" (no block) to create a file.\n",
);

pub(super) const EXAMPLE: &str = concat!(
    "Example:\n",
    r#"{"thought":"create","tool":"code_edit","args":{"path":"hello.txt","old":"","new":{"text":true}}}"#,
    "\nHello!\n\n<<<KERNO_END>>>\n",
);

pub(super) const BATCH_EXAMPLE: &str = concat!(
    "Example:\n",
    r#"{"thought":"create both","tool":"code_edit_batch","args":{"edits":[{"path":"hi.py","old":"","new":{"text":true}},{"path":"README.md","old":"","new":{"text":true}}]}}"#,
    "\nprint(\"Hi\")\n\n<<<KERNO_END>>>\n# Demo\n\n<<<KERNO_END>>>\n",
);

/// Без проєкту коду файли пише write_file: приклад із code_edit кликав би інструмент, якого немає.
pub(super) const WRITE_EXAMPLE: &str = concat!(
    "Example:\n",
    r#"{"thought":"create","tool":"write_file","args":{"path":"hello.txt","content":{"text":true}}}"#,
    "\nHello!\n\n<<<KERNO_END>>>\n",
);

fn fields(header: &Value) -> Vec<String> {
    let tool = header["tool"].as_str();
    let mut fields = Vec::new();
    match tool {
        Some("write_file") => fields.push("/args/content".into()),
        Some("code_edit") => fields.extend(["/args/old".into(), "/args/new".into()]),
        Some("code_edit_batch") => {
            // Моделі інколи дають список правок одразу в args, без поля edits.
            let (at, edits) = match &header["args"] {
                Value::Array(edits) => ("/args", Some(edits)),
                args => ("/args/edits", args["edits"].as_array()),
            };
            for i in 0..edits.map_or(0, Vec::len) {
                fields.push(format!("{at}/{i}/old"));
                fields.push(format!("{at}/{i}/new"));
            }
        }
        _ => {}
    }
    fields
}

fn slots(header: &Value) -> Vec<String> {
    fields(header).into_iter().filter(|path| {
        header.pointer(path).and_then(Value::as_object)
            .is_some_and(|v| v.len() == 1 && v.get("text") == Some(&Value::Bool(true)))
    }).collect()
}

/// Legacy in-process tool calls can still carry strings. The public step header never does.
pub(super) fn redact(header: &mut Value) -> bool {
    let mut changed = false;
    for path in fields(header) {
        if let Some(value) = header.pointer_mut(&path) {
            if value.is_string() && !(path.ends_with("/old") && value.as_str() == Some("")) {
                *value = serde_json::json!({"text": true});
                changed = true;
            }
        }
    }
    changed
}

pub(super) fn count(header: &[u8]) -> usize {
    serde_json::from_slice::<Value>(header).map_or(0, |v| slots(&v).len())
}

/// Текст після JSON-заголовка; порожній, якщо заголовок ще не закрито.
fn body(out: &[u8]) -> &[u8] {
    let mut stream = serde_json::Deserializer::from_slice(out).into_iter::<serde::de::IgnoredAny>();
    match stream.next() {
        Some(Ok(_)) => &out[stream.byte_offset()..],
        _ => &[],
    }
}

/// Після заголовка вже є новий рядок, з якого починається текст файлу.
pub(super) fn opened(out: &[u8]) -> bool {
    body(out).contains(&b'\n')
}

/// Зараз пишеться текст нового файлу, а не фрагмент наявного. `remaining` — скільки блоків ще не закрито.
pub(super) fn creating(out: &[u8], remaining: usize) -> bool {
    let mut stream = serde_json::Deserializer::from_slice(out).into_iter::<Value>();
    let Some(Ok(header)) = stream.next() else { return false };
    let slots = slots(&header);
    let Some(field) = slots.len().checked_sub(remaining).and_then(|i| slots.get(i)) else { return false };
    match field.rsplit_once('/') {
        Some((_, "content")) => true,
        Some((edit, "new")) => header.pointer(edit).is_some_and(|e| e["old"].as_str().unwrap_or("").is_empty() && !e["old"].is_object()),
        _ => false,
    }
}

/// У блоці, який зараз пишеться, є щось, крім пробілів.
pub(super) fn has_text(out: &[u8]) -> bool {
    let body = body(out);
    let end = END.as_bytes();
    let start = body.windows(end.len()).rposition(|w| w == end).map_or(0, |at| at + end.len());
    !body[start..].trim_ascii().is_empty()
}

pub(super) fn parse(raw: &str) -> (&str, Result<(Value, Option<Value>)>) {
    match parse_header(raw) {
        Ok((head, rest, header)) => (head, decode(rest, header)),
        Err(error) => (raw, Err(error)),
    }
}

fn parse_header(raw: &str) -> Result<(&str, &str, Value)> {
    let mut stream = serde_json::Deserializer::from_str(raw).into_iter::<Value>();
    let header = stream.next().context("missing tool header")??;
    let (head, rest) = raw.split_at(stream.byte_offset());
    Ok((head, rest, header))
}

/// Код без рамки ```, у яку моделі беруть увесь файл попри інструкцію. У Markdown рамка може бути змістом.
fn unfence<'a>(path: &str, text: &'a str) -> Option<&'a str> {
    let extension = path.rsplit('.').next().unwrap_or_default().to_lowercase();
    if matches!(extension.as_str(), "md" | "mdx" | "markdown" | "txt" | "rst") {
        return None;
    }
    let (first, rest) = text.trim().split_once('\n')?;
    let language = first.trim_end().strip_prefix("```")?;
    let code = rest.strip_suffix("```")?;
    let whole = !language.contains(['`', ' ']) && (code.is_empty() || code.ends_with('\n'))
        && !code.lines().any(|line| line.trim_start().starts_with("```"));
    whole.then_some(code)
}

/// Новий файл без порожніх рядків і підпису «cli.py:» на початку. Якщо далі йде рамка ```, а після неї
/// починається наступна або новий виклик, модель зліпила в один блок кілька файлів: лишається перший.
fn unwrap_file<'a>(path: &str, text: &'a str) -> &'a str {
    let text = text.trim_start_matches('\n');
    let name = path.rsplit('/').next().unwrap_or(path);
    let (first, rest) = text.split_once('\n').unwrap_or((text, ""));
    let label = first.trim().strip_suffix(':').is_some_and(|l| !l.is_empty() && (l == path || l == name));
    let text = if label { rest.trim_start_matches('\n') } else { text };
    if let Some(code) = unfence(path, text) {
        return code;
    }
    let markdown = matches!(name.rsplit('.').next(), Some("md" | "mdx" | "markdown" | "txt" | "rst"));
    let start = text.find('\n').filter(|_| !markdown && text.starts_with("```")).map(|i| i + 1);
    let Some((start, length)) = start.and_then(|start| Some((start, text[start..].find("\n```\n")? + 1))) else { return text };
    let after = text[start + length..].trim_start_matches("```").trim_start();
    if after.starts_with("```") || after.starts_with("{\"") { &text[start..start + length] } else { text }
}

fn decode(rest: &str, header: Value) -> Result<(Value, Option<Value>)> {
    let fields = slots(&header);
    if fields.is_empty() {
        ensure!(rest.trim().is_empty(), "unexpected text after JSON");
        return Ok((header, None));
    }
    let mut body = rest.trim_start_matches([' ', '\t', '\r']).strip_prefix('\n')
        .context("expected a newline before file text")?;
    let mut args = header.clone();
    for field in fields {
        let (text, next) = body.split_once(END).context("missing <<<KERNO_END>>> after file text; write the text once, without repeating lines, and close it")?;
        let (parent, name) = field.rsplit_once('/').expect("поле має шлях");
        let edit = args.pointer(parent).unwrap_or(&Value::Null);
        // Фрагмент наявного рядка не закінчується переносом, а цілий файл закінчується.
        let fragment = name == "old" || edit["old"].as_str().is_some_and(|old| !old.is_empty());
        let text = match edit["path"].as_str().and_then(|path| unfence(path, text)) {
            Some(code) if fragment => code.strip_suffix('\n').unwrap_or(code),
            Some(code) => code,
            None => text,
        };
        let created = name == "new" && !fragment;
        let text = if created { unwrap_file(edit["path"].as_str().unwrap_or_default(), text) } else { text };
        *args.pointer_mut(&field).unwrap() = Value::String(text.to_owned());
        body = next;
    }
    ensure!(body.trim().is_empty(), "unexpected text after file blocks");
    Ok((header, Some(args)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn markdown_fence_around_code_is_not_part_of_the_file() {
        let file = |path: &str, text: &str| {
            let raw = format!("{}\n{text}{END}", serde_json::json!({"tool":"code_edit","args":{"path":path,"old":"","new":{"text":true}}}));
            parse(&raw).1.unwrap().1.unwrap()["args"]["new"].as_str().unwrap().to_owned()
        };
        assert_eq!(file("a.cpp", "```cpp\nint a;\n```"), "int a;\n");
        assert_eq!(file("a.cpp", "```\nint a;\n```\n"), "int a;\n");
        assert_eq!(file("a.cpp", "\n\nint a;\n"), "int a;\n");
        assert_eq!(file("src/cli.py", "cli.py:\n\n```python\nimport sys\n```\n"), "import sys\n");
        assert_eq!(file("cli.py", "```python\nimport sys\n```\n\n```markdown\n# Demo\n```\n"), "import sys\n");
        assert_eq!(file("README.md", "README.md:\n# Demo\n"), "# Demo\n");
        for (path, text) in [("a.md", "```cpp\nint a;\n```"), ("a.py", "```py\na\n```\nтекст\n```\nb\n```"), ("a.cpp", "int a;\n")] {
            assert_eq!(file(path, text), text);
        }
        let raw = format!(
            "{}\n```py\n    a\n```{END}```py\n    b\n```{END}",
            serde_json::json!({"tool":"code_edit","args":{"path":"a.py","old":{"text":true},"new":{"text":true}}})
        );
        let args = parse(&raw).1.unwrap().1.unwrap()["args"].clone();
        assert_eq!((&args["old"], &args["new"]), (&"    a".into(), &"    b".into()));
    }

    #[test]
    fn batch_and_sandbox_blocks_preserve_order_and_whitespace() {
        let raw = concat!(
            r#"{"tool":"code_edit_batch","args":{"edits":[{"path":"a","new":{"text":true}},{"path":"b","old":{"text":true},"new":{"text":true}}]}}"#,
            "\n α\n\n<<<KERNO_END>>>\nold\n<<<KERNO_END>>>\n\n<<<KERNO_END>>>\n"
        );
        let (_, call) = parse(raw).1.unwrap();
        let args = call.unwrap();
        assert_eq!(args["args"]["edits"][0]["new"], " α\n");
        assert_eq!(args["args"]["edits"][1]["old"], "old");
        assert_eq!(args["args"]["edits"][1]["new"], "");
        let raw = concat!(
            r#"{"tool":"write_file","args":{"path":"draft","content":{"text":true}}}"#,
            "\nline one\nline two\n<<<KERNO_END>>>\n"
        );
        assert_eq!(parse(raw).1.unwrap().1.unwrap()["args"]["content"], "line one\nline two");
    }
}
