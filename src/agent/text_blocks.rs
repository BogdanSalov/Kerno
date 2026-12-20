//! File contents in model output are UTF-8 blocks following the JSON tool header.
use anyhow::{ensure, Context, Result};
use serde_json::Value;

pub(super) const END: &str = "\n<<<KERNO_END>>>\n";
pub(super) const INSTRUCTIONS: &str = concat!(
    "\nFor every nonempty file fragment and every new or content field, put {\"text\":true} in old, new or content in the JSON header. ",
    "After JSON, start on a new line and write literal text without Markdown or escaping. ",
    "End each block with \n<<<KERNO_END>>>\n. The separator's first newline is framing, ",
    "so add a second newline if the file should end in one. Emit blocks in edits array order, ",
    "old then new, skipping fields without a marker. Use old=\"\" to create a file.\n",
);

pub(super) const EXAMPLE: &str = concat!(
    "Example:\n",
    r#"{"thought":"create","tool":"code_edit","args":{"path":"hello.txt","old":"","new":{"text":true}}}"#,
    "\nHello!\n\n<<<KERNO_END>>>\n",
);

fn fields(header: &Value) -> Vec<String> {
    let tool = header["tool"].as_str();
    let mut fields = Vec::new();
    match tool {
        Some("write_file") => fields.push("/args/content".into()),
        Some("code_edit") => fields.extend(["/args/old".into(), "/args/new".into()]),
        Some("code_edit_batch") => {
            if let Some(edits) = header["args"]["edits"].as_array() {
                for i in 0..edits.len() {
                    fields.push(format!("/args/edits/{i}/old"));
                    fields.push(format!("/args/edits/{i}/new"));
                }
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
        let (text, next) = body.split_once(END).context("missing <<<KERNO_END>>> for file text")?;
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
