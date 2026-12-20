//! File contents in model output are UTF-8 blocks following the JSON tool header.
use anyhow::{ensure, Context, Result};
use serde_json::Value;

pub(super) const END: &str = "\n<<<KERNO_END>>>\n";
pub(super) const INSTRUCTIONS: &str = concat!(
    "\nFor file text put {\"text\":true} in old, new or content in the JSON header. ",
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

fn slots(header: &Value) -> Vec<String> {
    let mut fields = Vec::new();
    let mut check = |path: String| {
        if header.pointer(&path).and_then(Value::as_object)
            .is_some_and(|v| v.len() == 1 && v.get("text") == Some(&Value::Bool(true)))
        {
            fields.push(path);
        }
    };
    match header["tool"].as_str() {
        Some("write_file") => check("/args/content".into()),
        Some("code_edit") => {
            check("/args/old".into());
            check("/args/new".into());
        }
        Some("code_edit_batch") => {
            if let Some(edits) = header["args"]["edits"].as_array() {
                for i in 0..edits.len() {
                    check(format!("/args/edits/{i}/old"));
                    check(format!("/args/edits/{i}/new"));
                }
            }
        }
        _ => {}
    }
    fields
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
