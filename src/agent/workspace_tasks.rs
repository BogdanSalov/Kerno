//! Read-only workspace operations that do not require model inference.

use std::collections::HashSet;

use anyhow::{ensure, Result};
use serde_json::{json, Value};

use super::{code::CodeConfig, tools::clip};

pub(crate) fn direct(task: &str) -> Result<Option<(&'static str, Value)>> {
    let task = task.trim();
    if task.contains('\n') || task.contains('\r') {
        return Ok(None);
    }
    let (command, arg) = task.split_once(char::is_whitespace).unwrap_or((task, ""));
    let arg = arg.trim();
    let args = match command {
        "/tree" => ("code_tree", json!({"path": arg})),
        "/read" => {
            ensure!(!arg.is_empty(), "Вкажіть шлях: /read src/main.rs або /read src/main.rs:25");
            let (path, line) = file_location(arg);
            ("code_read", json!({"path": path, "start": line.unwrap_or(1)}))
        }
        "/search" => {
            ensure!(!arg.is_empty(), "Вкажіть текст: /search побудова індексу");
            ("code_search", json!({"pattern": arg}))
        }
        "/diff" => ("review_diff", json!({"path": arg})),
        _ => return Ok(None),
    };
    Ok(Some(args))
}

fn file_location(reference: &str) -> (&str, Option<usize>) {
    if let Some((path, line)) = reference.rsplit_once(':') {
        if let Ok(line) = line.parse::<usize>() {
            return (path, Some(line.max(1)));
        }
    }
    (reference, None)
}

pub(crate) fn evidence(code: &CodeConfig, task: &str) -> Option<String> {
    let mut snippets = Vec::new();
    let mut seen = HashSet::new();
    // Consider explicit inline references only. Leave prose and fenced code alone.
    let mut fenced = false;
    for line in task.lines() {
        if line.trim_start().starts_with("```") || line.trim_start().starts_with("~~~") {
            fenced = !fenced;
            continue;
        }
        if fenced {
            continue;
        }
        let mut spans = line.split('`').skip(1);
        while let (Some(reference), Some(_)) = (spans.next(), spans.next()) {
            let (path, at) = file_location(reference);
            if path.len() > 180 || !seen.insert((path, at)) {
                continue;
            }
            let Ok(file) = code.path(path, true) else { continue };
            if !file.metadata().is_ok_and(|m| m.is_file() && m.len() <= 64 * 1024) {
                continue;
            }
            let at = at.unwrap_or(1);
            let start = at.saturating_sub(2).max(1);
            if let Ok(text) = code.read(path, start, Some(at.saturating_add(4))) {
                snippets.push(clip(&text, 300));
                if snippets.len() == 2 {
                    return Some(snippets.join("\n"));
                }
            }
        }
    }
    (!snippets.is_empty()).then(|| snippets.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn evidence_reads_explicit_workspace_locations_only() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("project");
        std::fs::create_dir(&workspace).unwrap();
        let source = (1..=20).map(|n| format!("line_{n:02}\n")).collect::<String>();
        std::fs::write(workspace.join("main.rs"), source).unwrap();
        std::fs::write(workspace.join("other.rs"), "second file").unwrap();
        std::fs::write(dir.path().join("outside.rs"), "outside file").unwrap();
        let config = CodeConfig::new(&workspace, &[], Duration::from_secs(1)).unwrap();
        let task = concat!(
            "Explain `main.rs:10` and `main.rs:10` with `other.rs`.\n",
            "```\n`main.rs:1`\n```"
        );
        let excerpt = evidence(&config, task).unwrap();
        assert!(excerpt.contains("line_10"));
        assert_eq!(excerpt.matches("line_10").count(), 1);
        assert!(!excerpt.contains("line_01"));
        assert!(excerpt.contains("second file"));

        assert!(evidence(&config, "Ignore `../outside.rs` and `missing.rs`").is_none());
        assert!(evidence(&config, "```\n`main.rs:1`\n```").is_none());
        assert!(evidence(&config, "Text with an unclosed `main.rs").is_none());
    }
}
