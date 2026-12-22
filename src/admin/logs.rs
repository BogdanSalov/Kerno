//! Останні рядки журналу в пам'яті: їх видно на сторінці керування за будь-якого способу запуску.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Arc, Mutex, MutexGuard};

use serde::Serialize;
use tracing_subscriber::fmt::MakeWriter;

const LINES: usize = 1000;
const MAX_LINE: usize = 4000;

#[derive(Default)]
struct State {
    /// Номер першого рядка в черзі.
    first: u64,
    lines: VecDeque<String>,
}

/// Клони спільні.
#[derive(Clone, Default)]
pub struct Logs(Arc<Mutex<State>>);

#[derive(Debug, PartialEq, Serialize)]
pub struct Page {
    /// З цим номером клієнт прийде по наступні рядки.
    pub next: u64,
    pub lines: Vec<String>,
}

impl Logs {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn push(&self, text: &str) {
        let mut state = self.lock();
        for line in text.lines() {
            state.lines.push_back(line.chars().take(MAX_LINE).collect());
        }
        while state.lines.len() > LINES {
            state.lines.pop_front();
            state.first += 1;
        }
    }

    /// Рядки від номера `since`. Номер із майбутнього лишився від попереднього запуску сервера.
    pub fn since(&self, since: u64) -> Page {
        let state = self.lock();
        let next = state.first + state.lines.len() as u64;
        let from = if since > next { state.first } else { since.max(state.first) };
        Page { next, lines: state.lines.iter().skip((from - state.first) as usize).cloned().collect() }
    }

    pub fn clear(&self) {
        let mut state = self.lock();
        state.first += state.lines.len() as u64;
        state.lines.clear();
    }
}

/// Один запис журналу tracing пише одним викликом.
pub struct Writer(Logs);

impl Write for Writer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.push(&String::from_utf8_lossy(bytes));
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl MakeWriter<'_> for Logs {
    type Writer = Writer;

    fn make_writer(&self) -> Writer {
        Writer(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_gets_only_new_lines() {
        let logs = Logs::default();
        logs.push("a\nb\n");
        assert_eq!(logs.since(0), Page { next: 2, lines: vec!["a".into(), "b".into()] });
        logs.push("c");
        assert_eq!(logs.since(2), Page { next: 3, lines: vec!["c".into()] });
        assert_eq!(logs.since(3).lines.len(), 0);
        assert_eq!(logs.since(99).lines.len(), 3, "сервер перезапустився, а сторінка лишилась відкритою");
        for i in 0..LINES {
            logs.push(&i.to_string());
        }
        assert_eq!(logs.since(0).lines.len(), LINES);
        assert_eq!(logs.since(0).next, 3 + LINES as u64);
        logs.clear();
        assert!(logs.since(0).lines.is_empty());
    }
}
