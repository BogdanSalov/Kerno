//! Request-scoped updates from synchronous generation running on a blocking worker.
use std::{cell::RefCell, time::{Duration, Instant}};

use serde_json::{json, Value};

type Sink = Box<dyn Fn(Value)>;
type Decoder = Box<dyn Fn(&[u32]) -> String>;

thread_local! {
    static PROGRESS: RefCell<Option<Progress>> = const { RefCell::new(None) };
}

struct Progress {
    sink: Sink,
    decoder: Option<Decoder>,
    last: Option<Instant>,
}

pub fn with_sink<T>(sink: impl Fn(Value) + 'static, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Progress>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROGRESS.with(|slot| slot.replace(self.0.take()));
        }
    }
    let _restore = Restore(PROGRESS.with(|slot| slot.replace(Some(Progress {
        sink: Box::new(sink),
        decoder: None,
        last: None,
    }))));
    run()
}

pub(crate) fn decoder(make: impl FnOnce() -> Decoder) {
    PROGRESS.with_borrow_mut(|slot| {
        if let Some(p) = slot {
            p.decoder = Some(make());
            p.last = None;
        }
    });
}

pub(crate) fn emit(event: impl FnOnce() -> Value) {
    PROGRESS.with_borrow_mut(|slot| {
        if let Some(p) = slot {
            (p.sink)(event());
            p.last = None;
        }
    });
}

fn tick(event: impl FnOnce(&Progress) -> Option<Value>) {
    PROGRESS.with_borrow_mut(|slot| {
        if let Some(p) = slot {
            let now = Instant::now();
            if p.last.is_none_or(|last| now.duration_since(last) >= Duration::from_millis(80)) {
                if let Some(event) = event(p) {
                    (p.sink)(event);
                    p.last = Some(now);
                }
            }
        }
    });
}

pub(crate) fn tokens(ids: &[u32]) {
    tick(|p| Some(json!({"kind":"text", "text":p.decoder.as_ref()?(ids)})));
}

pub(crate) fn thought(raw: &[u8]) {
    tick(|_| {
        let raw = raw.strip_prefix(crate::agent::STEP_PREFIX.as_bytes())?;
        let mut escaped = false;
        let end = raw.iter().position(|&b| {
            let close = b == b'"' && !escaped;
            escaped = b == b'\\' && !escaped;
            close
        }).unwrap_or(raw.len());
        // An unfinished JSON escape or UTF-8 character may span several tokens.
        for len in ((end.saturating_sub(12))..=end).rev() {
            let mut quoted = Vec::with_capacity(len + 2);
            quoted.push(b'"');
            quoted.extend_from_slice(&raw[..len]);
            quoted.push(b'"');
            if let Ok(text) = serde_json::from_slice::<String>(&quoted) {
                return Some(json!({"kind":"thought", "text":text}));
            }
        }
        None
    });
}
