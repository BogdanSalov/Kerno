//! Request-scoped updates from synchronous generation running on a blocking worker.
use std::{cell::RefCell, time::{Duration, Instant}};

use serde_json::{json, Value};

type Sink = Box<dyn Fn(Value)>;
type Decoder = Box<dyn Fn(&[u32]) -> String>;

thread_local! {
    static DEADLINE: RefCell<Option<Instant>> = const { RefCell::new(None) };
    static PROGRESS: RefCell<Option<Progress>> = const { RefCell::new(None) };
}

struct Progress {
    sink: Sink,
    cancelled: Box<dyn Fn() -> bool>,
    decoder: Option<Decoder>,
    last: Option<Instant>,
    /// Коли модель дочитала запит і почала писати.
    writing: Option<Instant>,
}

pub fn with_stream<T>(
    sink: impl Fn(Value) + 'static,
    cancelled: impl Fn() -> bool + 'static,
    run: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<Progress>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROGRESS.with(|slot| slot.replace(self.0.take()));
        }
    }
    let _restore = Restore(PROGRESS.with(|slot| slot.replace(Some(Progress {
        sink: Box::new(sink),
        cancelled: Box::new(cancelled),
        decoder: None,
        last: None,
        writing: None,
    }))));
    run()
}

pub(crate) struct Deadline(Option<Instant>);

impl Deadline {
    pub(crate) fn start(started: Instant, budget: Duration) -> Self {
        let next = started.checked_add(budget);
        DEADLINE.with(|deadline| {
            let previous = *deadline.borrow();
            let first = match (previous, next) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            deadline.replace(first);
            Self(previous)
        })
    }
}

impl Drop for Deadline {
    fn drop(&mut self) {
        DEADLINE.with(|deadline| deadline.replace(self.0));
    }
}

pub(crate) fn remaining() -> Option<Duration> {
    DEADLINE.with_borrow(|deadline| deadline.map(|at| at.saturating_duration_since(Instant::now())))
}

pub(crate) fn expired() -> bool {
    remaining().is_some_and(|duration| duration.is_zero())
}

pub fn cancelled() -> bool {
    PROGRESS.with_borrow(|slot| slot.as_ref().is_some_and(|p| (p.cancelled)()))
}

pub(crate) fn check() -> anyhow::Result<()> {
    anyhow::ensure!(!expired(), "Вичерпано ліміт часу на завдання");
    anyhow::ensure!(!cancelled(), "Запит скасовано");
    Ok(())
}

pub(crate) fn decoder(make: impl FnOnce() -> Decoder) {
    PROGRESS.with_borrow_mut(|slot| {
        if let Some(p) = slot {
            p.decoder = Some(make());
            p.last = None;
            p.writing = Some(Instant::now());
        }
    });
}

/// Запит прочитано: від цього моменту рахується швидкість генерації.
pub(crate) fn writing() {
    PROGRESS.with_borrow_mut(|slot| {
        if let Some(p) = slot {
            p.writing = Some(Instant::now());
        }
    });
}

/// Токенів за секунду; None, якщо міряти ще нічого.
pub fn speed(tokens: usize, time: Duration) -> Option<f32> {
    let seconds = time.as_secs_f32();
    (tokens > 0 && seconds > 0.0).then(|| tokens as f32 / seconds)
}

impl Progress {
    /// Подія про текст, який модель саме пише. Перший токен дає ще читання запиту, тож у швидкість не входить.
    fn written(&self, kind: &str, text: String, tokens: usize) -> Value {
        let speed = self.writing.and_then(|at| speed(tokens.saturating_sub(1), at.elapsed()));
        json!({"kind":kind, "text":text, "tokens":tokens, "tokens_per_second":speed})
    }
}

pub fn emit(event: impl FnOnce() -> Value) {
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
    tick(|p| Some(p.written("text", p.decoder.as_ref()?(ids), ids.len())));
}

/// Стан тривалої дії (наприклад, читання контексту); частоту обмежує `tick`.
pub(crate) fn stage(text: impl FnOnce() -> String) {
    tick(|_| Some(json!({"kind":"stage", "text":text()})));
}

/// Стежить за читанням запиту: скільки вже прочитано й скільки ще чекати. Рахує лише те, чого немає в кеші,
/// тому швидкість береться від першого виклику.
pub(crate) fn reading(what: &'static str) -> impl Fn(usize, usize) -> anyhow::Result<()> {
    let start = std::cell::OnceCell::new();
    move |done, total| {
        check()?;
        let &(from, at) = start.get_or_init(|| (done, Instant::now()));
        if done < total {
            stage(|| {
                let (read, left) = (done - from, total - done);
                if read == 0 {
                    return format!("{what}…");
                }
                let percent = read * 100 / (read + left);
                match about(at.elapsed().mul_f64(left as f64 / read as f64)) {
                    Some(wait) => format!("{what} · {percent}% · ще приблизно {wait}"),
                    None => format!("{what} · {percent}%"),
                }
            });
        }
        Ok(())
    }
}

/// Час, округлений так, щоб оцінка не стрибала щомиті. None — чекати вже майже нічого.
fn about(time: Duration) -> Option<String> {
    match time.as_secs_f64().ceil() as u64 {
        0..=1 => None,
        s @ 2..=9 => Some(format!("{s} с")),
        s @ 10..=55 => Some(format!("{} с", s.div_ceil(5) * 5)),
        s => Some(format!("{} хв", (s + 30) / 60)),
    }
}

/// Модель пише вміст файлу.
pub(crate) fn file(tokens: usize) {
    tick(|p| Some(p.written("stage", "Агент пише вміст файлу".into(), tokens)));
}

/// Показує думку, доки модель її пише; далі — скільки токенів виклику вже готово.
pub(crate) fn thought(raw: &[u8], tokens: usize) {
    tick(|p| {
        let raw = raw.strip_prefix(crate::agent::STEP_PREFIX.as_bytes())?;
        let mut escaped = false;
        let end = raw.iter().position(|&b| {
            let close = b == b'"' && !escaped;
            escaped = b == b'\\' && !escaped;
            close
        }).unwrap_or(raw.len());
        if end < raw.len() {
            return Some(p.written("stage", "Агент готує дію або відповідь".into(), tokens));
        }
        // An unfinished JSON escape or UTF-8 character may span several tokens.
        for len in ((end.saturating_sub(12))..=end).rev() {
            let mut quoted = Vec::with_capacity(len + 2);
            quoted.push(b'"');
            quoted.extend_from_slice(&raw[..len]);
            quoted.push(b'"');
            if let Ok(text) = serde_json::from_slice::<String>(&quoted) {
                return Some(p.written("thought", text, tokens));
            }
        }
        None
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn reading_estimates_the_rest_from_what_is_not_cached() {
        let events = Rc::new(RefCell::new(vec![]));
        let seen = Rc::clone(&events);
        with_stream(move |event| seen.borrow_mut().push(event["text"].as_str().unwrap().to_owned()), || false, || {
            let read = reading("Читаю запит");
            read(1000, 1400).unwrap();
            std::thread::sleep(Duration::from_millis(100));
            read(1010, 1400).unwrap();
            read(1400, 1400).unwrap();
        });
        let events = events.borrow();
        assert_eq!((events.len(), events[0].as_str()), (2, "Читаю запит…"));
        // 10 токенів щонайменше за 0,1 с, лишилося 390.
        assert!(events[1].starts_with("Читаю запит · 2% · ще приблизно "), "{}", events[1]);
        assert!(with_stream(|_| {}, || true, || reading("")(0, 1)).is_err());
        let text = |s| about(Duration::from_secs(s)).unwrap_or_default();
        assert_eq!([1, 4, 12, 55, 56, 89, 95].map(text), ["", "4 с", "15 с", "55 с", "1 хв", "1 хв", "2 хв"]);
    }

    #[test]
    fn speed_counts_only_tokens_written_after_reading_the_prompt() {
        let events = Rc::new(RefCell::new(vec![]));
        let seen = Rc::clone(&events);
        with_stream(move |event| seen.borrow_mut().push(event), || false, || {
            stage(|| "Читання".into());
            decoder(|| Box::new(|ids| ids.len().to_string()));
            tokens(&[1]);
            std::thread::sleep(Duration::from_millis(100));
            tokens(&[1, 2, 3]);
        });
        let events = events.borrow();
        assert!(events[0]["tokens_per_second"].is_null() && events[0].get("tokens").is_none());
        assert!(events[1]["tokens_per_second"].is_null());
        assert_eq!((&events[2]["text"], &events[2]["tokens"]), (&json!("3"), &json!(3)));
        // Два токени щонайменше за 100 мс.
        let live = events[2]["tokens_per_second"].as_f64().unwrap();
        assert!(live > 0.0 && live <= 20.0, "{live}");
        assert_eq!((speed(0, Duration::from_secs(1)), speed(5, Duration::ZERO)), (None, None));
    }
}
