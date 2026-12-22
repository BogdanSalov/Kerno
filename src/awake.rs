//! Комп'ютер не засинає сам, поки модель відповідає.
//!
//! Блокування тримають системні програми: кожна запускає `cat` і діє, доки той читає наш канал. Канал закривається
//! і тоді, коли сервер аварійно завершився, тож забуте блокування неможливе. Закрита кришка ноутбука чи команда
//! «Призупинити» — свідома дія, тому від них окремо не захищаємо.

use std::process::Stdio;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::Notify;

/// Після відповіді комп'ютер ще трохи не спить, щоб телефон устиг її забрати.
const GRACE: Duration = Duration::from_secs(60);

/// logind не дозволяє блокувати сон, доки користувач не ввійшов у систему, а idle дозволяє, тому це окремі запити.
/// GNOME присипляє комп'ютер сам і зважає лише на блокування у власному сеансі.
#[cfg(target_os = "linux")]
const LOCKS: &[&[&str]] = &[
    &["systemd-inhibit", "--what=sleep", "--who=Kerno", "--why=Kerno відповідає", "--mode=block", "cat"],
    &["systemd-inhibit", "--what=idle", "--who=Kerno", "--why=Kerno відповідає", "--mode=block", "cat"],
    &["gnome-session-inhibit", "--app-id", "kerno", "--reason", "Kerno відповідає", "--inhibit", "suspend", "cat"],
];
#[cfg(not(target_os = "linux"))]
const LOCKS: &[&[&str]] = &[];

#[derive(Default)]
struct State {
    active: usize,
    keeping: bool,
}

struct Shared {
    locks: Vec<Vec<String>>,
    grace: Duration,
    state: Mutex<State>,
    changed: Notify,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Тримає блокування, доки є робота, і ще `grace` після неї.
    async fn keep(self: Arc<Self>) {
        let held: Vec<(Child, ChildStdin)> = self.locks.iter().filter_map(|lock| start(lock)).collect();
        loop {
            let idle = self.state().active == 0;
            if !idle {
                self.changed.notified().await;
            } else if tokio::time::timeout(self.grace, self.changed.notified()).await.is_err() {
                let mut state = self.state();
                if state.active == 0 {
                    state.keeping = false;
                    break;
                }
            }
        }
        for (mut child, stdin) in held {
            drop(stdin);
            let _ = child.wait().await;
        }
    }
}

fn start(lock: &[String]) -> Option<(Child, ChildStdin)> {
    let (program, args) = lock.split_first()?;
    match Command::new(program).args(args).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
        Ok(mut child) => child.stdin.take().map(|stdin| (child, stdin)),
        Err(error) => {
            tracing::debug!("{program}: {error}");
            None
        }
    }
}

/// Клони спільні. За замовчуванням нічого не блокує (для тестів).
#[derive(Clone)]
pub struct Awake(Arc<Shared>);

impl Default for Awake {
    fn default() -> Self {
        Self::new(&[], Duration::ZERO)
    }
}

impl Awake {
    pub fn system() -> Self {
        Self::new(LOCKS, GRACE)
    }

    fn new(locks: &[&[&str]], grace: Duration) -> Self {
        let locks = locks.iter().map(|lock| lock.iter().map(|arg| arg.to_string()).collect()).collect();
        Self(Arc::new(Shared { locks, grace, state: Mutex::default(), changed: Notify::new() }))
    }

    /// Комп'ютер не спить, доки живе результат. Викликати всередині tokio.
    pub fn hold(&self) -> Hold {
        let mut state = self.0.state();
        state.active += 1;
        if !self.0.locks.is_empty() && !std::mem::replace(&mut state.keeping, true) {
            tokio::spawn(self.0.clone().keep());
        }
        Hold(self.0.clone())
    }
}

pub struct Hold(Arc<Shared>);

impl Drop for Hold {
    fn drop(&mut self) {
        self.0.state().active -= 1;
        self.0.changed.notify_one();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lock_covers_overlapping_replies_and_is_released_after_them() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("log");
        let script = format!("echo on >> '{0}'; cat; echo off >> '{0}'", log.display());
        let awake = Awake::new(&[&["sh", "-c", &script], &["no-such-program-kerno"]], Duration::from_millis(300));
        let read = || std::fs::read_to_string(&log).unwrap_or_default();
        let wait = |want: &'static str| async move {
            for _ in 0..500 {
                if read() == want {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            panic!("очікували {want:?}, маємо {:?}", read());
        };

        let (first, second) = (awake.hold(), awake.hold());
        wait("on\n").await;
        drop(first);
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert_eq!(read(), "on\n", "друга відповідь ще триває");
        // Наступний запит одразу після відповіді продовжує те саме блокування.
        drop(second);
        let third = awake.hold();
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert_eq!(read(), "on\n");
        drop(third);
        wait("on\noff\n").await;

        let _again = awake.hold();
        wait("on\noff\non\n").await;
    }
}
