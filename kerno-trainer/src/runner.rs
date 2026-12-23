//! Запуск kerno-train у фоні: черга команд, рядки виводу в канал, зупинка.
//!
//! Навчання зупиняється файлом STOP у теці етапу: kerno-train сам зберігає чекпойнт і виходить,
//! тож ваги ніколи не обриваються посеред запису. Підготовку корпусу можна просто перервати.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

/// Одна команда kerno-train.
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    /// Що показати користувачу: «Навчаю токенізатор».
    pub label: String,
    pub args: Vec<String>,
}

#[cfg(test)]
impl Task {
    pub fn new(label: &str, args: &[&str]) -> Self {
        Task { label: label.into(), args: args.iter().map(|s| s.to_string()).collect() }
    }
}

pub enum Out {
    Started(String),
    /// Рядок stdout (результати: статистика корпусу, згенерований текст).
    Stdout(String),
    /// Рядок stderr (журнал і `@progress`).
    Stderr(String),
    /// Уся черга завершилась: `Ok` або текст помилки.
    Finished(Result<(), String>),
}

pub struct Running {
    pub rx: Receiver<Out>,
    child: Arc<Mutex<Option<Child>>>,
    cancelled: Arc<AtomicBool>,
    /// Тека етапу навчання, у якій STOP зупиняє kerno-train зі збереженням.
    stop_dir: Option<PathBuf>,
}

/// Де лежить kerno-train: змінна KERNO_TRAIN, поруч із цією програмою, або в PATH.
pub fn find_trainer() -> Option<PathBuf> {
    let name = format!("kerno-train{}", std::env::consts::EXE_SUFFIX);
    if let Some(p) = std::env::var_os("KERNO_TRAIN").map(PathBuf::from) {
        return p.is_file().then_some(p);
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        let p = dir.join(&name);
        if p.is_file() {
            return Some(p);
        }
    }
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).map(|d| d.join(&name)).collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .find(|p| p.is_file())
}

impl Running {
    pub fn start(exe: PathBuf, tasks: Vec<Task>, stop_dir: Option<PathBuf>, wake: impl Fn() + Send + Sync + 'static) -> Running {
        let (tx, rx) = channel();
        let child: Arc<Mutex<Option<Child>>> = Arc::default();
        let cancelled = Arc::new(AtomicBool::new(false));
        let (c, cancel) = (child.clone(), cancelled.clone());
        if let Some(d) = &stop_dir {
            let _ = std::fs::remove_file(d.join(STOP_FILE));
        }
        std::thread::spawn(move || {
            let wake = Arc::new(wake);
            let res = run_all(&exe, tasks, &tx, &c, &cancel, wake.clone());
            let _ = tx.send(Out::Finished(res));
            wake();
        });
        Running { rx, child, cancelled, stop_dir }
    }

    /// Зупинити: навчання — зі збереженням чекпойнта, решту команд — одразу.
    /// `true`, якщо зупинка м'яка й треба дочекатися виходу kerno-train.
    pub fn stop(&self) -> bool {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Some(d) = &self.stop_dir {
            if std::fs::write(d.join(STOP_FILE), b"").is_ok() {
                return true;
            }
        }
        self.kill();
        false
    }

    pub fn kill(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Some(ch) = self.child.lock().unwrap().as_mut() {
            let _ = ch.kill();
        }
    }
}

/// Те саме ім'я, що й `trainer::STOP_FILE` у kerno.
pub const STOP_FILE: &str = "STOP";

fn pump(r: impl Read + Send + 'static, tx: Sender<Out>, wrap: fn(String) -> Out, wake: Arc<dyn Fn() + Send + Sync>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        for line in BufReader::new(r).lines() {
            let Ok(line) = line else { break };
            if tx.send(wrap(line)).is_err() {
                break;
            }
            wake();
        }
    })
}

fn run_all(
    exe: &Path,
    tasks: Vec<Task>,
    tx: &Sender<Out>,
    child: &Mutex<Option<Child>>,
    cancelled: &AtomicBool,
    wake: Arc<impl Fn() + Send + Sync + 'static>,
) -> Result<(), String> {
    let wake: Arc<dyn Fn() + Send + Sync> = wake;
    for t in tasks {
        if cancelled.load(Ordering::SeqCst) {
            return Err("зупинено".into());
        }
        let _ = tx.send(Out::Started(t.label.clone()));
        wake();
        let mut ch = Command::new(exe)
            .args(&t.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("не вдалося запустити {}: {e}", exe.display()))?;
        let out = pump(ch.stdout.take().unwrap(), tx.clone(), Out::Stdout, wake.clone());
        let err = pump(ch.stderr.take().unwrap(), tx.clone(), Out::Stderr, wake.clone());
        *child.lock().unwrap() = Some(ch);
        let _ = out.join();
        let _ = err.join();
        let status = child.lock().unwrap().take().map(|mut c| c.wait());
        match status {
            Some(Ok(s)) if s.success() => {}
            _ if cancelled.load(Ordering::SeqCst) => return Err("зупинено".into()),
            Some(Ok(s)) => return Err(format!("{}: kerno-train завершився з кодом {}", t.label, s.code().unwrap_or(-1))),
            Some(Err(e)) => return Err(format!("{}: {e}", t.label)),
            None => return Err("зупинено".into()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(r: &Running) -> (Vec<String>, Result<(), String>) {
        let mut lines = Vec::new();
        loop {
            match r.rx.recv().unwrap() {
                Out::Stdout(l) | Out::Stderr(l) => lines.push(l),
                Out::Started(_) => {}
                Out::Finished(res) => return (lines, res),
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn runs_queue_in_order_and_stops_on_error() {
        let sh = PathBuf::from("/bin/sh");
        let r = Running::start(
            sh.clone(),
            vec![
                Task::new("a", &["-c", "echo one; echo two >&2"]),
                Task::new("b", &["-c", "exit 3"]),
                Task::new("c", &["-c", "echo never"]),
            ],
            None,
            || {},
        );
        let (lines, res) = collect(&r);
        assert!(lines.contains(&"one".to_string()) && lines.contains(&"two".to_string()));
        assert!(!lines.contains(&"never".to_string()));
        assert!(res.unwrap_err().contains("кодом 3"));
    }

    #[cfg(unix)]
    #[test]
    fn soft_stop_writes_stop_file_and_hard_stop_kills() {
        let dir = tempfile::tempdir().unwrap();
        let stop = dir.path().join(STOP_FILE);
        // «Навчання», яке чекає на STOP і виходить саме.
        let script = format!("while [ ! -e '{}' ]; do sleep 0.05; done; echo saved", stop.display());
        let r = Running::start(PathBuf::from("/bin/sh"), vec![Task::new("train", &["-c", &script])], Some(dir.path().into()), || {});
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(r.stop());
        let (lines, _) = collect(&r);
        assert_eq!(lines, vec!["saved".to_string()]);

        let r = Running::start(PathBuf::from("/bin/sh"), vec![Task::new("prep", &["-c", "exec sleep 30"])], None, || {});
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!r.stop());
        assert_eq!(collect(&r).1.unwrap_err(), "зупинено");
    }
}
