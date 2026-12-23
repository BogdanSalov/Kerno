//! Фонові завдання: робота агента й звичайні відповіді чату. Завдання належить серверу, а не HTTP-з'єднанню: клієнт може
//! закрити чат, повернутися й побачити прогрес або результат. Зупиняє його лише «Стоп».

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use anyhow::Result;
use axum::body::Body;
use axum::http::{header, HeaderName};
use axum::response::{IntoResponse, Response};
use kerno::pipeline::{sanitize_user, Engine};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::{watch, Notify};

pub const STREAM_TYPE: &str = "application/x-ndjson";
/// Скільки завершених завдань тримати в пам'яті для клієнтів, які повернуться пізніше.
const KEEP_FINISHED: usize = 32;
const STOPPED: &str = "Зупинено";

#[derive(Default)]
struct State {
    steps: Vec<Value>,
    stage: Option<(u64, Value)>,
    outcome: Option<std::result::Result<Value, String>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Agent,
    /// Звичайна відповідь (`/api/chat`): без кроків, а подія `text` містить увесь написаний текст.
    Chat,
}

pub struct Job {
    seq: u64,
    started: std::time::Instant,
    pub kind: Kind,
    pub task: String,
    /// Ключ, який придумав клієнт: за ним він упізнає своє завдання після обриву зв'язку.
    pub request_id: Option<String>,
    cancel: AtomicBool,
    stop: Notify,
    state: Mutex<State>,
    changed: watch::Sender<u64>,
}

impl Job {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn update(&self, change: impl FnOnce(&mut State, u64)) {
        // Спершу стан, потім номер зміни: інакше читач міг би прокинутися зарано.
        let next = *self.changed.borrow() + 1;
        change(&mut self.state(), next);
        self.changed.send_modify(|version| *version += 1);
    }

    fn push(&self, event: Value) {
        self.update(|state, version| {
            if event["kind"] == "step" {
                state.steps.push(event);
            } else {
                state.stage = Some((version, event));
            }
        });
    }

    fn finish(&self, outcome: std::result::Result<Value, String>) {
        self.update(|state, _| state.outcome = Some(outcome));
    }

    pub fn active(&self) -> bool {
        self.state().outcome.is_none()
    }

    /// Зупинена відповідь чату лише дописує останній токен, тож не заважає наступному повідомленню.
    fn blocks_next(&self) -> bool {
        self.active() && !(self.kind == Kind::Chat && self.cancel.load(Ordering::SeqCst))
    }

    fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        self.stop.notify_one();
    }

    fn header(&self) -> Value {
        json!({"kind":"job", "request_id":self.request_id, "task":self.task, "chat":self.kind == Kind::Chat})
    }

    /// Стан завдання для клієнта, який щойно відкрив чат.
    pub fn snapshot(&self) -> Value {
        let mut view = self.header();
        view["state"] = match &self.state().outcome {
            None => "active".into(),
            Some(Ok(result)) => {
                view["result"] = result.clone();
                "done".into()
            }
            Some(Err(error)) => {
                view["error"] = error.clone().into();
                "error".into()
            }
        };
        view
    }

    async fn wait(&self) -> std::result::Result<Value, String> {
        let mut changed = self.changed.subscribe();
        loop {
            changed.borrow_and_update();
            if let Some(outcome) = self.state().outcome.clone() {
                return outcome;
            }
            // Відправник живе в самому завданні, тож канал не закриється.
            let _ = changed.changed().await;
        }
    }

    /// NDJSON: усі кроки від початку, поточний стан, потім нові події й результат.
    pub fn follow(self: Arc<Self>) -> Response {
        struct Follower {
            job: Arc<Job>,
            changed: watch::Receiver<u64>,
            heartbeat: tokio::time::Interval,
            queue: VecDeque<Value>,
            steps: usize,
            stage: u64,
            done: bool,
        }
        let mut heartbeat = tokio::time::interval(Duration::from_secs(1));
        heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let follower = Follower {
            changed: self.changed.subscribe(),
            queue: VecDeque::from([self.header()]),
            job: self,
            heartbeat,
            steps: 0,
            stage: 0,
            done: false,
        };
        let stream = futures_util::stream::unfold(follower, |mut f| async move {
            loop {
                if let Some(event) = f.queue.pop_front() {
                    return Some((Ok::<_, std::convert::Infallible>(format!("{event}\n")), f));
                }
                if f.done {
                    return None;
                }
                f.changed.borrow_and_update();
                {
                    let state = f.job.state();
                    f.queue.extend(state.steps[f.steps..].iter().cloned());
                    f.steps = state.steps.len();
                    if let Some((version, event)) = state.stage.as_ref().filter(|(version, _)| *version > f.stage) {
                        f.stage = *version;
                        f.queue.push_back(event.clone());
                    }
                    if let Some(outcome) = &state.outcome {
                        f.done = true;
                        f.queue.push_back(match outcome {
                            Ok(result) => json!({"kind":"result", "result":result}),
                            Err(error) => json!({"kind":"error", "text":error}),
                        });
                    }
                }
                if f.queue.is_empty() {
                    tokio::select! {
                        biased;
                        _ = f.changed.changed() => {}
                        _ = f.heartbeat.tick() => f.queue.push_back(json!({"kind":"heartbeat"})),
                    }
                }
            }
        });
        stream_response(Body::from_stream(stream))
    }
}

pub fn stream_response(body: Body) -> Response {
    let headers = [
        (header::CONTENT_TYPE, STREAM_TYPE),
        (header::CACHE_CONTROL, "no-cache, no-transform"),
        (HeaderName::from_static("x-accel-buffering"), "no"),
    ];
    (headers, body).into_response()
}

/// Останнє завдання кожного чату (ключ `user~chat`).
#[derive(Default)]
pub struct Jobs {
    seq: AtomicU64,
    jobs: Mutex<HashMap<String, Arc<Job>>>,
    awake: crate::awake::Awake,
    totals: Arc<Mutex<Totals>>,
}

/// Підсумок від запуску сервера.
#[derive(Clone, Default, Serialize)]
pub struct Totals {
    pub done: u64,
    /// Помилки, без зупинених користувачем.
    pub failed: u64,
    /// Швидкість останньої відповіді моделі, токенів за секунду.
    pub speed: Option<f64>,
}

impl Totals {
    fn add(&mut self, outcome: &std::result::Result<Value, String>, cancelled: bool) {
        match outcome {
            Ok(result) => {
                self.done += 1;
                let speed = result["stats"]["tokens_per_second"].as_f64().or(result["tokens_per_second"].as_f64());
                self.speed = speed.or(self.speed);
            }
            Err(_) if cancelled => {}
            Err(_) => self.failed += 1,
        }
    }
}

impl Jobs {
    pub fn new(awake: crate::awake::Awake) -> Self {
        Self { awake, ..Self::default() }
    }

    /// Скільки завдань зараз виконується або чекає в черзі.
    pub fn active(&self) -> usize {
        self.lock().values().filter(|job| job.active()).count()
    }

    pub fn totals(&self) -> Totals {
        self.totals.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
    }

    /// Незавершені завдання для сторінки керування, найдавніші першими.
    pub fn list(&self) -> Vec<Value> {
        let mut active: Vec<_> = self.lock().iter().filter(|(_, job)| job.active()).map(|(key, job)| (key.clone(), job.clone())).collect();
        active.sort_by_key(|(_, job)| job.seq);
        active.into_iter().map(|(key, job)| json!({
            "user_id": key,
            "chat": job.kind == Kind::Chat,
            "task": job.task.chars().take(120).collect::<String>(),
            "seconds": job.started.elapsed().as_secs(),
        })).collect()
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, Arc<Job>>> {
        self.jobs.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn get(&self, user_id: &str) -> Option<Arc<Job>> {
        self.lock().get(&sanitize_user(user_id)).cloned()
    }

    /// Просить завдання чату зупинитися; false — нічого не виконується.
    pub fn stop(&self, user_id: &str) -> bool {
        match self.get(user_id).filter(|job| job.active()) {
            Some(job) => {
                job.cancel();
                true
            }
            None => false,
        }
    }

    /// Після відкату результат, який побачать нові клієнти, вже не пропонує ні скасувати, ні продовжити.
    pub fn mark_undone(&self, user_id: &str, run_id: &str) {
        let Some(job) = self.get(user_id) else { return };
        let mut state = job.state();
        if let Some(Ok(result)) = state.outcome.as_mut().filter(|o| o.as_ref().is_ok_and(|r| r["run_id"] == run_id)) {
            result["changed_files"] = json!([]);
            result["pending"] = Value::Null;
            result["resumable"] = false.into();
            result["undone"] = true.into();
        }
    }

    /// Зупиняє завдання чату, чекає на його кінець і забуває результат (кінець сесії, видалення чату).
    pub async fn discard(&self, user_id: &str) {
        let key = sanitize_user(user_id);
        let Some(job) = self.get(&key) else { return };
        job.cancel();
        let _ = job.wait().await;
        let mut jobs = self.lock();
        if jobs.get(&key).is_some_and(|current| current.seq == job.seq) {
            jobs.remove(&key);
        }
    }

    /// Те саме для всіх чатів користувача.
    pub async fn discard_user(&self, user_id: &str) {
        let key = sanitize_user(user_id);
        let base = kerno::pipeline::base_user(&key);
        let keys: Vec<String> = self.lock().keys().filter(|k| kerno::pipeline::base_user(k) == base).cloned().collect();
        for key in keys {
            self.discard(&key).await;
        }
    }

    /// Вимкнення сервера: стан завдань уже на диску, їх можна буде продовжити.
    pub fn stop_all(&self) {
        for job in self.lock().values() {
            job.cancel();
        }
    }

    /// Ставить завдання в чергу до рушія. В одному чаті одночасно виконується одне.
    pub fn start<T: Serialize + Send + 'static>(
        &self,
        kind: Kind,
        engine: Arc<tokio::sync::Mutex<Engine>>,
        user_id: &str,
        task: String,
        request_id: Option<String>,
        run: impl FnOnce(&mut Engine) -> Result<T> + Send + 'static,
    ) -> Result<Arc<Job>> {
        let key = sanitize_user(user_id);
        let job = Arc::new(Job {
            seq: self.seq.fetch_add(1, Ordering::Relaxed),
            started: std::time::Instant::now(),
            kind,
            task,
            request_id,
            cancel: AtomicBool::new(false),
            stop: Notify::new(),
            state: Mutex::default(),
            changed: watch::Sender::new(0),
        });
        {
            let mut jobs = self.lock();
            anyhow::ensure!(
                !jobs.get(&key).is_some_and(|job| job.blocks_next()),
                "Kerno ще працює над попереднім повідомленням у цьому чаті. Дочекайтеся результату або натисніть «Стоп»"
            );
            jobs.insert(key, job.clone());
            let mut finished: Vec<_> = jobs.iter().filter(|(_, job)| !job.active()).map(|(k, job)| (job.seq, k.clone())).collect();
            finished.sort_unstable();
            for (_, key) in finished.iter().rev().skip(KEEP_FINISHED) {
                jobs.remove(key);
            }
        }
        let worker = job.clone();
        let awake = self.awake.hold();
        let totals = self.totals.clone();
        tokio::spawn(async move {
            let _awake = awake;
            if engine.try_lock().is_err() {
                worker.push(json!({"kind":"stage", "text":"У черзі: модель зайнята іншим запитом…"}));
            }
            let mut guard = tokio::select! {
                biased;
                _ = worker.stop.notified() => {
                    worker.finish(Err(if kind == Kind::Chat { STOPPED } else { "Завдання зупинено до початку виконання." }.into()));
                    return;
                }
                guard = engine.lock_owned() => guard,
            };
            let (events, cancelled) = (worker.clone(), worker.clone());
            let result = tokio::task::spawn_blocking(move || {
                kerno::progress::with_stream(
                    move |event| events.push(event),
                    move || cancelled.cancel.load(Ordering::SeqCst),
                    || run(&mut guard),
                )
            }).await;
            let outcome = match result {
                Ok(Ok(reply)) => serde_json::to_value(reply).map_err(|e| e.to_string()),
                // Користувач сам натиснув «Стоп» ще до першого слова: це не помилка моделі.
                Ok(Err(_)) if kind == Kind::Chat && worker.cancel.load(Ordering::SeqCst) => Err(STOPPED.into()),
                Ok(Err(error)) => Err(error.to_string()),
                Err(error) => Err(format!("завдання аварійно завершилося: {error}")),
            };
            totals.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).add(&outcome, worker.cancel.load(Ordering::SeqCst));
            worker.finish(outcome);
        });
        Ok(job)
    }

    /// Відповідь на запит, що запустив завдання: потік подій або один JSON наприкінці.
    pub async fn respond(job: Arc<Job>, stream: bool) -> Result<Response> {
        if stream {
            return Ok(job.follow());
        }
        match job.wait().await {
            Ok(result) => Ok(axum::Json(result).into_response()),
            Err(error) => Err(anyhow::anyhow!(error)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use kerno::model::Config;
    use kerno::pipeline::{AgentConfig, EngineConfig, MEM_DIM};

    fn engine(dir: &std::path::Path) -> Arc<tokio::sync::Mutex<Engine>> {
        let engine = Engine::new(EngineConfig {
            check_code: true,
            python: None,
            roles: Default::default(),
            seed: 1,
            target_precision: kerno::quant::Precision::Int8,
            draft: kerno::pipeline::DraftKind::Int4,
            spec_k: 4,
            max_new_simple: 8,
            max_new_complex: 8,
            recall_k: 3,
            memory_dir: dir.join("memory"),
            checkpoint: None,
            draft_checkpoint: None,
            web: None,
            model_config: Config::preset("tiny", kerno::tokenizer::VOCAB, MEM_DIM),
            sessions_dir: dir.join("sessions"),
            adapters_dir: dir.join("adapters"),
            hf: None,
            agent: AgentConfig { dir: dir.join("agent"), ..Default::default() },
        })
        .unwrap();
        Arc::new(tokio::sync::Mutex::new(engine))
    }

    /// Завдання, що звітує про кроки й працює, доки його не зупинять.
    fn endless(_: &mut Engine) -> Result<Value> {
        kerno::progress::emit(|| json!({"kind":"step", "step":{"n":1}}));
        while !kerno::progress::cancelled() {
            std::thread::sleep(Duration::from_millis(5));
        }
        anyhow::bail!("stopped")
    }

    async fn next(body: &mut (impl StreamExt<Item = Result<axum::body::Bytes, axum::Error>> + Unpin)) -> Value {
        loop {
            let line = body.next().await.expect("потік триває").unwrap();
            let event: Value = serde_json::from_slice(&line).unwrap();
            if event["kind"] != "heartbeat" {
                return event;
            }
        }
    }

    #[tokio::test]
    async fn job_outlives_its_client_and_stops_on_request() {
        let dir = tempfile::tempdir().unwrap();
        let (engine, jobs) = (engine(dir.path()), Jobs::default());
        let job = jobs.start(Kind::Agent, engine.clone(), "u~c", "task".into(), Some("key".into()), endless).unwrap();
        let mut body = job.clone().follow().into_body().into_data_stream();
        assert_eq!(next(&mut body).await["request_id"], "key");
        assert_eq!(next(&mut body).await["step"]["n"], 1);
        drop(body);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(job.active(), "обрив зв'язку не зупиняє завдання");
        assert_eq!(jobs.active(), 1);
        assert_eq!((&jobs.list()[0]["user_id"], &jobs.list()[0]["task"]), (&json!("u~c"), &json!("task")));
        assert!(jobs.start(Kind::Agent, engine.clone(), "u~c", "again".into(), None, endless).is_err());

        // Завдання іншого чату чекає в черзі, і його можна скасувати ще до початку.
        let queued = jobs.start(Kind::Agent, engine.clone(), "u~d", "second".into(), None, endless).unwrap();
        assert!(jobs.stop("u~d"));
        assert!(queued.wait().await.unwrap_err().contains("до початку"));

        // Новий клієнт бачить усе від першого кроку.
        let mut body = jobs.get("u~c").unwrap().follow().into_body().into_data_stream();
        next(&mut body).await;
        assert_eq!(next(&mut body).await["step"]["n"], 1);
        assert!(jobs.stop("u~c"));
        assert_eq!(next(&mut body).await, json!({"kind":"error", "text":"stopped"}));
        assert!(body.next().await.is_none());
        assert_eq!(job.snapshot()["state"], "error");
        assert!(!jobs.stop("u~c"));
        assert_eq!(jobs.active(), 0);
        jobs.discard_user("u").await;
        assert!(jobs.get("u~c").is_none() && jobs.get("u~d").is_none());
    }

    #[tokio::test]
    async fn chat_reply_is_finished_without_its_client() {
        let dir = tempfile::tempdir().unwrap();
        let (engine, jobs) = (engine(dir.path()), Jobs::default());
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let job = jobs.start(Kind::Chat, engine.clone(), "u~c", "Привіт".into(), Some("key".into()), move |_| {
            kerno::progress::emit(|| json!({"kind":"text", "text":"Пів"}));
            wait.recv().unwrap();
            anyhow::ensure!(!kerno::progress::cancelled(), "скасовано");
            Ok(json!({"reply":"Пів відповіді"}))
        }).unwrap();
        let mut body = job.clone().follow().into_body().into_data_stream();
        assert_eq!(next(&mut body).await["chat"], true);
        assert_eq!(next(&mut body).await["text"], "Пів");
        drop(body);

        // Телефон повернувся посеред відповіді: одразу видно все, що вже написано.
        let mut body = jobs.get("u~c").unwrap().follow().into_body().into_data_stream();
        next(&mut body).await;
        assert_eq!(next(&mut body).await["text"], "Пів");
        drop(body);
        go.send(()).unwrap();
        job.wait().await.unwrap();
        // Телефон повернувся, коли все вже готово.
        let view = jobs.get("u~c").unwrap().snapshot();
        assert_eq!((&view["state"], &view["request_id"], &view["result"]["reply"]), (&json!("done"), &json!("key"), &json!("Пів відповіді")));
    }

    #[tokio::test]
    async fn stopped_chat_reply_does_not_block_the_next_message() {
        let dir = tempfile::tempdir().unwrap();
        let (engine, jobs) = (engine(dir.path()), Jobs::default());
        let first = jobs.start(Kind::Chat, engine.clone(), "u~c", "1".into(), None, endless).unwrap();
        let reply = |_: &mut Engine| Ok(json!({"reply":"друга"}));
        assert!(jobs.start(Kind::Chat, engine.clone(), "u~c", "2".into(), None, reply).is_err());
        assert!(jobs.stop("u~c"));
        let second = jobs.start(Kind::Chat, engine.clone(), "u~c", "2".into(), None, reply).unwrap();
        assert_eq!(second.wait().await.unwrap()["reply"], "друга");
        assert_eq!(first.wait().await.unwrap_err(), STOPPED);
    }
}
