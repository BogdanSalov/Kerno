//! Незавершене завдання агента на диску: `<тека агента>/<користувач>/runs/<чат>.json`.
//! Файл оновлюється після кожного кроку, тож завдання переживає ліміт, «Стоп» і перезапуск.

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{AgentReply, AgentRun, AgentStatus};
use crate::storage;

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct SavedRun {
    pub model: String,
    /// Проєкт коду, з яким завдання почалося.
    pub workspace: Option<PathBuf>,
    pub status: AgentStatus,
    pub run: AgentRun,
    /// Повні аргументи файлових кроків (в API вони приховані, але потрібні проти повторних записів).
    #[serde(default)]
    file_args: Vec<Option<Value>>,
}

impl SavedRun {
    pub fn new(run: &AgentRun, model: &str, workspace: Option<PathBuf>, status: AgentStatus) -> Self {
        Self {
            model: model.to_owned(),
            workspace,
            status,
            run: run.clone(),
            file_args: run.steps.iter().map(|s| s.file_args.clone()).collect(),
        }
    }

    /// `key` — ключ сесії після `sanitize_user`: лише літери, цифри, `-`, `_`, `~`.
    pub fn path(user_dir: &Path, key: &str) -> PathBuf {
        user_dir.join("runs").join(format!("{key}.json"))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        storage::save_json(path, self)
    }

    pub fn load(path: &Path) -> Option<Self> {
        let mut saved: Self = storage::load_json(path)?;
        for (step, args) in saved.run.steps.iter_mut().zip(std::mem::take(&mut saved.file_args)) {
            step.file_args = args;
        }
        Some(saved)
    }

    pub fn remove(path: &Path) {
        if let Err(error) = std::fs::remove_file(path) {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!("не вдалося видалити {}: {error}", path.display());
            }
        }
    }

    /// Відповідь для чату, який знову відкрили після перезапуску сервера.
    pub fn reply(&self) -> AgentReply {
        let run = &self.run;
        AgentReply {
            profile: run.profile,
            helper: run.profile.label(),
            run_id: run.id.clone(),
            turn_id: None,
            status: self.status,
            answer: run.report(self.status),
            steps: run.steps.clone(),
            pending: run.pending_action(),
            resumable: run.resumable(self.status),
            reminders: vec![],
            generated_tokens: run.tokens,
            generation_millis: run.generation_time.as_millis(),
            tokens_per_second: crate::progress::speed(run.tokens, run.generation_time),
            millis: run.active_time.as_millis(),
            model: Some(self.model.clone()),
            web: run.web.clone(),
            verification: run.verification.clone(),
            changed_files: vec![],
        }
    }
}
