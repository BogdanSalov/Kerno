//! Випробування змін. До сервера без монітора не підійти, тож оновлення чи налаштування, з якими він не
//! запустився, має скасувати сам Kerno.
//!
//! Перед перезапуском старі файли лишаються в `data/trial/`, а `trial.json` каже, куди їх повернути. Запис стирається,
//! коли сервер почав приймати запити (для змін здалеку — коли адміністратор знову під'єднався). Якщо процес завершився
//! раніше, він або наступний запуск повертає старі файли.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Скільки чекати на адміністратора після зміни налаштувань здалеку.
pub const CONFIRM: Duration = Duration::from_secs(300);

#[derive(Debug, Serialize, Deserialize)]
struct Record {
    /// Що випробовуємо: «оновлення», «налаштування».
    what: String,
    /// (файл, його попередня копія); None — файлу не було.
    files: Vec<(PathBuf, Option<PathBuf>)>,
    /// Новий сервер уже запускали.
    started: bool,
    /// Зберегти зміни, лише коли адміністратор під'єднається знову.
    remote: bool,
}

/// Копії старих файлів, зроблені до зміни.
pub struct Saved(Record);

#[derive(Clone)]
pub struct Trial {
    dir: PathBuf,
}

/// Що робити далі після перевірки на старті.
#[derive(Debug, PartialEq)]
pub enum Start {
    Normal,
    /// Запускаємося зі змінами вперше.
    Trying { remote: bool },
    /// Старі файли повернуто, процес треба запустити заново.
    RolledBack,
}

impl Trial {
    pub fn new(data: &Path) -> Self {
        Self { dir: data.join("trial") }
    }

    fn record(&self) -> PathBuf {
        self.dir.join("trial.json")
    }

    fn message_file(&self) -> PathBuf {
        self.dir.join("message")
    }

    fn write(&self, record: &Record) -> Result<()> {
        write_file(&self.record(), &serde_json::to_vec_pretty(record)?)
    }

    fn read(&self) -> Option<Record> {
        serde_json::from_slice(&std::fs::read(self.record()).ok()?).ok()
    }

    /// Копіює файли, доки вони ще старі.
    pub fn save(&self, what: &str, files: &[PathBuf], remote: bool) -> Result<Saved> {
        std::fs::create_dir_all(&self.dir)?;
        let mut saved = Vec::new();
        for (i, file) in files.iter().enumerate() {
            let copy = self.dir.join(format!("old-{i}"));
            let _ = std::fs::remove_file(&copy);
            saved.push((file.clone(), if file.exists() {
                std::fs::copy(file, &copy).with_context(|| format!("не вдалося зберегти копію {}", file.display()))?;
                Some(copy)
            } else {
                None
            }));
        }
        Ok(Saved(Record { what: what.into(), files: saved, started: false, remote }))
    }

    /// Файли змінено: наступний запуск — випробування.
    pub fn begin(&self, saved: Saved) -> Result<()> {
        let _ = std::fs::remove_file(self.message_file());
        self.write(&saved.0)
    }

    /// Викликати на самому початку запуску.
    pub fn start(&self) -> Result<Start> {
        let Some(mut record) = self.read() else { return Ok(Start::Normal) };
        if record.started {
            self.roll_back("Kerno з ними не запустився")?;
            return Ok(Start::RolledBack);
        }
        record.started = true;
        self.write(&record)?;
        Ok(Start::Trying { remote: record.remote })
    }

    #[cfg(test)]
    fn pending(&self) -> bool {
        self.record().exists()
    }

    /// Зміни працюють.
    pub fn confirm(&self) {
        if std::fs::remove_file(self.record()).is_ok() {
            tracing::info!("зміни перевірено: сервер працює");
        }
    }

    /// Повертає старі файли. false — випробування не було.
    pub fn roll_back(&self, reason: &str) -> Result<bool> {
        let Some(record) = self.read() else { return Ok(false) };
        for (file, copy) in &record.files {
            match copy {
                Some(copy) => replace(copy, file)?,
                None => {
                    let _ = std::fs::remove_file(file);
                }
            }
        }
        let message = format!("Скасовано {}: {reason}. Повернуто попередній стан.", record.what);
        tracing::warn!("{message}");
        let _ = std::fs::write(self.message_file(), &message);
        std::fs::remove_file(self.record())?;
        Ok(true)
    }

    /// Чому останні зміни скасовано; зникає після наступних змін.
    pub fn message(&self) -> Option<String> {
        std::fs::read_to_string(self.message_file()).ok()
    }

    pub fn forget_message(&self) {
        let _ = std::fs::remove_file(self.message_file());
    }
}

/// Заміна через перейменування: програму, яка виконується, перезаписати не можна.
fn replace(from: &Path, to: &Path) -> Result<()> {
    let dir = to.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let temp = tempfile::NamedTempFile::new_in(dir)?.into_temp_path();
    std::fs::copy(from, &temp)?;
    temp.persist(to).with_context(|| format!("не вдалося повернути {}", to.display()))?;
    Ok(())
}

/// Записує файл цілком або не змінює його; права наявного файлу зберігаються.
pub fn write_file(path: &Path, content: &[u8]) -> Result<()> {
    use std::io::Write;
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(content)?;
    if let Ok(meta) = std::fs::metadata(path) {
        temp.as_file().set_permissions(meta.permissions())?;
    }
    temp.as_file().sync_all()?;
    temp.persist(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (tempfile::TempDir, Trial, PathBuf, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("kerno.toml"), dir.path().join("new"));
        std::fs::write(&a, "old").unwrap();
        let trial = Trial::new(&dir.path().join("data"));
        (dir, trial, a, b)
    }

    #[test]
    fn failed_change_is_undone_on_the_next_start() {
        let (_dir, trial, a, b) = setup();
        assert_eq!(trial.start().unwrap(), Start::Normal);
        let saved = trial.save("налаштування", &[a.clone(), b.clone()], true).unwrap();
        std::fs::write(&a, "bad").unwrap();
        std::fs::write(&b, "bad").unwrap();
        assert!(!trial.pending(), "до begin зміни ще не випробовуються");
        trial.begin(saved).unwrap();
        assert_eq!(trial.start().unwrap(), Start::Trying { remote: true });
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "bad");
        // Процес зник, не підтвердивши змін.
        assert_eq!(trial.start().unwrap(), Start::RolledBack);
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "old");
        assert!(!b.exists());
        assert!(trial.message().unwrap().contains("налаштування"));
        assert_eq!(trial.start().unwrap(), Start::Normal);
    }

    #[test]
    fn confirmed_change_stays() {
        let (_dir, trial, a, _) = setup();
        let saved = trial.save("оновлення", std::slice::from_ref(&a), false).unwrap();
        std::fs::write(&a, "good").unwrap();
        trial.begin(saved).unwrap();
        trial.start().unwrap();
        trial.confirm();
        assert_eq!(trial.start().unwrap(), Start::Normal);
        assert!(!trial.roll_back("").unwrap());
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "good");
        assert!(trial.message().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn rolled_back_program_stays_executable() {
        use std::os::unix::fs::PermissionsExt;
        let (_dir, trial, a, _) = setup();
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o755)).unwrap();
        let saved = trial.save("оновлення", std::slice::from_ref(&a), false).unwrap();
        std::fs::remove_file(&a).unwrap();
        std::fs::write(&a, "new").unwrap();
        trial.begin(saved).unwrap();
        assert!(trial.roll_back("збій").unwrap());
        assert_eq!(std::fs::metadata(&a).unwrap().permissions().mode() & 0o777, 0o755);
    }
}
