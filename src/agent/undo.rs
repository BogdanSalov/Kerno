//! Відкат правок агента. Перед кожним записом файлу його попередній і новий вміст потрапляють у
//! журнал `<тека агента>/<користувач>/undo/<завдання>.json`, тож відкат працює і після відповіді,
//! і після перезапуску сервера.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

use crate::storage;

/// Скільки останніх завдань користувача можна відкотити.
const KEEP: usize = 20;

/// Запис файлу разом із журналом і відкат не мають перетинатися.
static FILES: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    FILES.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Bytes(Vec<u8>),
}

impl From<Vec<u8>> for Content {
    fn from(bytes: Vec<u8>) -> Self {
        String::from_utf8(bytes).map_or_else(|e| Self::Bytes(e.into_bytes()), Self::Text)
    }
}

impl Content {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Text(text) => text.as_bytes(),
            Self::Bytes(bytes) => bytes,
        }
    }
}

/// None у `before` — файлу не було, у `after` — агент його видалив.
#[derive(Debug, Serialize, Deserialize)]
struct Change {
    root: PathBuf,
    path: PathBuf,
    before: Option<Content>,
    after: Option<Content>,
    /// Теки, яких не було до запису.
    made_dirs: Vec<PathBuf>,
}

#[derive(Default, Serialize, Deserialize)]
struct Log {
    undone: bool,
    changes: Vec<Change>,
}

/// Журнал одного завдання.
#[derive(Clone, Debug)]
pub struct Journal {
    file: PathBuf,
}

impl Journal {
    pub(crate) fn new(user_dir: &Path, run_id: &str) -> Self {
        Self { file: user_dir.join("undo").join(format!("{run_id}.json")) }
    }

    /// Журнал за id від клієнта: приймає лише завдання цього чату.
    pub(crate) fn of_chat(user_dir: &Path, chat_key: &str, run_id: &str) -> Result<Self> {
        let own = run_id.strip_suffix(chat_key).and_then(|rest| rest.strip_suffix('-'))
            .is_some_and(|ms| !ms.is_empty() && ms.bytes().all(|b| b.is_ascii_digit()));
        ensure!(own, "це завдання не з цього чату");
        Ok(Self::new(user_dir, run_id))
    }

    fn load(&self) -> Log {
        storage::load_json(&self.file).unwrap_or_default()
    }

    pub(crate) fn undone(&self) -> bool {
        self.load().undone
    }

    /// Змінені файли, які ще можна повернути (шляхи відносно проєкту).
    pub(crate) fn files(&self) -> Vec<String> {
        let log = self.load();
        if log.undone { vec![] } else { log.names() }
    }

    /// Записує зміни в журнал і лише тоді виконує `write`. Без журналу файл не змінюється.
    pub(super) fn write<T>(
        journal: Option<&Self>,
        root: &Path,
        files: &[(&Path, Option<&[u8]>)],
        write: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let Some(journal) = journal else { return write() };
        let _guard = lock();
        let mut log = journal.load();
        ensure!(!log.undone, "зміни цього завдання скасовано; нових правок воно не робить");
        let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        for (path, after) in files {
            let made_dirs: Vec<PathBuf> = path.ancestors().skip(1).take_while(|d| !d.exists()).map(Path::to_path_buf).collect();
            // Посилання всередині проєкту розкриваємо: відкат працює лише зі звичайними файлами.
            let path = match path.canonicalize() {
                Ok(real) => real,
                Err(_) => {
                    let base = path.ancestors().skip(1).find(|d| d.exists()).context("неправильний шлях")?;
                    base.canonicalize()?.join(path.strip_prefix(base)?)
                }
            };
            let before = read(&path)?.map(Content::from);
            let after = after.map(|bytes| Content::from(bytes.to_vec()));
            if before != after {
                log.changes.push(Change { root: root.clone(), path, before, after, made_dirs });
            }
        }
        storage::save_json(&journal.file, &log).context("не вдалося зберегти копію для відкату, тому файл не змінено")?;
        if log.changes.len() <= files.len() {
            journal.prune();
        }
        write()
    }

    fn prune(&self) {
        let Some(entries) = self.file.parent().and_then(|dir| std::fs::read_dir(dir).ok()) else { return };
        // Ім'я починається з часу в мілісекундах, тож порядок імен збігається з порядком завдань.
        let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
        files.sort();
        for old in files.iter().rev().skip(KEEP) {
            let _ = std::fs::remove_file(old);
        }
    }

    /// Повертає всі файли до стану перед завданням. Якщо хоч один файл відтоді змінив хтось інший,
    /// не змінює нічого.
    pub(crate) fn undo(&self) -> Result<Vec<String>> {
        let _guard = lock();
        let mut log = self.load();
        ensure!(!log.undone, "зміни цього завдання вже скасовано");
        ensure!(!log.changes.is_empty(), "немає змін, які можна скасувати (зберігаються {KEEP} останніх завдань)");
        let (mut restore, mut conflicts): (Vec<(&Change, Option<&Content>)>, Vec<String>) = Default::default();
        for (i, first) in log.changes.iter().enumerate() {
            if log.changes[..i].iter().any(|c| c.path == first.path) {
                continue;
            }
            match plan(&log.changes, first) {
                Ok(Some(target)) => restore.push((first, target)),
                Ok(None) => {}
                Err(error) => conflicts.push(format!("{}: {error:#}", first.name())),
            }
        }
        if !conflicts.is_empty() {
            bail!("Нічого не скасовано, щоб не затерти пізніші зміни.\n{}", conflicts.join("\n"));
        }
        for (change, target) in restore {
            change.restore(target).with_context(|| format!("не вдалося повернути {}", change.name()))?;
        }
        let mut dirs: Vec<&PathBuf> = log.changes.iter().flat_map(|c| &c.made_dirs).collect();
        dirs.sort_by_key(|d| std::cmp::Reverse(d.components().count()));
        for dir in dirs {
            // Непорожню теку система не видалить.
            let _ = std::fs::remove_dir(dir);
        }
        let names = log.names();
        log.undone = true;
        // Вміст файлів після відкату більше не потрібен.
        log.changes.clear();
        storage::save_json(&self.file, &log)?;
        Ok(names)
    }
}

impl Log {
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for change in &self.changes {
            let name = change.name();
            if !names.contains(&name) {
                names.push(name);
            }
        }
        names
    }
}

fn read(path: &Path) -> Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Який вміст повернути файлу. Ok(None) — він уже такий, як до завдання.
fn plan<'a>(changes: &'a [Change], first: &'a Change) -> Result<Option<Option<&'a Content>>> {
    super::code::ensure_plain(&first.root, &first.path)?;
    let now = read(&first.path)?.map(Content::from);
    if now == first.before {
        return Ok(None);
    }
    let mut state = now.as_ref();
    for change in changes.iter().rev().filter(|c| c.path == first.path) {
        if state == change.after.as_ref() {
            state = change.before.as_ref();
        } else {
            // Запис міг не відбутися після запису в журнал: тоді файл лишився, як був.
            ensure!(state == change.before.as_ref(), "файл змінено після роботи агента");
        }
    }
    Ok(Some(first.before.as_ref()))
}

impl Change {
    fn name(&self) -> String {
        self.path.strip_prefix(&self.root).unwrap_or(&self.path).to_string_lossy().replace('\\', "/")
    }

    fn restore(&self, target: Option<&Content>) -> Result<()> {
        use std::io::Write;
        let Some(content) = target else { return Ok(std::fs::remove_file(&self.path)?) };
        let parent = self.path.parent().context("відсутня батьківська тека")?;
        std::fs::create_dir_all(parent)?;
        let mut temp = tempfile::NamedTempFile::new_in(parent)?;
        temp.write_all(content.bytes())?;
        if let Ok(meta) = std::fs::metadata(&self.path) {
            temp.as_file().set_permissions(meta.permissions())?;
        }
        temp.persist(&self.path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        dir: tempfile::TempDir,
        root: PathBuf,
        journal: Journal,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("project");
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("a.txt"), "0").unwrap();
        let journal = Journal::new(&dir.path().join("agent"), "1-u");
        Fixture { root: root.canonicalize().unwrap(), dir, journal }
    }

    impl Fixture {
        fn edit(&self, name: &str, text: Option<&str>) {
            let path = self.root.join(name);
            Journal::write(Some(&self.journal), &self.root, &[(&path, text.map(str::as_bytes))], || {
                match text {
                    Some(text) => {
                        std::fs::create_dir_all(path.parent().unwrap())?;
                        std::fs::write(&path, text)?;
                    }
                    None => std::fs::remove_file(&path)?,
                }
                Ok(())
            }).unwrap();
        }

        fn text(&self, name: &str) -> Option<String> {
            std::fs::read_to_string(self.root.join(name)).ok()
        }
    }

    #[test]
    fn restores_edited_created_and_deleted_files() {
        let f = fixture();
        std::fs::write(f.root.join("b.bin"), [0xff, 0x00]).unwrap();
        f.edit("a.txt", Some("1"));
        f.edit("a.txt", Some("2"));
        f.edit("new/deep/c.txt", Some("c"));
        f.edit("b.bin", None);
        assert_eq!(f.journal.files(), ["a.txt", "new/deep/c.txt", "b.bin"]);
        // Перезапуск сервера: журнал читається з диска.
        let journal = Journal::of_chat(&f.dir.path().join("agent"), "u", "1-u").unwrap();
        assert_eq!(journal.undo().unwrap().len(), 3);
        assert_eq!(f.text("a.txt").as_deref(), Some("0"));
        assert!(!f.root.join("new").exists());
        assert_eq!(std::fs::read(f.root.join("b.bin")).unwrap(), [0xff, 0x00]);
        assert!(journal.undone() && journal.files().is_empty() && journal.undo().is_err());
        assert!(Journal::write(Some(&journal), &f.root, &[], || Ok(())).is_err(), "скасоване завдання більше не пише");
    }

    #[test]
    fn later_changes_by_the_user_are_never_overwritten() {
        let f = fixture();
        f.edit("a.txt", Some("1"));
        f.edit("c.txt", Some("c"));
        std::fs::write(f.root.join("a.txt"), "mine").unwrap();
        let error = f.journal.undo().unwrap_err().to_string();
        assert!(error.contains("a.txt") && !error.contains("c.txt"), "{error}");
        assert_eq!((f.text("a.txt").as_deref(), f.text("c.txt").as_deref()), (Some("mine"), Some("c")));
        std::fs::write(f.root.join("a.txt"), "1").unwrap();
        f.journal.undo().unwrap();
        assert_eq!((f.text("a.txt").as_deref(), f.text("c.txt")), (Some("0"), None));
    }

    #[test]
    fn interrupted_write_does_not_block_undo() {
        let f = fixture();
        f.edit("a.txt", Some("1"));
        let path = f.root.join("a.txt");
        let failed: Result<()> = Journal::write(Some(&f.journal), &f.root, &[(&path, Some(b"2"))], || bail!("disk"));
        assert!(failed.is_err());
        f.journal.undo().unwrap();
        assert_eq!(f.text("a.txt").as_deref(), Some("0"));
    }

    #[test]
    fn foreign_run_ids_are_rejected() {
        let dir = Path::new("/tmp/agent");
        assert!(Journal::of_chat(dir, "u~c", "17-u~c").is_ok());
        for id in ["17-u~d", "../x-u~c", "-u~c", "u~c", "17-x-u~c"] {
            assert!(Journal::of_chat(dir, "u~c", id).is_err(), "{id}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_file_replaced_by_a_link_is_left_alone() {
        let f = fixture();
        f.edit("a.txt", Some("1"));
        let outside = f.dir.path().join("outside.txt");
        std::fs::write(&outside, "1").unwrap();
        std::fs::remove_file(f.root.join("a.txt")).unwrap();
        std::os::unix::fs::symlink(&outside, f.root.join("a.txt")).unwrap();
        assert!(f.journal.undo().is_err());
        assert_eq!(std::fs::read_to_string(outside).unwrap(), "1");
    }
}
