//! Резервна копія: пам'ять про користувачів, журнал діалогів, адаптери LoRA, задачі й документи агента, kerno.toml.
//! Моделі, проєкти, коди доступу й ключі пристроїв не входять. Відновлення застосовується на старті, доки рушій
//! не відкрив ці файли.

use std::fs::File;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use zip::write::SimpleFileOptions;

const SETTINGS: &str = "kerno.toml";
/// За цим файлом відновлення впізнає копію Kerno.
const MARK: &str = "kerno-backup.json";

/// Що копіювати: назва в архіві й тека на диску.
#[derive(Clone)]
pub struct Places {
    pub dirs: Vec<(&'static str, PathBuf)>,
    pub settings: PathBuf,
    /// Архів, який чекає на перезапуск.
    pub pending: PathBuf,
}

/// Пише архів у тимчасовий файл без імені: він зникне сам, коли його віддадуть.
pub fn create(places: &Places) -> Result<File> {
    let mut zip = zip::ZipWriter::new(tempfile::tempfile()?);
    let options = SimpleFileOptions::default().large_file(true);
    zip.start_file(MARK, options)?;
    serde_json::to_writer(&mut zip, &serde_json::json!({ "version": 1, "created": super::now() }))?;
    if let Ok(mut file) = File::open(&places.settings) {
        zip.start_file(SETTINGS, options)?;
        std::io::copy(&mut file, &mut zip)?;
    }
    for (name, dir) in &places.dirs {
        add(&mut zip, dir, name, options)?;
    }
    let mut file = zip.finish()?;
    file.rewind()?;
    Ok(file)
}

fn add(zip: &mut zip::ZipWriter<File>, dir: &Path, name: &str, options: SimpleFileOptions) -> Result<()> {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        // Посилання можуть вести за межі даних Kerno.
        let Ok(kind) = entry.file_type() else { continue };
        let Some(name) = entry.file_name().to_str().map(|n| format!("{name}/{n}")) else { continue };
        if kind.is_dir() {
            add(zip, &entry.path(), &name, options)?;
        } else if kind.is_file() {
            // Сервер працює, тож тимчасовий файл міг уже зникнути.
            let Ok(mut file) = File::open(entry.path()) else { continue };
            zip.start_file(name, options)?;
            std::io::copy(&mut file, zip)?;
        }
    }
    Ok(())
}

fn open(file: File, places: &Places) -> Result<zip::ZipArchive<File>> {
    let mut zip = zip::ZipArchive::new(file).context("це не zip-архів")?;
    anyhow::ensure!(zip.index_for_name(MARK).is_some(), "це не резервна копія Kerno");
    for i in 0..zip.len() {
        let entry = zip.by_index(i)?;
        let path = entry.enclosed_name().context("в архіві є небезпечний шлях")?;
        let top = path.iter().next().and_then(|p| p.to_str()).unwrap_or_default();
        anyhow::ensure!(
            path == Path::new(MARK) || path == Path::new(SETTINGS) || places.dirs.iter().any(|(name, _)| *name == top),
            "в архіві є зайвий файл {}", path.display()
        );
    }
    Ok(zip)
}

/// Перевіряє архів і лишає його до перезапуску.
pub fn accept(temp: tempfile::NamedTempFile, places: &Places) -> Result<()> {
    let mut zip = open(temp.reopen()?, places)?;
    for i in 0..zip.len() {
        // Читання до кінця перевіряє контрольну суму.
        std::io::copy(&mut zip.by_index(i)?, &mut std::io::sink()).context("архів пошкоджено")?;
    }
    temp.persist(&places.pending)?;
    Ok(())
}

/// Застосовує архів, який чекає. Повертає теку з даними, що були до відновлення.
/// `kerno.toml` не відновлюється: на іншому комп'ютері інші моделі й шляхи.
pub fn restore(places: &Places) -> Result<Option<PathBuf>> {
    let Ok(file) = File::open(&places.pending) else { return Ok(None) };
    let data = places.pending.parent().unwrap_or(Path::new("."));
    // Спершу розпаковуємо поруч: нестача місця на диску не має лишити половину даних.
    let result = open(file, places).and_then(|zip| unpack(zip, places));
    let fresh = match result {
        Ok(fresh) => fresh,
        Err(error) => {
            let _ = std::fs::remove_file(&places.pending);
            return Err(error);
        }
    };
    let old = data.join(format!("before-restore-{}", chrono::Local::now().format("%Y%m%d-%H%M%S")));
    std::fs::create_dir_all(&old)?;
    let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut swap = || -> Result<()> {
        for ((name, dir), new) in places.dirs.iter().zip(&fresh) {
            if dir.exists() {
                std::fs::rename(dir, old.join(name))?;
                moved.push((old.join(name), dir.clone()));
            }
            std::fs::rename(new, dir).with_context(|| format!("не вдалося замінити {}", dir.display()))?;
        }
        Ok(())
    };
    let swapped = swap();
    let _ = std::fs::remove_file(&places.pending);
    if let Err(error) = swapped {
        for (from, to) in moved {
            let _ = std::fs::remove_dir_all(&to);
            let _ = std::fs::rename(from, to);
        }
        return Err(error);
    }
    Ok(Some(old))
}

/// Розпаковує кожну теку поруч із її місцем, щоб потім лише перейменувати.
fn unpack(mut zip: zip::ZipArchive<File>, places: &Places) -> Result<Vec<PathBuf>> {
    let fresh: Vec<PathBuf> = places.dirs.iter().map(|(_, dir)| {
        let mut name = dir.as_os_str().to_owned();
        name.push(".restore");
        PathBuf::from(name)
    }).collect();
    let mut run = || -> Result<()> {
        for dir in &fresh {
            let _ = std::fs::remove_dir_all(dir);
            std::fs::create_dir_all(dir)?;
        }
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i)?;
            let path = entry.enclosed_name().context("небезпечний шлях")?;
            let Some(at) = places.dirs.iter().position(|(name, _)| path.starts_with(name)) else { continue };
            let target = fresh[at].join(path.strip_prefix(places.dirs[at].0)?);
            if entry.is_dir() {
                std::fs::create_dir_all(&target)?;
                continue;
            }
            std::fs::create_dir_all(target.parent().context("шлях")?)?;
            let mut out = File::create(&target)?;
            let mut limited = Read::by_ref(&mut entry);
            std::io::copy(&mut limited, &mut out)?;
        }
        Ok(())
    };
    let result = run();
    if let Err(error) = result {
        for dir in &fresh {
            let _ = std::fs::remove_dir_all(dir);
        }
        return Err(error);
    }
    Ok(fresh)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn places(root: &Path) -> Places {
        Places {
            dirs: vec![("memory", root.join("memory")), ("agent", root.join("agent"))],
            settings: root.join("kerno.toml"),
            pending: root.join("restore.zip"),
        }
    }

    fn put(path: PathBuf, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn upload(root: &Path, mut file: File) -> tempfile::NamedTempFile {
        let mut temp = tempfile::NamedTempFile::new_in(root).unwrap();
        std::io::copy(&mut file, &mut temp).unwrap();
        temp
    }

    #[test]
    fn copy_moves_data_to_another_server() {
        let (from, to) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        put(from.path().join("memory/u.json"), "пам'ять");
        put(from.path().join("agent/u/docs/a.txt"), "документ");
        put(from.path().join("kerno.toml"), "old = 1");
        put(from.path().join("access-code"), "SECRET");
        put(to.path().join("memory/other.json"), "було");
        put(to.path().join("kerno.toml"), "new = 1");
        let places = places(to.path());

        let file = create(&self::places(from.path())).unwrap();
        let names: Vec<String> = zip::ZipArchive::new(file.try_clone().unwrap()).unwrap().file_names().map(|n| n.unwrap().into_owned()).collect();
        assert!(names.contains(&"kerno.toml".into()) && !names.iter().any(|n| n.contains("access-code")), "{names:?}");

        assert!(restore(&places).unwrap().is_none());
        let mut file = file;
        file.rewind().unwrap();
        accept(upload(to.path(), file), &places).unwrap();
        let old = restore(&places).unwrap().unwrap();
        let read = |p: PathBuf| std::fs::read_to_string(p).unwrap();
        assert_eq!(read(to.path().join("memory/u.json")), "пам'ять");
        assert_eq!(read(to.path().join("agent/u/docs/a.txt")), "документ");
        assert!(!to.path().join("memory/other.json").exists());
        assert_eq!(read(old.join("memory/other.json")), "було");
        assert_eq!(read(to.path().join("kerno.toml")), "new = 1");
        assert!(restore(&places).unwrap().is_none(), "архів застосовується один раз");
    }

    #[test]
    fn foreign_archives_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let places = places(dir.path());
        let archive = |names: &[&str]| {
            use std::io::Write;
            let mut zip = zip::ZipWriter::new(tempfile::tempfile().unwrap());
            for name in names {
                zip.start_file(*name, SimpleFileOptions::default()).unwrap();
                zip.write_all(b"x").unwrap();
            }
            let mut file = zip.finish().unwrap();
            file.rewind().unwrap();
            upload(dir.path(), file)
        };
        let error = |names| accept(archive(names), &places).unwrap_err().to_string();
        assert!(error(&["memory/a"]).contains("не резервна"));
        assert!(error(&[MARK, "../x"]).contains("шлях"));
        assert!(error(&[MARK, "other/x"]).contains("зайвий"));
        put(dir.path().join("text"), "не архів");
        assert!(accept(upload(dir.path(), File::open(dir.path().join("text")).unwrap()), &places).is_err());
        assert!(!places.pending.exists());
    }
}
