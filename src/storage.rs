//! Файли стану (пам'ять, задачі, незавершені завдання агента): обірваний запис не псує
//! попередню версію, а пошкоджений файл не зникає мовчки.

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{de::DeserializeOwned, Serialize};

/// Записує JSON у тимчасовий файл поруч, скидає його на диск і замінює ним `path`.
pub(crate) fn save_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let dir = path.parent().filter(|dir| !dir.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(serde_json::to_string_pretty(value)?.as_bytes())?;
    file.as_file().sync_all()?;
    file.persist(path).with_context(|| format!("не вдалося записати {}", path.display()))?;
    Ok(())
}

/// Читає JSON. Немає файлу — None. Пошкоджений файл перейменовується на `*.broken-<час>`,
/// щоб наступний запис його не затер.
pub(crate) fn load_json<T: DeserializeOwned>(path: &Path) -> Option<T> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!("не вдалося прочитати {}: {error}", path.display());
            }
            return None;
        }
    };
    match serde_json::from_slice(&bytes) {
        Ok(value) => Some(value),
        Err(error) => {
            let mut backup = path.as_os_str().to_owned();
            backup.push(format!(".broken-{}", crate::sessions::now_ms()));
            match std::fs::rename(path, &backup) {
                Ok(()) => tracing::warn!("{} пошкоджено ({error}); копію збережено як {}", path.display(), Path::new(&backup).display()),
                Err(rename) => tracing::warn!("{} пошкоджено ({error}); копію зберегти не вдалося: {rename}", path.display()),
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damaged_file_is_kept_aside() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state.json");
        assert_eq!(load_json::<Vec<u32>>(&path), None);
        save_json(&path, &vec![1u32, 2]).unwrap();
        assert_eq!(load_json::<Vec<u32>>(&path), Some(vec![1, 2]));
        std::fs::write(&path, "[1, ").unwrap();
        assert_eq!(load_json::<Vec<u32>>(&path), None);
        save_json(&path, &vec![3u32]).unwrap();
        let backup = std::fs::read_dir(dir.path()).unwrap().flatten()
            .find(|e| e.file_name().to_string_lossy().contains(".broken-")).unwrap();
        assert_eq!(std::fs::read_to_string(backup.path()).unwrap(), "[1, ");
        assert_eq!(load_json::<Vec<u32>>(&path), Some(vec![3]));
    }
}
