//! Пристрої, які ввійшли за кодом доступу. Кожен має власний ключ, тож один загублений телефон
//! можна відключити, не змінюючи код для решти. У файлі лежать лише хеші ключів.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::access::{random, save};

/// 32 символи з 31 можливого — близько 158 біт, тож підбирати ключ марно й достатньо звичайного хешу.
pub const KEY_LEN: usize = 32;
const MAX_NAME: usize = 60;
/// Як часто (с) записувати на диск, що пристрій був на зв'язку.
const SEEN_STEP: i64 = 600;

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Device {
    id: String,
    name: String,
    hash: String,
    /// Може керувати сервером та іншими пристроями.
    #[serde(default)]
    admin: bool,
    /// Час Unix, с.
    created: i64,
    seen: i64,
}

#[derive(Default)]
pub struct Devices {
    /// Без файлу (у тестах) список живе лише в пам'яті.
    file: Option<PathBuf>,
    list: Mutex<Vec<Device>>,
}

impl Devices {
    /// `reset` відключає всі пристрої.
    pub fn load(file: &Path, reset: bool) -> Result<Self> {
        let list = match std::fs::read(file) {
            Ok(_) if reset => Vec::new(),
            Ok(raw) => serde_json::from_slice(&raw).with_context(|| format!("{} пошкоджено; видаліть файл, щоб підключити пристрої заново", file.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e).with_context(|| format!("не вдалося прочитати {}", file.display())),
        };
        let devices = Self { file: Some(file.to_path_buf()), list: Mutex::new(list) };
        if reset && file.exists() {
            devices.store(&[])?;
        }
        Ok(devices)
    }

    fn store(&self, list: &[Device]) -> Result<()> {
        let Some(file) = &self.file else { return Ok(()) };
        save(file, &serde_json::to_string_pretty(list)?).with_context(|| format!("не вдалося зберегти {}", file.display()))
    }

    /// Застосовує зміну, лише якщо її вдалося записати на диск.
    fn change<T>(&self, edit: impl FnOnce(&mut Vec<Device>) -> T) -> Result<T> {
        let mut list = self.list.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = list.clone();
        let out = edit(&mut next);
        self.store(&next)?;
        *list = next;
        Ok(out)
    }

    /// Новий пристрій; повертає його ключ, який більше ніде не показується.
    pub fn add(&self, name: &str) -> Result<String> {
        let name: String = name.chars().filter(|c| !c.is_control()).take(MAX_NAME).collect();
        let name = if name.trim().is_empty() { "Пристрій".to_string() } else { name.trim().to_string() };
        let (key, now) = (random(KEY_LEN), chrono::Utc::now().timestamp());
        let device = Device { id: random(8), name, hash: hash(&key), admin: false, created: now, seen: now };
        self.change(|list| list.push(device))?;
        Ok(key)
    }

    /// `id` пристрою з таким ключем і чи він адміністратор.
    pub fn find(&self, key: &str) -> Option<(String, bool)> {
        if key.len() != KEY_LEN {
            return None;
        }
        let (hash, now) = (hash(key), chrono::Utc::now().timestamp());
        let mut list = self.list.lock().unwrap_or_else(|e| e.into_inner());
        let device = list.iter_mut().find(|d| d.hash == hash)?;
        let found = (device.id.clone(), device.admin);
        if now - device.seen >= SEEN_STEP {
            device.seen = now;
            if let Err(e) = self.store(&list) {
                tracing::warn!("{e:#}");
            }
        }
        Some(found)
    }

    pub fn list(&self) -> Vec<serde_json::Value> {
        let list = self.list.lock().unwrap_or_else(|e| e.into_inner());
        list.iter().map(|d| serde_json::json!({ "id": d.id, "name": d.name, "admin": d.admin, "created": d.created, "seen": d.seen })).collect()
    }

    /// `false`, якщо такого пристрою немає.
    pub fn set_admin(&self, id: &str, admin: bool) -> Result<bool> {
        self.change(|list| list.iter_mut().find(|d| d.id == id).map(|d| d.admin = admin).is_some())
    }

    pub fn remove(&self, id: &str) -> Result<bool> {
        self.change(|list| {
            let before = list.len();
            list.retain(|d| d.id != id);
            list.len() < before
        })
    }
}

fn hash(key: &str) -> String {
    Sha256::digest(key.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn devices_survive_restart_until_revoked() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("data/devices.json");
        let devices = Devices::load(&file, false).unwrap();
        let (phone, laptop) = (devices.add("Мій\nтелефон").unwrap(), devices.add("  ").unwrap());
        assert_eq!(phone.len(), KEY_LEN);
        assert!(!std::fs::read_to_string(&file).unwrap().contains(&phone));

        let devices = Devices::load(&file, false).unwrap();
        let (id, admin) = devices.find(&phone).unwrap();
        assert!(!admin && devices.set_admin(&id, true).unwrap() && !devices.set_admin("?", true).unwrap());
        assert_eq!(Devices::load(&file, false).unwrap().find(&phone), Some((id.clone(), true)));
        assert!(devices.remove(&id).unwrap() && !devices.remove(&id).unwrap());
        assert_eq!(devices.find(&phone), None);
        assert_eq!(devices.list()[0]["name"], "Пристрій");
        assert!(Devices::load(&file, false).unwrap().find(&laptop).is_some());

        assert!(Devices::load(&file, true).unwrap().list().is_empty());
        assert_eq!(Devices::load(&file, false).unwrap().find(&laptop), None);
        std::fs::write(&file, "{").unwrap();
        assert!(Devices::load(&file, false).is_err());
    }
}
