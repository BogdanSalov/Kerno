//! Журнал діалогів для онлайн-донавчання: кожна репліка з оцінкою користувача
//! (👍/👎) і, за бажання, виправленою відповіддю.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Turn {
    pub id: String,
    /// Час у мілісекундах від епохи Unix.
    pub ts: u64,
    pub user: String,
    pub assistant: String,
    /// Факти пам'яті, які модель бачила під час відповіді.
    #[serde(default)]
    pub memory: Vec<String>,
    /// 1 — 👍, -1 — 👎.
    #[serde(default)]
    pub rating: Option<i8>,
    /// Виправлена користувачем відповідь.
    #[serde(default)]
    pub correction: Option<String>,
    /// Модель, яка відповідала (для донавчання адаптера саме цієї моделі).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Clone)]
pub struct SessionLog {
    pub dir: PathBuf,
}

impl SessionLog {
    fn file(&self, user: &str) -> PathBuf {
        self.dir.join(format!("{user}.jsonl"))
    }

    /// Записує нову репліку без оцінки й повертає її id: час і `suffix`.
    pub(crate) fn record(
        &self,
        user: &str,
        suffix: impl std::fmt::Display,
        message: &str,
        reply: &str,
        memory: Vec<String>,
        model: Option<&str>,
    ) -> Result<String> {
        let ts = now_ms();
        let id = format!("{ts}-{suffix}");
        self.append(
            user,
            &Turn {
                id: id.clone(),
                ts,
                user: message.into(),
                assistant: reply.into(),
                memory,
                rating: None,
                correction: None,
                model: model.map(String::from),
            },
        )?;
        Ok(id)
    }

    pub fn append(&self, user: &str, turn: &Turn) -> Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.file(user))?;
        writeln!(f, "{}", serde_json::to_string(turn)?)?;
        Ok(())
    }

    pub fn load(&self, user: &str) -> Vec<Turn> {
        std::fs::read_to_string(self.file(user))
            .map(|s| {
                s.lines()
                    .filter_map(|l| serde_json::from_str(l).ok())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Ставить оцінку й виправлення репліці. Повертає false, якщо репліку не знайдено.
    pub fn feedback(
        &self,
        user: &str,
        id: &str,
        rating: Option<i8>,
        correction: Option<String>,
    ) -> Result<bool> {
        let mut turns = self.load(user);
        let Some(t) = turns.iter_mut().find(|t| t.id == id) else {
            return Ok(false);
        };
        if rating.is_some() {
            t.rating = rating;
        }
        if let Some(c) = correction.filter(|c| !c.trim().is_empty()) {
            t.correction = Some(c);
        }
        let body: String = turns
            .iter()
            .map(|t| serde_json::to_string(t).unwrap() + "\n")
            .collect();
        let tmp = self.file(user).with_extension("jsonl.tmp");
        std::fs::write(&tmp, body)?;
        std::fs::rename(tmp, self.file(user))?;
        Ok(true)
    }

    pub fn clear(&self, user: &str) -> Result<()> {
        let f = self.file(user);
        if f.exists() {
            std::fs::remove_file(f)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FilterReport {
    pub total: usize,
    pub used: usize,
    pub corrected: usize,
    pub skipped_negative: usize,
    pub skipped_unrated: usize,
    pub skipped_quality: usize,
    pub duplicates: usize,
}

impl FilterReport {
    /// Чому донавчання пропущено, коли прикладів замало.
    pub(crate) fn too_few(&self, found: usize, needed: usize) -> String {
        format!(
            "якісних прикладів {found} з {} (потрібно щонайменше {needed}); 👎 без виправлення: {}, без оцінки: {}, сміття: {}",
            self.total, self.skipped_negative, self.skipped_unrated, self.skipped_quality
        )
    }
}

/// Приклад для донавчання: питання, цільова відповідь, факти пам'яті.
#[derive(Clone, Debug)]
pub struct TrainPair {
    pub user: String,
    pub target: String,
    pub memory: Vec<String>,
}

/// Груба перевірка якості тексту: довжина, «сміттєві» символи, повтори.
pub fn looks_ok(text: &str) -> bool {
    let t = text.trim();
    let n = t.chars().count();
    if !(2..=2000).contains(&n) || t.contains('\u{FFFD}') {
        return false;
    }
    let letters = t.chars().filter(|c| c.is_alphabetic()).count();
    if letters * 2 < n {
        return false; // більше половини — не літери
    }
    let words: Vec<&str> = t.split_whitespace().collect();
    if words.len() >= 6 {
        let mut uniq = words.clone();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.len() * 10 < words.len() * 3 {
            return false; // менше 30% унікальних слів — зациклення
        }
    }
    true
}

/// Фільтр якості для онлайн-донавчання:
/// - 👎 без виправлення — відкидається; з виправленням — вчимося на виправленні;
/// - 👍 — вчимося на відповіді моделі;
/// - без оцінки — лише якщо `include_unrated`;
/// - відповіді, що не проходять [`looks_ok`], і дублікати відкидаються.
pub fn select_training_pairs(
    turns: &[Turn],
    since_ms: u64,
    include_unrated: bool,
) -> (Vec<TrainPair>, FilterReport) {
    let mut rep = FilterReport::default();
    let mut out: Vec<TrainPair> = Vec::new();
    for t in turns.iter().filter(|t| t.ts > since_ms) {
        rep.total += 1;
        let target = match (&t.correction, t.rating) {
            (Some(c), _) => {
                rep.corrected += 1;
                c.clone()
            }
            (None, Some(r)) if r < 0 => {
                rep.skipped_negative += 1;
                continue;
            }
            (None, Some(_)) => t.assistant.clone(),
            (None, None) if include_unrated => t.assistant.clone(),
            (None, None) => {
                rep.skipped_unrated += 1;
                continue;
            }
        };
        if !looks_ok(&target) || t.user.trim().is_empty() {
            rep.skipped_quality += 1;
            continue;
        }
        if out.iter().any(|p| p.user == t.user && p.target == target) {
            rep.duplicates += 1;
            continue;
        }
        out.push(TrainPair {
            user: t.user.clone(),
            target,
            memory: t.memory.clone(),
        });
    }
    rep.used = out.len();
    (out, rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(id: &str, ts: u64, a: &str, rating: Option<i8>, corr: Option<&str>) -> Turn {
        Turn {
            id: id.into(),
            ts,
            user: "Як мене звати?".into(),
            assistant: a.into(),
            memory: vec![],
            rating,
            correction: corr.map(Into::into),
            model: None,
        }
    }

    #[test]
    fn quality_filter() {
        let turns = vec![
            turn("1", 10, "Вас звати Богдан.", Some(1), None),
            turn("2", 11, "Не знаю.", Some(-1), None),
            turn(
                "3",
                12,
                "щось не те",
                Some(-1),
                Some("Вас звати Богдан, ви з Києва."),
            ),
            turn("4", 13, "Добре.", None, None),
            turn("5", 14, ";;;1FǊ\u{FFFD}", Some(1), None),
            turn(
                "6",
                15,
                "так так так так так так так так так так",
                Some(1),
                None,
            ),
            turn("7", 16, "Вас звати Богдан.", Some(1), None),
            turn("8", 5, "Старе.", Some(1), None),
        ];
        let (pairs, r) = select_training_pairs(&turns, 9, false);
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[1].target, "Вас звати Богдан, ви з Києва.");
        assert_eq!(
            (
                r.total,
                r.skipped_negative,
                r.skipped_unrated,
                r.skipped_quality,
                r.duplicates
            ),
            (7, 1, 1, 2, 1)
        );
    }
}
