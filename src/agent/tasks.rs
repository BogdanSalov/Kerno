//! Список задач із термінами: корисна функція агента.
//!
//! Агент додає задачі з повідомлень («нагадай завтра здати звіт»), показує їх і закриває.
//! Задачі зберігаються в `data/agent/<user>/tasks.json`. На початку кожного запуску агент
//! бачить прострочені й найближчі задачі й може про них нагадати, а чат показує їх у бічній панелі.

use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Duration, Local, NaiveDate, NaiveDateTime, NaiveTime};
use serde::{Deserialize, Serialize};

pub const DUE_FMT: &str = "%Y-%m-%d %H:%M";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Task {
    pub id: u32,
    pub title: String,
    /// Термін у місцевому часі, «YYYY-MM-DD HH:MM».
    #[serde(default)]
    pub due: Option<String>,
    #[serde(default)]
    pub done: bool,
    pub created: String,
    #[serde(default)]
    pub done_at: Option<String>,
}

impl Task {
    pub fn due_at(&self) -> Option<NaiveDateTime> {
        self.due
            .as_deref()
            .and_then(|d| NaiveDateTime::parse_from_str(d, DUE_FMT).ok())
    }

    pub fn overdue(&self, now: NaiveDateTime) -> bool {
        !self.done && self.due_at().is_some_and(|d| d < now)
    }

    /// Рядок для моделі й для людини.
    pub fn line(&self, now: NaiveDateTime) -> String {
        let mut s = format!("#{} {}", self.id, self.title);
        if let Some(d) = &self.due {
            s.push_str(&format!(" (термін {d}"));
            if self.overdue(now) {
                s.push_str(", прострочено");
            }
            s.push(')');
        }
        if self.done {
            s.push_str(" [виконано]");
        }
        s
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TaskStore {
    pub next_id: u32,
    pub tasks: Vec<Task>,
}

const MAX_TASKS: usize = 500;

impl TaskStore {
    pub fn load(path: &Path) -> Self {
        crate::storage::load_json(path)
            .unwrap_or(TaskStore {
                next_id: 1,
                tasks: vec![],
            })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        crate::storage::save_json(path, self)
    }

    pub fn add(&mut self, title: &str, due: Option<&str>, now: DateTime<Local>) -> Result<Task> {
        let title = title.trim();
        if title.is_empty() {
            bail!("порожня назва задачі");
        }
        if self.tasks.len() >= MAX_TASKS {
            bail!("забагато задач ({MAX_TASKS}); видаліть виконані");
        }
        let due = match due.map(str::trim).filter(|d| !d.is_empty()) {
            Some(d) => Some(parse_due(d, now.naive_local())?.format(DUE_FMT).to_string()),
            None => None,
        };
        let t = Task {
            id: self.next_id.max(1),
            title: title.chars().take(300).collect(),
            due,
            done: false,
            created: now.format(DUE_FMT).to_string(),
            done_at: None,
        };
        self.next_id = t.id + 1;
        self.tasks.push(t.clone());
        Ok(t)
    }

    pub fn complete(&mut self, id: u32, now: DateTime<Local>) -> Result<Task> {
        let t = self
            .tasks
            .iter_mut()
            .find(|t| t.id == id)
            .with_context(|| format!("задачі #{id} немає"))?;
        t.done = true;
        t.done_at = Some(now.format(DUE_FMT).to_string());
        Ok(t.clone())
    }

    pub fn delete(&mut self, id: u32) -> Result<Task> {
        let i = self
            .tasks
            .iter()
            .position(|t| t.id == id)
            .with_context(|| format!("задачі #{id} немає"))?;
        Ok(self.tasks.remove(i))
    }

    /// Відкриті задачі за терміном: спершу з терміном (раніші вище), потім без нього.
    pub fn open_sorted(&self) -> Vec<Task> {
        let mut v: Vec<Task> = self.tasks.iter().filter(|t| !t.done).cloned().collect();
        v.sort_by_key(|t| (t.due_at().is_none(), t.due_at(), t.id));
        v
    }

    /// Прострочені й ті, що мають термін протягом `hours` годин.
    pub fn due_soon(&self, now: NaiveDateTime, hours: i64) -> Vec<Task> {
        let limit = now + Duration::hours(hours);
        self.open_sorted()
            .into_iter()
            .filter(|t| t.due_at().is_some_and(|d| d <= limit))
            .collect()
    }
}

/// Термін: «2026-12-20», «2026-12-20 18:00», «2026-12-20T18:00», «сьогодні», «завтра 9:00»,
/// «післязавтра», «+3d», «+2h», «+30m». Дата без часу означає кінець дня (23:59).
pub fn parse_due(s: &str, now: NaiveDateTime) -> Result<NaiveDateTime> {
    let mut low = s.trim().to_lowercase();
    // «2026-12-20T18:00» → «2026-12-20 18:00»
    if low.len() > 10
        && low.as_bytes()[10] == b't'
        && low.as_bytes()[..4].iter().all(u8::is_ascii_digit)
    {
        low.replace_range(10..11, " ");
    }
    let low = low.trim();
    let end_of_day = NaiveTime::from_hms_opt(23, 59, 0).unwrap();
    if let Some(rest) = low.strip_prefix('+') {
        let (num, unit) = rest.split_at(
            rest.find(|c: char| !c.is_ascii_digit())
                .unwrap_or(rest.len()),
        );
        let n: i64 = num.parse().context("очікувалось число після «+»")?;
        let d = match unit.trim() {
            "d" | "д" | "дн" | "днів" | "дні" | "день" | "days" | "day" => {
                Duration::days(n)
            }
            "h" | "г" | "год" | "hours" | "hour" => Duration::hours(n),
            "m" | "хв" | "min" | "minutes" => Duration::minutes(n),
            u => bail!("невідома одиниця «{u}» (d, h, m)"),
        };
        return Ok(now + d);
    }
    let mut parts = low.splitn(2, ' ');
    let day = parts.next().unwrap_or("");
    let time = parts.next().map(str::trim).filter(|t| !t.is_empty());
    let date = match day {
        "сьогодні" | "today" => now.date(),
        "завтра" | "tomorrow" => now.date() + Duration::days(1),
        "післязавтра" => now.date() + Duration::days(2),
        d => match NaiveDate::parse_from_str(d, "%Y-%m-%d").or_else(|_| NaiveDate::parse_from_str(d, "%d.%m.%Y")) {
            Ok(date) => date,
            // «у п'ятницю о 9:00», «24 грудня», «через 2 дні».
            Err(_) => return super::when::extract(low, now)
                .and_then(|found| found.due.filter(|_| found.rest.is_empty()))
                .with_context(|| format!("не розумію дату «{low}»: потрібно YYYY-MM-DD HH:MM")),
        },
    };
    let time = match time {
        Some(t) => match NaiveTime::parse_from_str(t, "%H:%M").or_else(|_| NaiveTime::parse_from_str(t, "%H:%M:%S")) {
            Ok(time) => time,
            Err(_) => return super::when::extract(low, now)
                .and_then(|found| found.due.filter(|_| found.rest.is_empty()))
                .with_context(|| format!("не розумію час «{t}»: потрібно HH:MM")),
        },
        None => end_of_day,
    };
    Ok(date.and_time(time))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn now() -> NaiveDateTime {
        NaiveDateTime::parse_from_str("2026-12-19 20:00", DUE_FMT).unwrap()
    }

    #[test]
    fn parses_due_dates() {
        let f = |s: &str| parse_due(s, now()).unwrap().format(DUE_FMT).to_string();
        assert_eq!(f("2026-12-24"), "2026-12-24 23:59");
        assert_eq!(f("2026-12-24 09:30"), "2026-12-24 09:30");
        assert_eq!(f("2026-12-24T09:30"), "2026-12-24 09:30");
        assert_eq!(f("24.12.2026"), "2026-12-24 23:59");
        assert_eq!(f("завтра 9:00"), "2026-12-20 09:00");
        assert_eq!(f("сьогодні"), "2026-12-19 23:59");
        assert_eq!(f("+2h"), "2026-12-19 22:00");
        assert_eq!(f("+3d"), "2026-12-22 20:00");
        assert_eq!(f("завтра о 9"), "2026-12-20 09:00");
        assert_eq!(f("у п'ятницю о 18:00"), "2026-12-25 18:00");
        assert!(parse_due("колись", now()).is_err());
        assert!(parse_due("завтра після обіду", now()).is_err());
    }

    #[test]
    fn add_complete_and_due_soon() {
        let mut s = TaskStore::load(Path::new("/nonexistent/tasks.json"));
        let now_l = Local::now();
        let a = s.add("Здати звіт", Some("+2h"), now_l).unwrap();
        let b = s.add("Купити подарунки", Some("+5d"), now_l).unwrap();
        let c = s.add("Прочитати книгу", None, now_l).unwrap();
        assert_eq!((a.id, b.id, c.id), (1, 2, 3));
        let soon = s.due_soon(now_l.naive_local(), 24);
        assert_eq!(soon.len(), 1);
        assert_eq!(soon[0].id, 1);
        s.complete(1, now_l).unwrap();
        assert!(s.due_soon(now_l.naive_local(), 24).is_empty());
        let open: Vec<u32> = s.open_sorted().iter().map(|t| t.id).collect();
        assert_eq!(open, vec![2, 3]);
        s.delete(3).unwrap();
        assert!(s.complete(3, now_l).is_err());
    }
}
