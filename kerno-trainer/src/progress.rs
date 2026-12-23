//! Хід навчання: рядки `@progress {json}` від kerno-train і історія для графіка.
//!
//! Історію кожного етапу вікно дописує в `<тека етапу>/history.jsonl`, тож графік лишається
//! після перезапуску програми й продовжується після «Продовжити».

use std::io::Write;
use std::path::Path;

use serde_json::Value;

pub const PREFIX: &str = "@progress ";
pub const HISTORY_FILE: &str = "history.jsonl";

/// Розібраний рядок прогресу. `None`, якщо це звичайний текст.
pub fn parse(line: &str) -> Option<Value> {
    let json = line.trim_end().strip_prefix(PREFIX)?;
    serde_json::from_str::<Value>(json).ok().filter(|v| v["event"].is_string())
}

#[derive(Default, Clone, Debug)]
pub struct History {
    pub params: Option<u64>,
    pub step: u64,
    pub steps: u64,
    /// (крок, CE на навчальних даних)
    pub train: Vec<(u64, f32)>,
    /// (крок, втрати на валідації)
    pub val: Vec<(u64, f32)>,
    pub tok_s: Option<f64>,
    pub done: bool,
}

impl History {
    pub fn apply(&mut self, v: &Value) {
        let step = v["step"].as_u64();
        if let Some(s) = step {
            self.step = s;
        }
        if let Some(n) = v["steps"].as_u64() {
            self.steps = n;
        }
        match v["event"].as_str().unwrap_or_default() {
            "start" => {
                self.params = v["params"].as_u64();
                self.done = false;
                // Після «Продовжити» точки з кроків, яких уже немає в чекпойнті, прибираємо.
                let s = self.step;
                self.train.retain(|p| p.0 <= s);
                self.val.retain(|p| p.0 <= s);
            }
            "step" => {
                // CE, а не повні втрати: у тих є ще early-exit і балансування експертів,
                // і тоді навчальну криву не можна порівнювати з перевірочною.
                if let (Some(s), Some(l)) = (step, v["ce"].as_f64().or(v["loss"].as_f64())) {
                    if l.is_finite() {
                        self.train.push((s, l as f32));
                    }
                }
                self.tok_s = v["tok_s"].as_f64().filter(|t| t.is_finite() && *t > 0.0);
            }
            "val" => {
                if let (Some(s), Some(l)) = (step, v["loss"].as_f64()) {
                    self.val.push((s, l as f32));
                }
            }
            "done" => self.done = true,
            _ => {}
        }
    }

    pub fn last_train(&self) -> Option<f32> {
        self.train.last().map(|p| p.1)
    }

    pub fn best_val(&self) -> Option<f32> {
        self.val.iter().map(|p| p.1).min_by(f32::total_cmp)
    }

    /// Скільки секунд лишилось при поточній швидкості.
    pub fn eta_secs(&self, tokens_per_step: u64) -> Option<f64> {
        let t = self.tok_s?;
        let left = self.steps.saturating_sub(self.step);
        Some(left as f64 * tokens_per_step as f64 / t)
    }

    pub fn load(dir: &Path) -> Self {
        let mut h = History::default();
        if let Ok(s) = std::fs::read_to_string(dir.join(HISTORY_FILE)) {
            for v in s.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
                h.apply(&v);
            }
        }
        h
    }
}

/// Дописати подію в історію етапу.
pub fn append(dir: &Path, v: &Value) {
    let _ = std::fs::create_dir_all(dir);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(HISTORY_FILE)) {
        let _ = writeln!(f, "{v}");
    }
}

pub fn clear(dir: &Path) {
    let _ = std::fs::remove_file(dir.join(HISTORY_FILE));
}

/// «2 год 05 хв», «14 хв», «40 с».
pub fn duration(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    match s {
        0..60 => format!("{s} с"),
        60..3600 => format!("{} хв", s.div_ceil(60)),
        3600..86400 => format!("{} год {:02} хв", s / 3600, (s % 3600) / 60),
        _ => format!("{} д {} год", s / 86400, (s % 86400) / 3600),
    }
}

/// «7.3 млн», «148 млн», «2.6 млрд».
pub fn count(n: u64) -> String {
    let f = n as f64;
    if f >= 1e9 {
        format!("{:.1} млрд", f / 1e9)
    } else if f >= 1e8 {
        format!("{:.0} млн", f / 1e6)
    } else if f >= 1e6 {
        format!("{:.1} млн", f / 1e6)
    } else if f >= 1e4 {
        format!("{:.0} тис", f / 1e3)
    } else {
        n.to_string()
    }
}

pub fn bytes(n: u64) -> String {
    let f = n as f64;
    if f >= 1e9 {
        format!("{:.1} ГБ", f / 1e9)
    } else if f >= 1e6 {
        format!("{:.0} МБ", f / 1e6)
    } else {
        format!("{:.0} КБ", f / 1e3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_only_progress_lines() {
        assert!(parse("[pretrain] крок 10/100 | loss 5.1").is_none());
        assert!(parse("@progress не json").is_none());
        let v = parse("@progress {\"event\":\"step\",\"step\":10,\"steps\":100,\"loss\":5.5,\"tok_s\":1200.0}\n").unwrap();
        assert_eq!(v["step"], 10);
    }

    #[test]
    fn history_tracks_steps_val_and_resume() {
        let mut h = History::default();
        for l in [
            r#"{"event":"start","params":1000,"step":0,"steps":100}"#,
            r#"{"event":"step","step":10,"steps":100,"loss":7.0,"ce":6.0,"tok_s":1000.0}"#,
            r#"{"event":"step","step":20,"steps":100,"loss":5.0,"tok_s":1000.0}"#,
            r#"{"event":"val","step":20,"loss":5.2}"#,
            r#"{"event":"step","step":30,"steps":100,"loss":4.5,"tok_s":1000.0}"#,
            // продовжили з чекпойнта на кроці 20: точка 30 зникає
            r#"{"event":"start","params":1000,"step":20,"steps":100}"#,
        ] {
            h.apply(&serde_json::from_str(l).unwrap());
        }
        assert_eq!(h.params, Some(1000));
        assert_eq!(h.train, vec![(10, 6.0), (20, 5.0)]);
        assert_eq!(h.best_val(), Some(5.2));
        assert_eq!(h.step, 20);
        // 80 кроків × 100 токенів / 1000 ток/с
        assert_eq!(h.eta_secs(100), Some(8.0));
        assert!(!h.done);
    }

    #[test]
    fn history_survives_restart() {
        let dir = tempfile::tempdir().unwrap();
        append(dir.path(), &serde_json::json!({"event":"step","step":5,"steps":10,"loss":3.0}));
        append(dir.path(), &serde_json::json!({"event":"done","step":10}));
        let h = History::load(dir.path());
        assert_eq!(h.train, vec![(5, 3.0)]);
        assert!(h.done);
        clear(dir.path());
        assert!(History::load(dir.path()).train.is_empty());
    }

    #[test]
    fn human_numbers() {
        assert_eq!(duration(40.0), "40 с");
        assert_eq!(duration(61.0), "2 хв");
        assert_eq!(duration(7500.0), "2 год 05 хв");
        assert_eq!(count(7_300_000), "7.3 млн");
        assert_eq!(count(1310), "1310");
        assert_eq!(count(65_402), "65 тис");
        assert_eq!(count(148_000_000), "148 млн");
        assert_eq!(count(2_600_000_000), "2.6 млрд");
        assert_eq!(bytes(3_200_000_000), "3.2 ГБ");
    }
}
