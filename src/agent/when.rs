//! Дата й час із живого тексту: «завтра о 9:00», «у п'ятницю ввечері», «через 2 години»,
//! «24 грудня». Розбирає алгоритм, тож для нагадування не потрібен виклик моделі.
//! Усе, що можна зрозуміти по-різному, повертає None: краще спитати модель, ніж вгадати дату.

use chrono::{Datelike, Duration, Months, NaiveDate, NaiveDateTime, NaiveTime};

/// Знайдений термін і текст без слів, які його задавали.
#[derive(Debug, PartialEq)]
pub struct Found {
    pub due: Option<NaiveDateTime>,
    pub rest: String,
}

const MONTHS: [&str; 12] = [
    "січня", "лютого", "березня", "квітня", "травня", "червня",
    "липня", "серпня", "вересня", "жовтня", "листопада", "грудня",
];
/// Форми днів тижня: називний, знахідний, родовий.
const WEEKDAYS: [&[&str]; 7] = [
    &["понеділок", "понеділка", "monday"],
    &["вівторок", "вівторка", "tuesday"],
    &["середа", "середу", "середи", "wednesday"],
    &["четвер", "четверга", "thursday"],
    &["п'ятниця", "п'ятницю", "п'ятниці", "friday"],
    &["субота", "суботу", "суботи", "saturday"],
    &["неділя", "неділю", "неділі", "sunday"],
];
/// Повторення й неточні терміни Kerno не підтримує, тож мовчки ставити одну дату не можна.
pub(super) const UNCLEAR: &[&str] = &[
    "щодня", "щоденно", "щотижня", "щомісяця", "щороку", "щоранку", "щовечора", "щогодини", "кожен", "кожного", "кожної",
    "кожну", "кожні", "наступного", "наступної", "наступний", "наступну", "every", "daily", "weekly", "next",
];

pub(super) fn normalize(word: &str) -> String {
    word.to_lowercase()
        .replace(['’', 'ʼ', '`'], "'")
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '#')
        .to_owned()
}

fn is_any(word: Option<&String>, options: &[&str]) -> bool {
    word.is_some_and(|w| options.contains(&w.as_str()))
}

fn clock(word: &str) -> Option<NaiveTime> {
    let (h, m) = word.split_once(':')?;
    if m.len() != 2 {
        return None;
    }
    NaiveTime::from_hms_opt(h.parse().ok()?, m.parse().ok()?, 0)
}

/// «24.12», «24.12.2026» або «2026-12-24». Без року береться найближча майбутня дата.
fn date(word: &str, today: NaiveDate) -> Option<NaiveDate> {
    if let Ok(d) = NaiveDate::parse_from_str(word, "%Y-%m-%d") {
        return Some(d);
    }
    let parts: Vec<&str> = word.split('.').collect();
    let number = |s: &str| (s.len() <= 4 && !s.is_empty()).then(|| s.parse::<u32>().ok()).flatten();
    match parts[..] {
        [d, m] if m.len() == 2 => upcoming(number(d)?, number(m)?, today),
        [d, m, y] if y.len() == 4 => NaiveDate::from_ymd_opt(y.parse().ok()?, number(m)?, number(d)?),
        _ => None,
    }
}

fn upcoming(day: u32, month: u32, today: NaiveDate) -> Option<NaiveDate> {
    let this_year = NaiveDate::from_ymd_opt(today.year(), month, day);
    match this_year {
        Some(d) if d >= today => Some(d),
        _ => NaiveDate::from_ymd_opt(today.year() + 1, month, day),
    }
}

/// Проміжок після «через»: зсув і кількість використаних слів.
fn offset(words: &[String], now: NaiveDateTime) -> Option<(NaiveDateTime, usize)> {
    let first = words.first()?;
    if first == "півгодини" {
        return Some((now + Duration::minutes(30), 1));
    }
    if first == "пів" && is_any(words.get(1), &["години"]) {
        return Some((now + Duration::minutes(30), 2));
    }
    let (n, used) = match first.parse::<u32>() {
        Ok(n) if n <= 10_000 => (n, 1),
        Ok(_) => return None,
        Err(_) => (1, 0),
    };
    let unit = words.get(used)?.as_str();
    let step = i64::from(n);
    let due = match unit {
        "хв" | "хвилину" | "хвилини" | "хвилин" | "min" | "minute" | "minutes" => now + Duration::minutes(step),
        "год" | "годину" | "години" | "годин" | "hour" | "hours" => now + Duration::hours(step),
        "день" | "дні" | "днів" | "day" | "days" => now + Duration::days(step),
        "тиждень" | "тижні" | "тижнів" | "week" | "weeks" => now + Duration::weeks(step),
        "місяць" | "місяці" | "місяців" | "month" | "months" => now.checked_add_months(Months::new(n))?,
        _ => return None,
    };
    Some((due, used + 1))
}

/// Година після прийменника: «9», «9:30», «9 вечора», «18 годині».
fn hour(words: &[String]) -> Option<(NaiveTime, usize)> {
    let first = words.first()?;
    let (time, bare) = match clock(first) {
        Some(t) => (t, false),
        None => (NaiveTime::from_hms_opt(first.parse().ok()?, 0, 0)?, true),
    };
    let mut used = 1;
    if bare && is_any(words.get(used), &["годині", "година", "годину"]) {
        used += 1;
    }
    let half_day = Duration::hours(12);
    let early = time < NaiveTime::from_hms_opt(12, 0, 0)?;
    let time = match words.get(used).map(String::as_str) {
        Some("ранку" | "ночі" | "am") => { used += 1; time }
        Some("дня" | "вечора" | "pm") => {
            used += 1;
            if early { time.overflowing_add_signed(half_day).0 } else { time }
        }
        _ => time,
    };
    Some((time, used))
}

/// Розбирає текст. None — вираз неоднозначний; `due: None` — терміну в тексті немає.
pub fn extract(text: &str, now: NaiveDateTime) -> Option<Found> {
    let raw: Vec<&str> = text.split_whitespace().collect();
    let words: Vec<String> = raw.iter().map(|w| normalize(w)).collect();
    if words.iter().any(|w| UNCLEAR.contains(&w.as_str())) {
        return None;
    }
    let today = now.date();
    let mut used = vec![false; words.len()];
    let (mut day, mut time, mut exact): (Option<NaiveDate>, Option<NaiveTime>, Option<NaiveDateTime>) = (None, None, None);
    let mut i = 0;
    while i < words.len() {
        // Прийменник входить у термін, лише якщо за ним справді стоїть дата чи час.
        let word = words[i].as_str();
        if matches!(word, "через" | "in" | "за") {
            if let Some((due, n)) = offset(&words[i + 1..], now) {
                if word != "за" {
                    if exact.replace(due).is_some() {
                        return None;
                    }
                    used[i..=i + n].fill(true);
                    i += n + 1;
                    continue;
                }
            }
        }
        let prep = usize::from(matches!(word, "у" | "в" | "на" | "о" | "об" | "до" | "at" | "on" | "by"));
        let at = i + prep;
        let Some(target) = words.get(at) else { break };
        let mut length = 0;
        let mut found_day = None;
        let mut found_time = None;
        let weekday = WEEKDAYS.iter().position(|forms| forms.contains(&target.as_str()));
        match target.as_str() {
            "сьогодні" | "today" => found_day = Some(today),
            "завтра" | "tomorrow" => found_day = Some(today + Duration::days(1)),
            "післязавтра" => found_day = Some(today + Duration::days(2)),
            "вранці" | "зранку" | "ранок" if prep == 0 || word == "на" => found_time = NaiveTime::from_hms_opt(9, 0, 0),
            "ввечері" | "увечері" | "вечір" if prep == 0 || word == "на" => found_time = NaiveTime::from_hms_opt(19, 0, 0),
            _ => {}
        }
        if found_day.is_some() || found_time.is_some() {
            length = 1;
        } else if let Some(n) = weekday {
            let ahead = (n as i64 - i64::from(today.weekday().num_days_from_monday()) + 7) % 7;
            // «У вівторок», сказане у вівторок, — це наступний вівторок.
            found_day = Some(today + Duration::days(if ahead == 0 { 7 } else { ahead }));
            length = 1;
        } else if let (Ok(d), Some(month)) = (target.parse::<u32>(), words.get(at + 1).and_then(|m| MONTHS.iter().position(|x| x == m))) {
            length = 2;
            let year = words.get(at + 2).filter(|y| y.len() == 4).and_then(|y| y.parse::<i32>().ok());
            found_day = Some(match year {
                Some(y) => {
                    length = 3 + usize::from(is_any(words.get(at + 3), &["року"]));
                    NaiveDate::from_ymd_opt(y, month as u32 + 1, d)?
                }
                None => upcoming(d, month as u32 + 1, today)?,
            });
        } else if let Some(d) = date(target, today).filter(|_| !matches!(word, "о" | "об" | "at")) {
            found_day = Some(d);
            length = 1;
        } else if clock(target).is_some() || (prep == 1 && matches!(word, "о" | "об" | "at")) {
            if let Some((t, n)) = hour(&words[at..]) {
                found_time = Some(t);
                length = n;
            }
        }
        if length == 0 {
            i += 1;
            continue;
        }
        if found_day.is_some_and(|d| day.replace(d).is_some()) || found_time.is_some_and(|t| time.replace(t).is_some()) {
            return None;
        }
        used[i..at + length].fill(true);
        i = at + length;
    }
    let due = match (exact, day, time) {
        (Some(due), None, None) => Some(due),
        // «Через 2 дні о 9:00» — дата зі зсуву, час окремо.
        (Some(due), None, Some(t)) if due.date() != today => Some(due.date().and_time(t)),
        (Some(_), ..) => return None,
        (None, None, None) => None,
        (None, Some(d), t) => Some(d.and_time(t.unwrap_or(NaiveTime::from_hms_opt(23, 59, 0)?))),
        (None, None, Some(t)) => {
            let due = today.and_time(t);
            Some(if due > now { due } else { due + Duration::days(1) })
        }
    };
    let rest = raw.iter().zip(&used).filter(|(_, used)| !**used).map(|(w, _)| *w).collect::<Vec<_>>().join(" ");
    Some(Found { due, rest })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::tasks::DUE_FMT;

    /// Вівторок.
    fn now() -> NaiveDateTime {
        NaiveDateTime::parse_from_str("2026-12-22 16:30", DUE_FMT).unwrap()
    }

    #[test]
    fn finds_the_date_and_keeps_the_rest() {
        for (text, due, rest) in [
            ("завтра о 9:00 оплатити рахунок", "2026-12-23 09:00", "оплатити рахунок"),
            ("завтра о 9 оплатити рахунок", "2026-12-23 09:00", "оплатити рахунок"),
            ("подзвонити мамі у п'ятницю о 7 вечора", "2026-12-25 19:00", "подзвонити мамі"),
            ("у п’ятницю здати звіт", "2026-12-25 23:59", "здати звіт"),
            ("у вівторок винести сміття", "2026-12-29 23:59", "винести сміття"),
            ("через 2 години вимкнути духовку", "2026-12-22 18:30", "вимкнути духовку"),
            ("через пів години чай", "2026-12-22 17:00", "чай"),
            ("через тиждень о 10:00 лікар", "2026-12-29 10:00", "лікар"),
            ("24 грудня купити подарунки", "2026-12-24 23:59", "купити подарунки"),
            ("5 січня о 12:30 обід", "2027-01-05 12:30", "обід"),
            ("здати звіт до 24.12", "2026-12-24 23:59", "здати звіт"),
            ("о 9:00 зарядка", "2026-12-23 09:00", "зарядка"),
            ("о 18:00 вечеря", "2026-12-22 18:00", "вечеря"),
            ("завтра ввечері кіно", "2026-12-23 19:00", "кіно"),
            ("купити 3 кг яблук на завтра", "2026-12-23 23:59", "купити 3 кг яблук"),
        ] {
            let found = extract(text, now()).unwrap_or_else(|| panic!("{text}"));
            assert_eq!(found.due.unwrap().format(DUE_FMT).to_string(), due, "{text}");
            assert_eq!(found.rest, rest, "{text}");
        }
    }

    #[test]
    fn leaves_ordinary_and_unclear_text_alone() {
        for text in ["купити 2 батони в магазині", "версія 3.5 у проєкті", "за 2 дні все встигнути", "о 25 нічого"] {
            let found = extract(text, now()).unwrap();
            assert_eq!(found, Found { due: None, rest: text.into() });
        }
        for text in ["щодня о 9:00 ліки", "кожної середи басейн", "завтра або у п'ятницю звіт", "наступної середи лікар", "31 лютого 2027 свято"] {
            assert_eq!(extract(text, now()), None, "{text}");
        }
    }
}
