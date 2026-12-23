//! Прохання, які виконує сам сервер, без моделі: нагадування, список задач, арифметика, дата.
//! Правила навмисно вузькі. Усе, що не збіглося повністю, йде до моделі як звичайний запит.

use std::sync::LazyLock;

use chrono::{DateTime, Local};
use regex::Regex;
use serde_json::{json, Value};

use super::tasks::DUE_FMT;
use super::{calc, when};

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("вираз перевірено тестами")
}

static CALC_PREFIX: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^(?:скільки буде|порахуй|обчисли|calculate|what is)[:\s]+"));
static PERCENT_OF: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^(\d+(?:[.,]\d+)?)\s*(?:%|відсотк\p{L}*|процент\p{L}*)\s*(?:від|з|of)\s*(\d+(?:[.,]\d+)?)$"));
static TIMES: LazyLock<Regex> = LazyLock::new(|| re(r"(\d)\s*[xх]\s*(\d)"));
static DONE: LazyLock<Regex> = LazyLock::new(|| {
    re(r"(?i)^(познач(?:ити)?|закрий|закрити|заверши|завершити)?\s*задач[ауі]\s*(?:№|#)?\s*(\d{1,6})\s*(?:як\s+)?(виконан\p{L}*|готов\p{L}*|зроблен\p{L}*|закрит\p{L}*)?$")
});
static REMIND: LazyLock<Regex> = LazyLock::new(|| {
    re(r"(?i)^(?:(нагадай|нагадати|remind me)|(?:додай|постав|створи|запиши)\s+(?:мені\s+)?(?:нову\s+)?(?:задачу|нагадування|справу))[:,]?\s+")
});
static REMEMBER: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^запам['’ʼ`]?ятай[:,]?\s+(?:собі[:,]?\s+)?(?:що\s+)?"));

/// Інструмент і аргументи, якщо повідомлення повністю зрозуміле без моделі.
pub fn parse(task: &str, now: DateTime<Local>) -> Option<(&'static str, Value)> {
    let task = task.trim();
    if task.contains('\n') || task.chars().count() > 200 {
        return None;
    }
    arithmetic(task).or_else(|| clock(task)).or_else(|| list(task)).or_else(|| done(task))
        .or_else(|| remind(task, now)).or_else(|| remember(task))
}

fn arithmetic(task: &str) -> Option<(&'static str, Value)> {
    let asked = CALC_PREFIX.is_match(task) || task.ends_with('=') || task.ends_with("=?");
    let expr = CALC_PREFIX.replace(task, "");
    let expr = expr.trim_end_matches(['?', '=', '.', '!', ' ']).trim();
    if let Some(m) = PERCENT_OF.captures(expr) {
        return Some(("calc", json!({"expr": format!("{}*{}/100", &m[2], &m[1])})));
    }
    let expr = TIMES.replace_all(expr, "$1*$2").replace(':', "/");
    let operators: Vec<char> = expr.chars().skip(1).filter(|c| "+-−–*×·/÷^".contains(*c)).collect();
    // «24/7», дата й номер телефону без прохання порахувати — не приклади.
    let plain = operators.iter().all(|c| matches!(c, '/' | '-' | '−' | '–'));
    if operators.is_empty() || !expr.contains(|c: char| c.is_ascii_digit()) || (plain && !asked) {
        return None;
    }
    calc::eval(&expr).ok()?;
    Some(("calc", json!({"expr": expr})))
}

fn words(task: &str) -> Vec<String> {
    task.split_whitespace().map(when::normalize).filter(|w| !w.is_empty()).collect()
}

fn clock(task: &str) -> Option<(&'static str, Value)> {
    let text = words(task).join(" ");
    matches!(text.as_str(),
        "котра година" | "котра зараз година" | "яка зараз година" | "скільки часу" | "який сьогодні день" | "яке сьогодні число"
        | "яка сьогодні дата" | "який сьогодні день тижня" | "what time is it"
    ).then(|| ("now", json!({})))
}

/// Кожне слово має бути зі словника: «покажи задачі на сьогодні» так, «які задачі ставив Франко» ні.
fn list(task: &str) -> Option<(&'static str, Value)> {
    const NOUNS: &[&str] = &["задачі", "задач", "справи", "справ", "нагадування", "нагадувань"];
    const FILLER: &[&str] = &[
        "покажи", "які", "що", "дай", "у", "в", "мене", "мені", "мої", "моїх", "список", "є", "на", "зараз", "я", "маю", "будь", "ласка",
        "будь-ласка", "відкриті", "сьогодні", "сьогоднішні", "цей", "тиждень", "всі", "усі", "виконані", "прострочені", "актуальні",
    ];
    let words = words(task);
    let has = |options: &[&str]| words.iter().any(|w| options.contains(&w.as_str()));
    if !has(NOUNS) || !words.iter().all(|w| NOUNS.contains(&w.as_str()) || FILLER.contains(&w.as_str())) {
        return None;
    }
    let filter = if has(&["виконані"]) {
        "done"
    } else if has(&["прострочені"]) {
        "overdue"
    } else if has(&["сьогодні", "сьогоднішні"]) {
        "today"
    } else if has(&["тиждень"]) {
        "week"
    } else {
        "open"
    };
    Some(("task_list", json!({"filter": filter})))
}

fn done(task: &str) -> Option<(&'static str, Value)> {
    let m = DONE.captures(task.trim_end_matches(['.', '!']))?;
    if m.get(1).is_none() && m.get(3).is_none() {
        return None;
    }
    Some(("task_done", json!({"id": m[2].parse::<u32>().ok()?})))
}

fn remind(task: &str, now: DateTime<Local>) -> Option<(&'static str, Value)> {
    let m = REMIND.captures(task)?;
    let bare = m.get(1).is_some();
    let text = task[m.get(0)?.end()..].trim().trim_end_matches(['.', '!']);
    let lower = format!(" {} ", text.to_lowercase());
    // Кілька доручень одразу або питання розбирає модель.
    if text.contains(['?', ';']) || text.contains(". ")
        || [" а також ", " потім ", " і нагадай ", " та нагадай ", " і додай ", " і ще ", " крім того "].iter().any(|w| lower.contains(w))
    {
        return None;
    }
    let found = when::extract(text, now.naive_local())?;
    // «Нагадай рецепт борщу» — це питання, а не задача.
    if found.due.is_none() && bare {
        return None;
    }
    if found.due.is_some_and(|due| due < now.naive_local()) {
        return None;
    }
    let mut title = found.rest.trim_matches(|c: char| c.is_whitespace() || c == ',' || c == ':');
    for filler in ["мені ", "нам ", "про те, що ", "про те що ", "про ", "що ", "to "] {
        title = title.strip_prefix(filler).unwrap_or(title).trim_start();
    }
    if title.chars().filter(|c| c.is_alphanumeric()).count() < 2 {
        return None;
    }
    let mut chars = title.chars();
    let title: String = chars.next()?.to_uppercase().chain(chars).collect();
    Some(("task_add", match found.due {
        Some(due) => json!({"title": title, "due": due.format(DUE_FMT).to_string()}),
        None => json!({"title": title}),
    }))
}

fn remember(task: &str) -> Option<(&'static str, Value)> {
    let m = REMEMBER.find(task)?;
    let fact = task[m.end()..].trim();
    if fact.split_whitespace().count() < 3 || fact.contains('?') {
        return None;
    }
    Some(("memory_save", json!({"fact": fact.trim_end_matches('.')})))
}

/// Відповідь користувачу з результату інструмента.
pub fn reply(tool: &str, args: &Value, output: String) -> String {
    match tool {
        "calc" => output,
        "now" => format!("Зараз {output}."),
        "task_add" => match args["due"].as_str().and_then(|d| chrono::NaiveDateTime::parse_from_str(d, DUE_FMT).ok()) {
            Some(due) => format!("Додав у задачі: «{}», термін {}.", args["title"].as_str().unwrap_or_default(), super::tools::day_line(due)),
            None => format!("Додав у задачі: «{}», без терміну.", args["title"].as_str().unwrap_or_default()),
        },
        "table_query" => match output.strip_prefix('[').and_then(|o| o.split_once("] ")) {
            Some((file, result)) => format!("{result}\n\nПораховано у файлі «{file}»."),
            None => output,
        },
        "doc_table" => match output.strip_prefix('[').and_then(|o| o.split_once("] ")).filter(|_| output.contains("```")) {
            Some((place, table)) => format!("{table}\nДжерело: {place}. Звірте числа з оригіналом: таблицю відновлено з розмітки PDF."),
            None => output,
        },
        "memory_save" => {
            let facts = crate::memory::facts_to_keep(args["fact"].as_str().unwrap_or_default());
            format!("Запам'ятав: {}.", facts.into_iter().map(|(_, fact)| fact).collect::<Vec<_>>().join("; "))
        }
        _ => {
            let mut chars = output.chars();
            chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn at() -> DateTime<Local> {
        Local.with_ymd_and_hms(2026, 12, 22, 16, 30, 0).unwrap()
    }

    #[test]
    fn simple_requests_do_not_need_the_model() {
        for (task, tool, args) in [
            ("Скільки буде 17*23+4?", "calc", json!({"expr": "17*23+4"})),
            ("17% від 2350", "calc", json!({"expr": "2350*17/100"})),
            ("скільки буде 12 х 4", "calc", json!({"expr": "12*4"})),
            ("Скільки буде 100 : 8", "calc", json!({"expr": "100 / 8"})),
            ("Котра година?", "now", json!({})),
            ("Які в мене задачі на сьогодні?", "task_list", json!({"filter": "today"})),
            ("покажи мої задачі", "task_list", json!({"filter": "open"})),
            ("Познач задачу 3 виконаною", "task_done", json!({"id": 3})),
            ("задача #12 готова", "task_done", json!({"id": 12})),
            ("Нагадай мені завтра о 9:00 оплатити рахунок.", "task_add", json!({"title": "Оплатити рахунок", "due": "2026-12-23 09:00"})),
            ("нагадай про зустріч у п'ятницю о 15:00", "task_add", json!({"title": "Зустріч", "due": "2026-12-25 15:00"})),
            ("Додай задачу купити хліб і молоко", "task_add", json!({"title": "Купити хліб і молоко"})),
            ("Запам'ятай, що пароль від Wi-Fi висить на холодильнику", "memory_save", json!({"fact": "пароль від Wi-Fi висить на холодильнику"})),
            ("запам'ятай що я живу в Дніпрі мені 25 років і мене звати Богдан", "memory_save", json!({"fact": "я живу в Дніпрі мені 25 років і мене звати Богдан"})),
        ] {
            assert_eq!(parse(task, at()), Some((tool, args)), "{task}");
        }
    }

    #[test]
    fn anything_unclear_goes_to_the_model() {
        for task in [
            "Привіт", "24/7", "2026-12-24", "044-123-45-67", "1-2 години", "версія 1.2.3", "C++", "Скільки буде коштувати ремонт?",
            "Нагадай рецепт борщу", "Нагадай, як мене звати", "Нагадай щодня о 9:00 пити воду",
            "Нагадай завтра о 9:00 оплатити рахунок, а також купити хліб", "Нагадай завтра", "Нагадай вчора було свято",
            "Які задачі ставив перед собою Франко?", "Розв'яжи задачу 5", "задача 3", "Запам'ятай це", "Нагадай 22.12.2020 подзвонити",
            "Скільки буде 1/0?", "Котра година в Токіо?",
        ] {
            assert_eq!(parse(task, at()), None, "{task}");
        }
    }
}
