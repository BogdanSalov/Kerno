//! Роутер складності: дешево оцінює запит і вирішує, чи вмикати режим міркування.

use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Complexity {
    Simple,
    Complex,
}

#[derive(Clone, Debug, Serialize)]
pub struct Route {
    pub complexity: Complexity,
    pub score: i32,
    pub reasons: Vec<String>,
    /// Запиту потрібні свіжі дані з інтернету (або в ньому є посилання).
    pub needs_web: bool,
}

const WEB_WORDS: &[&str] = &[
    "знайди",
    "пошукай",
    "загугли",
    "погугли",
    "в інтернеті",
    "в мережі",
    "новин",
    "сьогодні",
    "зараз",
    "поточн",
    "останні",
    "останній",
    "свіж",
    "курс ",
    "курс валют",
    "погода",
    "прогноз",
    "ціна",
    "скільки коштує",
    "хто виграв",
    "розклад",
    "search",
    "google",
    "news",
    "latest",
    "today",
    "weather",
    "price",
];

const HARD_WORDS: &[&str] = &[
    "чому",
    "поясни",
    "доведи",
    "порівняй",
    "порахуй",
    "обчисли",
    "розв'яжи",
    "розвяжи",
    "проаналізуй",
    "алгоритм",
    "крок за кроком",
    "спроєктуй",
    "оптимізуй",
    "why",
    "explain",
    "prove",
    "compare",
    "calculate",
    "solve",
    "step by step",
];

/// Евристичний роутер. У реальній системі тут була б мала модель-класифікатор,
/// але сигнали ті самі: довжина, ключові слова, математика, кількість питань.
pub fn route(query: &str) -> Route {
    let q = query.to_lowercase();
    let mut score = 0;
    let mut reasons = Vec::new();

    let words = q.split_whitespace().count();
    if words > 25 {
        score += 1;
        reasons.push(format!("довгий запит ({words} слів)"));
    }
    let hits: Vec<&str> = HARD_WORDS
        .iter()
        .copied()
        .filter(|w| q.contains(w))
        .collect();
    if !hits.is_empty() {
        score += 2;
        reasons.push(format!("слова-маркери: {}", hits.join(", ")));
    }
    let has_math = q.chars().any(|c| c.is_ascii_digit()) && q.chars().any(|c| "+-*/=^".contains(c));
    if has_math {
        score += 2;
        reasons.push("є обчислення".into());
    }
    let questions = q.matches('?').count();
    if questions > 1 {
        score += 1;
        reasons.push(format!("{questions} питання в одному"));
    }
    if q.contains("```") || q.contains("fn ") || q.contains("def ") {
        score += 1;
        reasons.push("є код".into());
    }

    let mut needs_web = false;
    let web_hits: Vec<&str> = WEB_WORDS
        .iter()
        .copied()
        .filter(|w| q.contains(w))
        .collect();
    if !web_hits.is_empty() {
        needs_web = true;
        reasons.push(format!("потрібен пошук: {}", web_hits.join(", ")));
    }
    if q.contains("http://") || q.contains("https://") {
        needs_web = true;
        reasons.push("є посилання".into());
    }

    let complexity = if score >= 2 {
        Complexity::Complex
    } else {
        Complexity::Simple
    };
    Route {
        complexity,
        score,
        reasons,
        needs_web,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_simple_and_complex() {
        assert_eq!(route("Привіт!").complexity, Complexity::Simple);
        assert!(!route("Привіт!").needs_web);
        assert!(route("Яка сьогодні погода в Києві?").needs_web);
        assert!(route("Що тут написано: https://example.com").needs_web);
        assert_eq!(route("Як мене звати?").complexity, Complexity::Simple);
        assert_eq!(
            route("Поясни, чому небо синє").complexity,
            Complexity::Complex
        );
        assert_eq!(
            route("Скільки буде 17*23+4?").complexity,
            Complexity::Complex
        );
    }
}
