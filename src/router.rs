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

// ---------------------------------------------------------------- ролі моделей

/// Яка модель відповідає: розмовна чи для коду (див. `[models]` у kerno.toml).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Chat,
    Code,
}

/// Фрази, після яких запит майже напевно про код.
const CODE_PHRASES: &[&str] = &[
    "```",
    "diff --git",
    "+++ b/",
    "--- a/",
    "traceback (most recent call last)",
    "error[e",
    "panicked at",
    "stack trace",
    "виправ тест",
    "виправити тест",
    "тест падає",
    "тести падають",
    "не компілюється",
    "не збирається",
    "помилка компіляції",
    "напиши функцію",
    "напиши скрипт",
    "напиши програму",
    "pull request",
    "code review",
    "рев'ю коду",
    "ревʼю коду",
    "unit test",
    "юніт-тест",
];

/// Слова (за початком), які вказують на код. Кожне дає 1 бал, потрібно 2.
const CODE_WORDS: &[&str] = &[
    "код", "програм", "функці", "метод", "клас", "змінн", "компіл", "рефактор", "баг", "дебаг",
    "тест", "скрипт", "бібліотек", "репозитор", "коміт", "cargo", "rustc", "rust", "python",
    "javascript", "typescript", "java", "golang", "sql", "regex", "json", "yaml", "api",
    "git", "npm", "pip", "docker", "compile", "function", "refactor", "bug", "test", "script",
    "struct", "enum", "trait", "impl", "async", "lambda", "кодування",
];

/// Розширення файлів, після яких запит — про код.
const CODE_EXT: &[&str] = &[
    ".rs", ".py", ".js", ".ts", ".tsx", ".go", ".java", ".kt", ".c", ".cpp", ".h", ".cs", ".rb",
    ".php", ".sh", ".toml", ".yaml", ".yml", ".sql", ".swift",
];

/// Чи запит про код: diff, блок коду, трасування помилки, «виправ тест», назви файлів,
/// або щонайменше два «кодові» слова. `agent_workspace` — агент працює з проєктом коду.
pub fn route_role(text: &str, agent: bool, agent_workspace: bool) -> Role {
    if agent && agent_workspace {
        return Role::Code;
    }
    let t = text.to_lowercase();
    if CODE_PHRASES.iter().any(|p| t.contains(p)) {
        return Role::Code;
    }
    let mut score = 0;
    for w in t.split(|c: char| !(c.is_alphanumeric() || c == '.' || c == '_' || c == '\'' || c == 'ʼ')) {
        let w = w.trim_matches('.');
        if w.is_empty() {
            continue;
        }
        if w.starts_with("кодекс") {
            continue;
        }
        if CODE_EXT.iter().any(|e| w.len() > e.len() && w.ends_with(e)) {
            return Role::Code;
        }
        if w.contains("::") || (w.contains('_') && w.len() > 3 && w.is_ascii()) {
            score += 1;
        }
        if CODE_WORDS.iter().any(|k| w.starts_with(k)) {
            score += 1;
        }
    }
    // Рядки, схожі на код: fn/def/class/let/#include на початку.
    for line in text.lines() {
        let l = line.trim_start();
        if ["fn ", "def ", "class ", "let ", "const ", "#include", "import ", "pub fn", "impl "]
            .iter()
            .any(|p| l.starts_with(p))
            && (l.contains('(') || l.contains('{') || l.contains(':') || l.contains('='))
        {
            return Role::Code;
        }
    }
    if score >= 2 {
        Role::Code
    } else {
        Role::Chat
    }
}

#[cfg(test)]
mod role_tests {
    use super::*;

    #[test]
    fn routes_code_and_chat() {
        for t in [
            "Виправ тест у src/router.rs",
            "чому падає cargo test з помилкою компіляції?",
            "```rust\nfn main() {}\n```",
            "diff --git a/x b/x",
            "напиши функцію на python, яка сортує список",
            "fn add(a: i32) -> i32 { a }",
        ] {
            assert_eq!(route_role(t, false, false), Role::Code, "{t}");
        }
        for t in [
            "Привіт! Як справи?",
            "Розкажи про історію Києва",
            "Що таке Цивільний кодекс України?",
            "Порадь книжку на вихідні",
        ] {
            assert_eq!(route_role(t, false, false), Role::Chat, "{t}");
        }
        assert_eq!(route_role("Привіт", true, true), Role::Code);
        assert_eq!(route_role("Нагадай купити хліб", true, false), Role::Chat);
    }
}
