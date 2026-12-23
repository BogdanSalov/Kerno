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
    pub web: WebNeed,
}

/// Чи потрібен запиту інтернет. Прапорець «Пошук в інтернеті» лише дозволяє пошук, а вирішує роутер.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum WebNeed {
    /// Розмова, прохання щось запам'ятати, написати чи порахувати, питання про самого користувача.
    No,
    /// Питання про факт: пошук зробить відповідь надійнішою, якщо людина його дозволила.
    Useful,
    /// У повідомленні є посилання: читаємо саме його, без пошуку.
    Link,
    /// Свіжі дані або пряме прохання пошукати.
    Needed,
}

/// Пряме прохання пошукати.
const SEARCH_WORDS: &[&str] = &["пошукай", "загугли", "погугли", "в інтернеті", "у інтернеті", "в мережі", "search the web", "google"];

/// Відповідь на таке швидко старіє.
const FRESH_WORDS: &[&str] = &[
    "новин", "погод", "прогноз", "курс валют", "курс долар", "курс євро", "курс гривні", "курс біткоїн", "ціна ", "ціни ", "скільки коштує", "хто виграв",
    "розклад", "news", "latest", "weather", "price",
];

/// Ці слова просять свіжих даних лише в питанні: «я сьогодні втомився» шукати не треба.
const NOW_WORDS: &[&str] = &["сьогодні", "зараз", "поточн", "останні", "свіж", "today", "current"];

const FACT_WORDS: &[&str] = &["коли", "хто", "де", "скільки", "який", "яка", "яке", "які", "якого", "якому", "якій", "що", "when", "who", "where", "which", "what", "how many"];

/// Робота з текстом, який уже є в людини або якого ще немає.
const WRITING: &[&str] = &["переклади", "виправ", "напиши", "склади", "придумай", "перефразуй", "скороти", "перекажи", "порадь", "translate", "write", "fix"];

const ABOUT_CHAT: &[&str] = &[
    "я", "мене", "мені", "мій", "моя", "моє", "мої", "моїх", "мого", "моєї", "ти", "тебе", "тобі", "твій", "твоя", "твоє", "твої", "ми", "нас", "ви", "вас", "i", "my", "me", "you", "your",
];

pub fn web_need(query: &str) -> WebNeed {
    let words: Vec<String> = query.split_whitespace().map(crate::agent::when::normalize).filter(|w| !w.is_empty()).collect();
    let text = format!(" {} ", words.join(" "));
    // Початок слова: «погод» не має збігтися з «нагодуй», а «google» — з адресою.
    let has = |options: &[&str]| options.iter().any(|w| text.contains(&format!(" {w}")));
    if words.first().is_some_and(|w| w.starts_with("запам'ятай") || w == "запамятай" || w == "remember") {
        return WebNeed::No;
    }
    if has(SEARCH_WORDS) {
        return WebNeed::Needed;
    }
    if query.contains("http://") || query.contains("https://") {
        return WebNeed::Link;
    }
    // Про себе Kerno знає сам, в інтернеті цього немає.
    if crate::about::topic(query).is_some() {
        return WebNeed::No;
    }
    // «Перекажи сюжет «Тигроловів»» — теж питання про факт, хоч і без знака питання.
    if !has(FRESH_WORDS) && !has(NOW_WORDS) && crate::knowledge::subject(query).is_some() {
        return WebNeed::Useful;
    }
    let first = words.first().map(String::as_str).unwrap_or_default();
    let personal = words.iter().any(|w| ABOUT_CHAT.contains(&w.as_str()));
    let asks = query.contains('?') || words.iter().take(3).any(|w| FACT_WORDS.contains(&w.as_str())) || text.contains(" how many ");
    let work = WRITING.iter().any(|w| first.starts_with(w)) || route_role(query, false, false) == Role::Code;
    // «Мене звати Богдан, мені подобається прогноз погоди» — розповідь про себе, а не запит.
    if work || (personal && !asks) {
        return WebNeed::No;
    }
    if has(FRESH_WORDS) {
        return WebNeed::Needed;
    }
    let lookup = ["знайди", "search", "find"].contains(&first);
    if personal || !(asks || lookup) {
        return WebNeed::No;
    }
    if lookup || has(NOW_WORDS) {
        return WebNeed::Needed;
    }
    let concept = ["що таке", "що означає", "що значить", "що робити", "що краще", "what is a ", "what does", "how to"].iter().any(|p| text.starts_with(&format!(" {p}")));
    let small_talk = ["як справи", "що нового", "що робиш", "хто там"].iter().any(|p| text.contains(p));
    let fact = words.iter().take(3).any(|w| FACT_WORDS.contains(&w.as_str())) || text.contains(" how many ");
    let sum = text.contains(" скільки буде ");
    if !fact || crate::about::concerns(query) || concept || small_talk || sum || crate::agent::dispatch::is_follow_up(query) {
        return WebNeed::No;
    }
    WebNeed::Useful
}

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

    let web = web_need(query);
    match web {
        WebNeed::No => {}
        WebNeed::Useful => reasons.push("питання про факт".into()),
        WebNeed::Link => reasons.push("є посилання".into()),
        WebNeed::Needed => reasons.push("потрібен пошук".into()),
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
        needs_web: matches!(web, WebNeed::Link | WebNeed::Needed),
        web,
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

    #[test]
    fn search_starts_only_when_the_message_needs_it() {
        for (need, messages) in [
            (WebNeed::No, &[
                "запам'ятай що я живу в Дніпрі мені 25 років і мене звати Богдан", "Запам’ятай, що сьогодні я купив новий ноутбук за 30000",
                "Привіт!", "Привіт, як справи?", "Дякую", "Як мене звати?", "Скільки мені років?", "Де я живу?", "Хто ти?", "Хто створив Kerno?", "Хто головний розробник Kerno?", "Я сьогодні дуже втомився",
                "Напиши вірш про зиму", "Переклади англійською: яка сьогодні погода", "Поясни, чому небо синє", "Що таке рекурсія?", "Скільки буде 17*23+4?",
                "Виправ помилку компіляції в main.rs", "А в якому році?", "Мене звати Богдан, мені 25 років",
            ][..]),
            (WebNeed::Useful, &[
                "Коли коронували Вільгельма Завойовника королем Англії", "Хто написав «Тіні забутих предків»?", "Скільки людей живе у Львові?", "Яка висота Говерли?",
                "Перекажи сюжет роману «Тигролови»", "Розкажи про битву під Берестечком",
            ]),
            (WebNeed::Needed, &[
                "яка сьогодні погода", "Яка погода у мене в місті?", "Пошукай рецепт борщу", "Які останні новини?", "Курс долара", "Знайди розклад потягів Дніпро — Київ",
                "Скільки коштує iPhone 17?", "Хто зараз президент Франції?",
            ]),
            (WebNeed::Link, &["Перекажи https://example.com/page"]),
        ] {
            for message in messages {
                assert_eq!(web_need(message), need, "{message}");
            }
        }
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
