//! Правила, які чат дає готовій моделі разом із запитом (`--system` їх замінює).
//!
//! Правила англійською: так MamayLM 12B і Qwen2.5-Coder 7B краще їх тримаються, а мову відповіді
//! задає повідомлення користувача. Перш ніж змінювати текст, порівняйте відповіді до й після
//! (`scripts/bench_chat.py`): дрібне формулювання помітно міняє поведінку малих моделей.

use chrono::NaiveDate;

const CHAT: &str = "\
You are a careful, knowledgeable assistant.\n\
- Calculations, logic puzzles, counting, dates and time: write the steps one by one, check the result against every condition of the question, then give the final answer on the last line. To count letters, list them one by one.\n\
- Never invent facts, plots, people, quotes, functions or links. If you are not sure that the book, person, event or function the user names exists, do not describe it: say plainly that you do not know of it. If the question assumes something false, say so.\n\
- When the user sets a format or length, output exactly that and nothing else. Answer simple factual questions directly, without an introduction.\n\
- For code, first state the algorithm in one or two sentences, then write one fenced block with the language name. The code must be complete and ready to run: all includes or imports, and explicit handling of empty input. After it explain only what is not obvious, in one to three sentences.";

/// Заголовок фактів пам'яті у запиті. Донавчання LoRA складає запит так само, як чат.
pub(crate) const FACTS: &str = "Що відомо про користувача (згадуй, лише якщо це стосується запиту):\n";

/// Мова повідомлення, якщо її видно з літер. Назвати мову прямо надійніше, ніж просити «мовою
/// користувача»: MamayLM пояснювала код болгарською.
pub(crate) fn language(text: &str) -> Option<&'static str> {
    let has = |letters: &str| text.chars().any(|c| letters.contains(c));
    if has("іїєґІЇЄҐ") {
        Some("Ukrainian")
    } else if has("ыэёъЫЭЁЪ") {
        Some("Russian")
    } else {
        text.chars().any(|c| ('\u{400}'..='\u{4ff}').contains(&c)).then_some("Ukrainian")
    }
}

/// Системний промпт чату. Дата змінюється раз на добу, тож кеш діалогу між репліками зберігається.
/// `messages` — повідомлення людини від найновішого: код чи команда без кирилиці мови розмови не міняє.
pub(crate) fn chat<'a>(today: NaiveDate, messages: impl IntoIterator<Item = &'a str>) -> String {
    let mut messages = messages.into_iter().peekable();
    // Кілька слів латинкою — це вже запит іншою мовою, а не вставлена команда чи помилка.
    let latin = messages.peek().is_some_and(|m| {
        language(m).is_none() && m.split_whitespace().count() >= 4 && !m.contains(|c| "\n`:;{}=()/".contains(c))
    });
    let language = if latin { None } else { messages.find_map(language) };
    let reply = match language {
        Some(name) => format!("Reply in {name}, the language of the user's message, including explanations around code."),
        None => "Reply in the language of the user's message.".into(),
    };
    format!("{CHAT}\n{reply}\nToday is {}.", today.format("%A, %-d %B %Y"))
}

/// Вбудовані правила займають не більше восьмої частини контексту: у малому вони витіснили б сам діалог.
pub(crate) fn fits(tokens: usize, max_ctx: usize) -> bool {
    tokens <= max_ctx / 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_rules_know_the_date_and_leave_room_for_the_dialog() {
        let prompt = chat(NaiveDate::from_ymd_opt(2026, 12, 22).unwrap(), ["Привіт"]);
        assert!(prompt.starts_with("You are") && prompt.ends_with("Today is Tuesday, 22 December 2026."), "{prompt}");
        assert!(!prompt.contains("  "), "{prompt}");
        assert!(fits(250, 4096) && !fits(250, 1024));
    }

    #[test]
    fn reply_language_follows_the_conversation() {
        let reply = |messages: &[&'static str]| {
            let prompt = chat(NaiveDate::MIN, messages.iter().copied());
            prompt.lines().rev().nth(1).unwrap().to_owned()
        };
        assert!(reply(&["Поясни цей код"]).contains("Ukrainian"));
        assert!(reply(&["Скажи это по-русски, съешь ещё"]).contains("Russian"));
        // Вставлена помилка в українській розмові не перемикає мову, а запитання англійською перемикає.
        assert!(reply(&["error[E0308]: mismatched types in this function", "Чому не збирається?"]).contains("Ukrainian"));
        assert!(!reply(&["Why is the sky blue?", "Привіт"]).contains("Ukrainian"));
    }
}
