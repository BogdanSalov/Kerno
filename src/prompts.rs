//! Правила, які чат дає готовій моделі разом із запитом (`--system` їх замінює).
//!
//! Правила англійською: так MamayLM 12B і Qwen2.5-Coder 7B краще їх тримаються, а мову відповіді
//! задає повідомлення користувача. Перш ніж змінювати текст, порівняйте відповіді до й після
//! (`scripts/bench_chat.py`): дрібне формулювання помітно міняє поведінку малих моделей.

use chrono::NaiveDate;

const CHAT: &str = "\
You are a careful, knowledgeable assistant. Always reply in the language of the user's message.\n\
- If the user sets a format or length, follow it exactly and add nothing else. Answer simple questions directly, without an introduction or numbered steps.\n\
- Calculations, logic puzzles, counting, dates and time: write the steps one by one, check the result against every condition, then give the final answer on the last line. To count letters, list them one by one.\n\
- Never invent facts, plots, people, quotes, functions or links. If you do not clearly remember the book, person or event the user names, reply that you know of no such thing and ask for a source. If the question assumes something false, say so.\n\
- Code must be complete and ready to run: all includes or imports, edge cases such as empty input, one fenced block with the language name. Then explain only what is not obvious, in one to three sentences.";

/// Заголовок фактів пам'яті у запиті. Донавчання LoRA складає запит так само, як чат.
pub(crate) const FACTS: &str = "Що відомо про користувача (згадуй, лише якщо це стосується запиту):\n";

/// Системний промпт чату. Дата змінюється раз на добу, тож кеш діалогу між репліками зберігається.
pub(crate) fn chat(today: NaiveDate) -> String {
    format!("{CHAT}\nToday is {}.", today.format("%A, %-d %B %Y"))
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
        let prompt = chat(NaiveDate::from_ymd_opt(2026, 12, 22).unwrap());
        assert!(prompt.starts_with("You are") && prompt.ends_with("Today is Tuesday, 22 December 2026."), "{prompt}");
        assert!(!prompt.contains("  "), "{prompt}");
        assert!(fits(250, 4096) && !fits(250, 1024));
    }
}
