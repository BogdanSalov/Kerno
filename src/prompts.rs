//! Правила, які чат дає готовій моделі разом із запитом (`--system` їх замінює).
//!
//! Правила англійською: так MamayLM 12B і Qwen2.5-Coder 7B краще їх тримаються, а мову відповіді
//! задає повідомлення користувача. Перш ніж змінювати текст, порівняйте відповіді до й після
//! (`scripts/bench_chat.py`): дрібне формулювання помітно міняє поведінку малих моделей.

use chrono::{DateTime, Local};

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

/// Системний промпт чату. Він не залежить від запитання, тож кеш діалогу між репліками зберігається.
/// `messages` — повідомлення людини від найновішого: код чи команда без кирилиці мови розмови не міняє.
pub(crate) fn chat<'a>(messages: impl IntoIterator<Item = &'a str>) -> String {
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
    format!("{CHAT}\n{reply}")
}

/// Сьогоднішня дата, якщо запит від неї залежить. У кожному запиті вона лише збиває: MamayLM починала
/// з неї розв'язування задачі про вік.
pub(crate) fn date(message: &str, now: DateTime<Local>) -> Option<String> {
    const RELATIVE: &[&str] = &[
        "сьогодн", "завтра", "післязавтра", "вчора", "учора", "дата", "дату", "цього року", "цього тижня", "цього місяця", "який рік", "який зараз рік",
        "яке число", "який день", "до нового року", "today", "tomorrow", "yesterday", "this year", "what day", "what date",
    ];
    let text = message.to_lowercase();
    // «Сьогодні вівторок. Який день…» — умова задачі, а не запитання про справжній день.
    let stated = ["понеділок", "вівторок", "середа", "четвер", "п'ятниця", "п’ятниця", "субота", "неділя"].iter()
        .any(|day| text.contains(&format!("сьогодні {day}")));
    (!stated && RELATIVE.iter().any(|w| text.contains(w))).then(|| format!("Зараз {}.\n", crate::agent::tools::now_line(now)))
}

/// Чи шаблон чату сам додає системний промпт моделі, як у Qwen2.5 («You are Qwen, …»). Модель навчали
/// саме з ним: Qwen2.5-Coder 7B з правилами замість нього відповідала гірше, тому його лишаємо.
/// `rendered` — запит з одного короткого повідомлення користувача.
pub(crate) fn template_has_own(rendered: &str) -> bool {
    rendered.contains("You are ")
}

/// Вбудовані правила займають не більше восьмої частини контексту: у малому вони витіснили б сам діалог.
pub(crate) fn fits(tokens: usize, max_ctx: usize) -> bool {
    tokens <= max_ctx / 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_rules_leave_room_for_the_dialog() {
        let prompt = chat(["Привіт"]);
        assert!(prompt.starts_with("You are") && !prompt.contains("  "), "{prompt}");
        assert!(fits(250, 4096) && !fits(250, 1024));
    }

    #[test]
    fn models_own_system_prompt_is_kept() {
        assert!(template_has_own("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n?<|im_end|>\n"));
        assert!(!template_has_own("<bos><start_of_turn>user\n?<end_of_turn>\n<start_of_turn>model\n"));
    }

    #[test]
    fn date_is_given_only_when_the_request_needs_it() {
        let now = Local::now();
        for asks in ["Який сьогодні день тижня?", "Скільки днів до нового року?", "What day is it today?"] {
            assert!(date(asks, now).is_some_and(|d| d.contains(&now.format("%Y-%m-%d").to_string())), "{asks}");
        }
        for plain in ["Зараз мені 70. Скільки років сестрі?", "Сьогодні вівторок. Який день тижня буде через 100 днів?", "Привіт"] {
            assert!(date(plain, now).is_none(), "{plain}");
        }
    }

    #[test]
    fn reply_language_follows_the_conversation() {
        let reply = |messages: &[&'static str]| {
            let prompt = chat(messages.iter().copied());
            prompt.lines().next_back().unwrap().to_owned()
        };
        assert!(reply(&["Поясни цей код"]).contains("Ukrainian"));
        assert!(reply(&["Скажи это по-русски, съешь ещё"]).contains("Russian"));
        // Вставлена помилка в українській розмові не перемикає мову, а запитання англійською перемикає.
        assert!(reply(&["error[E0308]: mismatched types in this function", "Чому не збирається?"]).contains("Ukrainian"));
        assert!(!reply(&["Why is the sky blue?", "Привіт"]).contains("Ukrainian"));
    }
}
