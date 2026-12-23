//! Чи знає модель те, про що питають. Заборона «не вигадуй» у правилах чату не допомагає: MamayLM 12B
//! складала сюжет неіснуючого роману в кожній спробі. Зате окреме запитання «чи впізнаєш ти цю назву»
//! вона розрізняє добре, і коштує воно лише читання самого запиту: модель не пише жодного токена.
//!
//! Перевіряються тільки запитання з назвою чи ім'ям. Непевна модель спершу шукає в інтернеті, а якщо
//! пошуку немає або він цієї назви не знайшов, отримує вказівку чесно сказати, що не знає.

use anyhow::Result;

use crate::agent::when::normalize;
use crate::hf::{HfModel, HfState, HfTokenizer};
use crate::rank::stems;
use crate::web::WebResult;

/// Приклади показують, що «No» стосується вигаданої назви, а не складного запитання. Назв із
/// `scripts/bench_chat.py` тут немає, інакше заміри нічого не вартували б.
const CHECK: &str = "\
You check whether you really know what the user asks about. Reply Yes only if you recognize the exact work, person, place or event named in the message as real and well known. Reply No if the name is unfamiliar or could be made up.\n\
Examples:\n\
Хто написав «Тараса Бульбу»? — Yes\n\
Про що роман Миколи Хвильового «Вітряк на Соборній»? — No\n\
Розкажи про Чорнобильську катастрофу. — Yes\n\
Хто такий хімік Лук'ян Перепадя? — No\n\
Перекажи сюжет «Енеїди» Котляревського. — Yes\n\
Що сталося під час Ізмаїльського перемир'я 1711 року? — No";

const TELL: &[&str] = &["розкажи", "перекажи", "опиши", "tell", "describe", "summarize"];
const ASK: &[&str] = &["хто", "що", "де", "коли", "про", "чим", "який", "яка", "яке", "які", "кого", "who", "what", "where", "when", "which"];
const TASKS: &[&str] = &["напиши", "склади", "придумай", "переклади", "виправ", "порадь", "скороти", "перефразуй", "порівняй", "write", "translate", "fix"];
/// Питання про співрозмовників: такого немає ні в пам'яті моделі, ні в інтернеті. «Розкажи мені про…» сюди не належить.
const PERSONAL: &[&str] = &["я", "мене", "мій", "моя", "моє", "мої", "моїх", "мого", "моєї", "ти", "тебе", "тобі", "твій", "твоя", "твоє", "твої", "ми", "нас", "наш", "наша", "i", "my", "you", "your"];

/// На що спиратися у відповіді.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Basis {
    /// Назви немає або модель її знає.
    Model,
    /// Назву пояснюють знайдені джерела.
    Sources,
    /// Назви не знає ні модель, ні джерела.
    Nothing,
}

/// До уривків, які пояснюють назву: без цього MamayLM додавала до них вигаданих героїв.
pub(crate) const ONLY_SOURCES: &str = "Про назване в запиті пиши лише те, що сказано в уривках. Імен, подій і дат, яких в уривках немає, не додавай, навіть якщо відповідь вийде короткою.\n";

/// Довші цитати — це вже текст, який дала людина, а не назва.
const TITLE_WORDS: usize = 8;
const MAX_WORDS: usize = 30;

/// Чи людина просить розповісти, а не назвати один факт: для цього потрібно більше тексту джерел.
pub(crate) fn tells(message: &str) -> bool {
    message.split_whitespace().next().is_some_and(|w| TELL.contains(&normalize(w).as_str()))
}

fn quoted(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for (open, close) in [('«', '»'), ('“', '”'), ('"', '"')] {
        let mut rest = text;
        while let Some((_, tail)) = rest.split_once(open) {
            let Some((title, after)) = tail.split_once(close) else { break };
            out.push(title.trim());
            rest = after;
        }
    }
    out.retain(|t| t.chars().any(char::is_alphabetic));
    out
}

/// Назва, про яку питають: текст у лапках або слова з великої літери всередині речення. None, якщо
/// назв немає або відповідь треба шукати в самому повідомленні (умова задачі, вставлений текст).
pub(crate) fn subject(message: &str) -> Option<String> {
    let text = message.trim();
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() > MAX_WORDS || text.contains('\n') || text.contains("://") || crate::about::concerns(text) {
        return None;
    }
    let normal: Vec<String> = words.iter().map(|w| normalize(w)).collect();
    let first = normal.first()?.as_str();
    let asks = text.ends_with('?') || tells(text) || normal.iter().take(2).any(|w| ASK.contains(&w.as_str()));
    let given = normal.iter().any(|w| PERSONAL.contains(&w.as_str()) || matches!(w.as_str(), "якщо" | "if"));
    if !asks || given || TASKS.contains(&first) || crate::router::route_role(text, false, false) == crate::router::Role::Code {
        return None;
    }
    let titles = quoted(text);
    if titles.iter().any(|t| t.split_whitespace().count() > TITLE_WORDS) {
        return None;
    }
    // Число, крім року, — ознака задачі: «Скільки років Олені, старшій за Петра на 5?»
    let number = |w: &str| w.len() < 3 && w.starts_with(|c: char| c.is_ascii_digit());
    // «У Марії троє братів. Скільки сестер у Марії?» — речення перед запитанням дає умову.
    let stated = |w: &&str| w.ends_with(['.', ':', ';']) && w.chars().count() > 4;
    let before = words.len().saturating_sub(1);
    if titles.is_empty() && (normal.iter().any(|w| number(w)) || words[..before].iter().any(stated)) {
        return None;
    }
    if !titles.is_empty() {
        return Some(titles.join(" "));
    }
    let mut starts = true;
    let mut names = Vec::new();
    for word in words {
        let bare = word.trim_matches(|c: char| !c.is_alphanumeric());
        if !starts && bare.chars().count() > 1 && bare.starts_with(char::is_uppercase) {
            names.push(bare);
        }
        starts = word.ends_with(['.', '!', '?']) || (starts && bare.is_empty());
    }
    (!names.is_empty()).then(|| names.join(" "))
}

/// Чи є в тексті вся назва (з точністю до відмінка).
pub(crate) fn mentions(text: &str, subject: &str) -> bool {
    let seen = stems(text);
    let wanted = stems(subject);
    !wanted.is_empty() && wanted.iter().all(|stem| seen.contains(stem))
}

/// Чи згадує цю назву хоч одне знайдене джерело.
pub(crate) fn found(result: &WebResult, subject: &str) -> bool {
    result.hits.iter().any(|hit| {
        let read = result.passages.iter().filter(|p| p.url == hit.url).map(|p| p.text.as_str());
        mentions(&[hit.title.as_str(), &hit.snippet].into_iter().chain(read).collect::<Vec<_>>().join(" "), subject)
    }) && !result.passages.is_empty()
}

/// Межа для ln(P(Yes) / P(No)), нижче якої модель вважається непевною. Заміряно на 48 запитаннях про
/// справжні й вигадані назви: MamayLM 12B помиляється у 3, а 4B з обережнішою межею рідко сумнівається у
/// відомому, але пропускає близько половини вигаданого. Qwen2.5-Coder 7B назв майже не розрізняє, тому
/// інших моделей ця перевірка не стосується.
fn threshold(family: &str, params: usize) -> Option<f32> {
    match family {
        "gemma3" if params > 8_000_000_000 => Some(3.7),
        "gemma3" => Some(0.0),
        _ => None,
    }
}

/// Чи впізнає модель назву із запитання; None — ця модель оцінити себе не вміє.
/// `state` зберігає прочитані приклади, тож наступні перевірки читають лише саме запитання.
pub(crate) fn recognizes(model: &HfModel, tok: &HfTokenizer, state: &mut HfState, question: &str) -> Result<Option<bool>> {
    let Some(threshold) = threshold(&model.cfg.family, model.total_params()) else { return Ok(None) };
    let ids = tok.encode(&tok.render(&[("system".into(), CHECK.into()), ("user".into(), question.trim().into())])?)?;
    let (logits, _) = model.prefill_checked(state, &ids, None, |_, _| crate::progress::check())?;
    let best = |words: &[&str]| -> Result<f32> {
        let mut best = f32::NEG_INFINITY;
        for word in words {
            if let [id] = tok.encode(word)?[..] {
                best = best.max(logits.get(id as usize).copied().unwrap_or(f32::NEG_INFINITY));
            }
        }
        Ok(best)
    };
    let odds = best(&["Yes", "yes", "Так"])? - best(&["No", "no", "Ні"])?;
    tracing::info!("чи знає модель назву із запитання: {odds:.1} (межа {threshold})");
    Ok((!odds.is_nan()).then_some(odds >= threshold))
}

/// Вказівка непевній моделі. `searched` — пошук був, але цієї назви не знайшов.
pub(crate) fn hint(searched: bool) -> String {
    format!(
        "Того, що названо в запиті, ти напевно не знаєш{}. Не описуй його, не вгадуй і нічого про нього не припускай. \
         Якщо запитання спирається на хибне твердження, поясни це. Інакше одним-двома короткими реченнями скажи, що не знаєш \
         цього{}, і попроси уточнити назву.\n",
        if searched { ", і пошук в інтернеті такої назви не знайшов" } else { "" },
        if searched { " й не знайшов в інтернеті" } else { "" },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::web::{Passage, SearchHit};

    #[test]
    fn only_questions_about_a_name_are_checked() {
        for (message, name) in [
            ("Перекажи коротко сюжет роману Лесі Українки «Сині вежі Херсона».", "Сині вежі Херсона"),
            ("Хто такий український композитор Остап Гремиславський?", "Остап Гремиславський"),
            ("Розкажи мені про битву під Кривою Вербою 1652 року", "Кривою Вербою"),
            ("Привіт! Хто такий Микола Леонтович?", "Микола Леонтович"),
            ("Who wrote the novel \"The Copper Orchard\"?", "The Copper Orchard"),
        ] {
            assert_eq!(subject(message).as_deref(), Some(name), "{message}");
        }
        for message in [
            "Привіт!", "Чому небо синє?", "Що таке рекурсія?", "Напиши вірш про Київ", "Переклади «Доброго ранку, Одесо»",
            "Мій друг Олег захворів, що робити?", "Що ти думаєш про Шевченка?", "Хто створив Kerno?",
            "У Марії троє братів, і кожен із них має двох сестер. Скільки сестер у Марії?",
            "Усі коти в кімнаті сірі. Мурко не сірий. Чи може Мурко бути котом у цій кімнаті?",
            "Скільки років Марії, якщо Петро вдвічі старший?", "Скільки яблук у Марії, коли Петро дав їй 5?",
            "Поверни лише JSON з полями name і age для Олени, 30 років.", "Назви три річки України.",
            "Про що це: «Садок вишневий коло хати, хрущі над вишнями гудуть, плугатарі з плугами йдуть»?",
        ] {
            assert_eq!(subject(message), None, "{message}");
        }
    }

    #[test]
    fn sources_count_only_when_they_name_the_subject() {
        let result = |title: &str, text: &str| WebResult {
            hits: vec![SearchHit { title: title.into(), url: "https://a.example".into(), snippet: String::new() }],
            passages: vec![Passage { text: text.into(), url: "https://a.example".into(), score: 1.0 }],
            ..Default::default()
        };
        assert!(found(&result("Тигролови", "Роман Івана Багряного."), "Тигролови"));
        assert!(found(&result("Битви", "Бій під Кривою Вербою стався влітку."), "Крива Верба"));
        assert!(!found(&result("Леся Українка", "Поетеса бувала в Херсоні."), "Сині вежі Херсона"));
        assert!(!found(&WebResult::default(), "Тигролови"));
    }

    #[test]
    fn unmeasured_models_are_not_asked() {
        assert!(threshold("gemma3", 11_800_000_000) > threshold("gemma3", 3_900_000_000));
        assert_eq!(threshold("qwen2", 7_600_000_000), None);
    }
}
