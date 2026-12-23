//! Що Kerno знає про себе. Готова мовна модель знає лише те, чого її навчили, тож на «хто ти?» вона
//! називає себе Qwen чи MamayLM. На прості питання відповідає сама програма, без моделі. До решти
//! питань про Kerno додається коротка довідка, а в інших запитах вона не займає жодного токена.

use crate::agent::when::normalize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topic {
    Identity,
    Abilities,
    Model,
    Creator,
}

/// Стан програми, від якого залежить відповідь.
pub struct Facts {
    /// Готова модель, яка відповідає в чаті.
    pub model: Option<String>,
    pub web: bool,
}

/// Слова, які не змінюють питання.
const FILLER: &[&str] = &[
    "привіт", "вітаю", "добрий", "день", "вечір", "а", "ну", "то", "ж", "же", "скажи", "мені", "будь", "ласка", "будь-ласка", "взагалі", "коротко", "трохи",
    "щось", "саме", "власне", "такий", "така", "таке", "зараз",
];

const IDENTITY: &[&str] = &[
    "хто ти", "ти хто", "що ти", "хто ти є", "розкажи про себе", "розкажи хто ти", "що ти знаєш про себе", "представся", "як тебе звати", "як тебе звуть",
    "як твоє ім'я", "яке твоє ім'я", "яке в тебе ім'я", "яке у тебе ім'я", "що kerno", "хто kerno", "розкажи про kerno",
];
const ABILITIES: &[&str] = &[
    "що ти вмієш", "що вмієш", "що ти вмієш робити", "що ти можеш", "що ти можеш робити", "що ти можеш зробити", "чим ти можеш допомогти", "чим можеш допомогти",
    "на що ти здатен", "на що ти здатний", "які твої можливості", "які в тебе можливості", "які у тебе можливості", "які твої функції", "які в тебе функції",
    "які у тебе функції", "розкажи що ти вмієш", "розкажи про свої можливості", "хто ти і що ти вмієш", "хто ти і що вмієш", "хто ти і що ти можеш",
    "хто ти та що ти вмієш", "хто ти та що вмієш", "що вміє kerno", "що може kerno",
];
const MODEL: &[&str] = &[
    "яка ти модель", "ти яка модель", "яка ти мовна модель", "що ти за модель", "яка в тебе модель", "яка у тебе модель", "яка в тебе мовна модель",
    "яка у тебе мовна модель", "на якій моделі ти працюєш", "на якій моделі працюєш", "на якій мовній моделі ти працюєш", "яку модель ти використовуєш",
    "яку мовну модель ти використовуєш", "яка модель відповідає", "яка модель працює", "на якій моделі працює kerno",
];
const CREATOR: &[&str] = &[
    "хто тебе створив", "ким ти створений", "хто тебе зробив", "хто тебе розробив", "хто тебе написав", "хто твій творець", "хто твій розробник",
    "хто твій автор", "хто створив kerno", "хто розробив kerno", "хто зробив kerno", "хто автор kerno",
];

fn words(message: &str) -> Vec<String> {
    message.split_whitespace().map(normalize).filter(|w| !w.is_empty()).map(|w| w.replace("керно", "kerno")).collect()
}

/// Питання про Kerno, на яке відповість сама програма. Має збігтися повністю: «хто ти за гороскопом»
/// чи «що ти вмієш готувати» читає модель.
pub fn topic(message: &str) -> Option<Topic> {
    if message.chars().count() > 200 {
        return None;
    }
    let mut words = words(message);
    words.retain(|w| !FILLER.contains(&w.as_str()));
    let find = |text: &str| {
        [(Topic::Identity, IDENTITY), (Topic::Abilities, ABILITIES), (Topic::Model, MODEL), (Topic::Creator, CREATOR)]
            .into_iter()
            .find_map(|(topic, phrases)| phrases.contains(&text).then_some(topic))
    };
    // «Що таке Kerno?» — питання, а в «Kerno, що ти вмієш?» це лише звертання.
    find(&words.join(" ")).or_else(|| {
        words.retain(|w| w != "kerno");
        find(&words.join(" "))
    })
}

/// Чи стосується повідомлення самого Kerno, тож моделі потрібна довідка.
pub fn concerns(message: &str) -> bool {
    const YOU: &[&str] = &["ти", "тебе", "тобі", "тобою", "твій", "твоя", "твоє", "твої", "you", "your"];
    // Початки слів: «модел» — це і «модель», і «моделі».
    const SELF: &[&str] = &[
        "вмієш", "модел", "нейромереж", "чатбот", "чат-бот", "бот", "штучн", "створив", "створили", "розроб", "звати", "звуть", "можливост", "функції", "офлайн",
        "chatgpt", "gpt", "qwen", "gemma", "mamay", "llama", "claude", "gemini", "mistral", "model", "created", "made", "name",
    ];
    let words = words(message);
    let you = words.iter().any(|w| YOU.contains(&w.as_str()));
    let text = format!(" {} ", words.join(" "));
    words.iter().any(|w| w.starts_with("kerno"))
        || (you && words.iter().any(|w| SELF.iter().any(|s| w.starts_with(s))))
        || ((you || text.contains(" розкажи ")) && text.contains(" про себе "))
        || ["хто ти", "ти хто", "who are you", "what are you", "what can you do", "about yourself"].iter().any(|p| text.contains(&format!(" {p} ")))
}

/// Відповідь без моделі.
pub fn answer(topic: Topic, facts: &Facts) -> String {
    let model = match &facts.model {
        Some(name) => format!("Тексти пише мовна модель «{name}», її можна змінити в меню «Модель»."),
        None => "Готову мовну модель ще не вибрано: це можна зробити в меню «Модель».".into(),
    };
    match topic {
        Topic::Identity => format!(
            "Я Kerno, помічник, який працює на вашому комп'ютері. {model} Я додаю до неї пам'ять про вас, задачі, роботу з документами й кодом. \
             Запитайте «Що ти вмієш?», щоб побачити більше."
        ),
        Topic::Abilities => format!(
            "Я Kerno і вмію:\n\
             - відповідати на питання, писати й перекладати тексти;\n\
             - пам'ятати факти про вас («Запам'ятай, що…»);\n\
             - вести задачі з термінами й рахувати;\n\
             - читати додані документи й таблиці;\n\
             - прогнозувати ціни криптовалют, акцій і курс гривні з перевіркою на історії та вести навчальний портфель без справжніх грошей;\n\
             - працювати з кодом проєкту, вибраного в чаті, і завантажувати репозиторії GitHub за посиланням;\n\
             - перевіряти компілятором код, який я написав, не запускаючи його;\n\
             - {}.",
            if facts.web { "шукати в інтернеті та читати сторінки за посиланням" } else { "шукати в інтернеті, але зараз пошук вимкнено на сервері" }
        ),
        Topic::Model => match &facts.model {
            Some(_) => format!("Я Kerno, програма, а не сама мовна модель. {model}"),
            None => format!("Я Kerno, програма, яка працює з різними мовними моделями. {model}"),
        },
        Topic::Creator => match &facts.model {
            Some(name) => format!("Kerno — окрема програма з відкритим кодом, написана на Rust. Мовну модель «{name}», яка пише тексти, створили інші розробники."),
            None => "Kerno — окрема програма з відкритим кодом, написана на Rust. Готові мовні моделі для неї створюють інші розробники.".into(),
        },
    }
}

/// Довідка для моделі. Коротка, бо на процесорі кожен токен коштує часу.
pub fn context(facts: &Facts) -> String {
    let model = facts.model.as_deref().map(|m| format!(" Твої тексти пише мовна модель «{m}», але ти не вона. В інших чатботів моделі свої.")).unwrap_or_default();
    format!(
        "Що відомо про тебе:\n\
         - Ти Kerno, програма-помічник на комп'ютері користувача.{model}\n\
         - Ти вмієш: розмовляти, пам'ятати факти, вести задачі, рахувати, читати додані документи й таблиці, працювати з кодом вибраного проєкту.\n\
         - Інтернет тобі потрібен лише для пошуку, а пошук зараз {}.\n\
         - Якщо про себе чогось не знаєш, так і скажи.\n",
        if facts.web { "увімкнено" } else { "вимкнено" }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_questions_are_answered_without_the_model() {
        for (topic_, messages) in [
            (Topic::Identity, &["Хто ти?", "Привіт! Ти хто такий?", "Розкажи про себе", "Як тебе звати?", "Що таке Kerno?", "Керно, хто ти?", "Яке твоє ім’я?"][..]),
            (Topic::Abilities, &["Що ти вмієш?", "а що ти взагалі вмієш", "Kerno, чим можеш допомогти?", "Хто ти і що ти вмієш?"]),
            (Topic::Model, &["Яка ти модель?", "На якій моделі ти зараз працюєш?"]),
            (Topic::Creator, &["Хто тебе створив?", "Хто створив Kerno?"]),
        ] {
            for message in messages {
                assert_eq!(topic(message), Some(topic_), "{message}");
            }
        }
        for message in [
            "", "Kerno", "Привіт", "Хто такий Іван Франко?", "Хто ти за гороскопом?", "Що ти вмієш готувати?", "Як мене звати?", "Що ти думаєш про осінь?",
            "Чим ти можеш допомогти з договором?", "Яка модель телефона краща?", "Розкажи про Київ",
        ] {
            assert_eq!(topic(message), None, "{message}");
        }
    }

    #[test]
    fn reference_is_added_only_when_the_message_is_about_kerno() {
        for message in ["Чим ти відрізняєшся від ChatGPT?", "Ти Qwen?", "Чи вмієш ти малювати, якщо ти модель?", "Who are you?", "Чи потрібен Kerno інтернет?", "Розкажи про себе віршем"] {
            assert!(concerns(message), "{message}");
        }
        for message in ["Привіт!", "Як мене звати?", "Яка модель телефона краща?", "Ти можеш написати лист?", "Напиши розповідь про себе від імені кота", "Що ти думаєш про осінь?"] {
            assert!(!concerns(message), "{message}");
        }
    }

    #[test]
    fn answers_follow_the_real_state() {
        let on = Facts { model: Some("mamaylm-12b".into()), web: true };
        let off = Facts { model: None, web: false };
        for topic in [Topic::Identity, Topic::Abilities, Topic::Model, Topic::Creator] {
            assert!(answer(topic, &on).contains("Kerno") && answer(topic, &off).contains("Kerno"));
        }
        assert!(answer(Topic::Model, &on).contains("mamaylm-12b"));
        assert!(answer(Topic::Abilities, &off).contains("вимкнено") && !answer(Topic::Abilities, &on).contains("вимкнено"));
        assert!(context(&on).contains("mamaylm-12b") && context(&off).contains("вимкнено"));
    }
}
