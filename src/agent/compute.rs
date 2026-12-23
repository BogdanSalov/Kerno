//! Точні обчислення в чаті: модель не рахує сама, а пише програму, Kerno її виконує
//! ([`super::python`]) і показує надруковане як відповідь. Числа модель не переписує, тож помилитися
//! в них після обчислення вже ніде, а другого проходу моделі не треба.

use std::sync::LazyLock;

use regex::Regex;

use super::python::{Failure, Python};
use super::save::code_blocks;
use crate::router::{route_role, Role};

/// Скільки разів модель виправляє програму після помилки.
const MAX_FIXES: usize = 2;
const MAX_TEXT: usize = 6000;
/// Підпис під відповіддю; за ним у розмові впізнається попереднє обчислення.
const PROGRAM: &str = "Як пораховано:\n```python\n";

/// Прямі прохання порахувати.
const COUNT: &[&str] = &["обчисл", "порахуй", "порахува", "підрахуй", "розрахуй", "розрахува", "вирахуй", "calculate", "compute", "evaluate"];
/// Прохання, які стають обчисленням лише разом із темою: «знайди похідну», але не «знайди ресторан».
const FIND: &[&str] = &[
    "знайди", "знайти", "визнач", "розв'яж", "розвяж", "побудуй", "побудува", "намалюй", "накресли", "зобрази", "переведи", "перевести", "конвертуй", "спрости",
    "продиференці", "проінтегр", "дай", "покажи", "find", "solve", "plot", "draw", "convert", "simplify", "integrate", "differentiate",
];
const TOPICS: &[&str] = &[
    // математика
    "похідн", "інтеграл", "рівнян", "нерівн", "систему рівнян", "корен", "корін", "границ", "матриц", "визначник", "логарифм", "факторіал", "дільник", "прост",
    "площ", "об'єм", "периметр", "гіпотенуз", "синус", "косинус", "derivative", "integral", "equation", "roots", "matrix", "determinant", "area", "volume",
    // статистика
    "середн", "медіан", "мод", "дисперс", "відхилен", "кореляц", "регрес", "квартил", "перцентил", "ймовірн", "імовірн", "довірч", "розподіл", "вибірк",
    "average", "mean", "median", "variance", "deviation", "correlation", "regression", "probability",
    // гроші й величини
    "відсот", "процент", "кредит", "депозит", "платіж", "швидк", "відстан", "прискор", "сил", "енерг", "потужн", "тиск", "густин", "концентрац", "мас",
    "percent", "interest", "speed", "distance", "energy", "force",
];
const CHARTS: &[&str] = &["графік", "гістограм", "діаграм", "chart", "graph", "plot", "histogram"];
/// Питання про кількість.
const AMOUNT: &[&str] = &["скільки", "яка", "який", "яке", "які", "чому дорівнює", "how many", "how much", "what is"];
/// Одиниці, які переводять одну в одну.
const UNITS: &[&str] = &[
    "км", "м", "см", "мм", "кг", "г", "мг", "т", "л", "мл", "га", "км/год", "м/с", "°c", "°f", "градус", "миль", "миля", "милі", "фут", "дюйм", "фунт",
    "гриве", "грн", "долар", "євро", "ват", "квт", "джоул", "кал", "ккал", "паскал", "бар", "моль", "секунд", "хвилин", "годин", "km", "kg", "lb", "miles", "feet", "inches",
];
const NUMBERS: &[&str] = &[
    "два", "дві", "двох", "три", "трьох", "чотири", "чотирьох", "п'ять", "шість", "сім", "вісім", "дев'ять", "десять", "двадцять", "тридцять", "сорок", "сто", "двісті",
    "тисяча", "половина", "половину", "третина", "третину", "чверть", "вдвічі", "удвічі", "втричі", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
];
/// «У 3 реченнях» — вимога до відповіді, а не величина. Через таке число модель рахувала б факт, якого не знає.
const FORMAT: &[&str] = &["речен", "слів", "слова", "рядк", "абзац", "пункт", "приклад", "варіант", "книж", "фільм", "порад", "sentence", "word", "line", "paragraph", "example", "point"];
const STATISTICS: &[&str] = &["відхилен", "дисперс", "вибірк", "похибк", "довірч", "deviation", "variance", "sample", "standard error"];
/// Розмова про поняття, а не приклад.
const CONCEPT: &[&str] = &["що таке", "що означає", "поясни", "чому ", "навіщо", "розкажи", "коли ", "хто ", "де ", "напиши", "придумай", "переклади", "what is a ", "explain", "why ", "tell me"];

struct Text {
    prose: String,
    words: Vec<String>,
}

impl Text {
    fn new(message: &str) -> Self {
        let words: Vec<String> = message.split_whitespace().map(super::when::normalize).filter(|w| !w.is_empty()).collect();
        Self { prose: format!(" {} ", words.join(" ")), words }
    }

    /// Є слово з таким початком.
    fn has(&self, starts: &[&str]) -> bool {
        starts.iter().any(|s| self.prose.contains(&format!(" {s}")))
    }

    /// Скільки величин названо. Рік сам по собі — дата, а не величина.
    fn numbers(&self) -> usize {
        let digits = |w: &str| w.chars().any(|c| c.is_ascii_digit());
        self.words.iter().enumerate().filter(|(i, w)| {
            let format = self.words.get(i + 1).is_some_and(|next| FORMAT.iter().any(|f| next.starts_with(f)));
            let year = w.len() == 4 && w.parse::<u32>().is_ok_and(|n| (1000..2100).contains(&n)) || w.contains('-') && w.len() == 9;
            !format && (digits(w) && !year || NUMBERS.contains(&w.as_str()))
        }).count()
    }

    fn units(&self) -> bool {
        self.words.iter().any(|w| {
            let unit = w.trim_start_matches(|c: char| c.is_ascii_digit() || c == ',' || c == '.');
            UNITS.iter().any(|u| if u.chars().count() > 3 { unit.starts_with(u) } else { unit == *u })
        })
    }
}

/// Чи повідомлення просить щось порахувати. Зайве «так» коштує небагато: модель бачить, що рахувати
/// нічого, і відповідає звичайним текстом. `previous` — попередня відповідь чату.
pub(crate) fn needed(message: &str, previous: Option<&str>) -> bool {
    if message.contains("```") || route_role(message, false, false) == Role::Code {
        return false;
    }
    let text = Text::new(message);
    let numbers = text.numbers();
    // «А якщо під 12%?» після обчислення.
    if numbers > 0 && previous.is_some_and(|p| p.contains(PROGRAM)) && super::dispatch::is_follow_up(message) {
        return true;
    }
    let topic = text.has(TOPICS) || text.has(CHARTS);
    if CONCEPT.iter().any(|c| text.prose[1..].starts_with(c)) {
        return numbers >= 2 && text.has(COUNT);
    }
    let letters = text.has(&["літер", "букв"]) && text.has(&["скільки"]);
    let count = text.has(COUNT) && (numbers > 0 || topic);
    let find = text.has(FIND) && topic && (numbers > 0 || message.contains(['=', '^', '(']) || text.has(&["графік функц", "plot "]));
    let convert = text.has(&["переведи", "перевести", "конвертуй", "convert", "скільки", "how many"]) && text.units() && numbers > 0;
    let amount = text.has(AMOUNT) && (numbers >= 2 || numbers == 1 && topic);
    letters || count || find || convert || amount
}

/// Правила для моделі, які додаються до запиту. Англійською, як і решта промптів.
pub(crate) fn instructions(python: &Python, message: &str) -> String {
    let language = crate::prompts::language(message).unwrap_or("the language of the request");
    // Кожен рядок правил — це секунди читання на ноутбуці, тож про графіки мова лише тоді, коли їх просять.
    let text = Text::new(message);
    let statistics = if text.has(STATISTICS) {
        "\n- Standard deviation and variance of data are sample ones (ddof=1) unless the request says the data is the whole population. Say in the output which one it is."
    } else {
        ""
    };
    let chart = match (text.has(CHARTS), python.libraries()) {
        (false, _) => "",
        (true, true) => "\n- Draw the chart with matplotlib and label the axes. Kerno shows the figure itself: no savefig() or show().",
        (true, false) => "\n- Charts are not available: print a table of values instead.",
    };
    let libraries = if python.libraries() { "numpy, scipy, sympy" } else { "only the standard library" };
    format!(
        "\n\nDo not calculate in your head. Reply with one short ```python program and nothing else: Kerno runs it and shows what it prints as the answer.\n\
        - No comments. Put units into variable names and convert them in code.\n\
        - print() full phrases in {language}: the formula with the values, then the result with its unit on the last line. Print computed numbers only from variables, rounded.\n\
        - Plain text, no LaTeX. Available: {libraries}. No input(), files or network.{statistics}{chart}\n\
        If the request asks for a fact, or gives no data to calculate with, answer normally, without code."
    )
}

pub(crate) struct Solution {
    pub reply: String,
    pub charts: Vec<Vec<u8>>,
    pub notes: Vec<String>,
    pub warnings: Vec<String>,
}

fn program(reply: &str) -> Option<String> {
    code_blocks(reply).into_iter().find(|b| matches!(b.language.as_str(), "" | "python" | "py" | "python3")).map(|b| b.code)
}

/// «3.8622100754188224» → «3.862210075»: стільки знаків друкує Python, а не вимагає розрахунок.
/// Довші числа програма вивела навмисно (Decimal, mpmath), тож вони лишаються.
fn shorten(text: &str) -> String {
    static LONG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+\.\d{9,}(?:[eE][+-]?\d+)?").expect("вираз перевірено тестами"));
    LONG.replace_all(text, |found: &regex::Captures| {
        let number = &found[0];
        let digits = number.trim_start_matches(['0', '.']).chars().filter(char::is_ascii_digit).count();
        match number.parse::<f64>() {
            Ok(value) if (15..=17).contains(&digits) && !number.contains(['e', 'E']) => {
                let whole = if value < 1.0 { 0 } else { value.log10() as usize + 1 };
                let rounded = format!("{value:.*}", 10usize.saturating_sub(whole).max(2));
                rounded.trim_end_matches('0').trim_end_matches('.').to_owned()
            }
            _ => number.to_owned(),
        }
    }).into_owned()
}

/// Виконує програму з відповіді моделі. `ask` передає моделі прохання й повертає її відповідь.
/// None — модель відповіла без програми, тож відповідь лишається як є.
pub(crate) fn solve(python: &Python, reply: &str, mut ask: impl FnMut(&str) -> Option<String>) -> Option<Solution> {
    let mut code = program(reply)?;
    let mut fixes = 0;
    let error = loop {
        crate::progress::emit(|| serde_json::json!({"kind":"stage", "text":"Виконую обчислення…"}));
        let error = match python.run(&code) {
            Ok(output) => {
                return Some(Solution {
                    reply: format!("{}\n\n{PROGRAM}{}\n```", super::tools::clip(&shorten(&output.text), MAX_TEXT), code.trim_end()).trim_start().to_owned(),
                    charts: output.charts,
                    notes: vec!["Числа порахувала програма на Python, а не модель.".into()],
                    warnings: vec![],
                });
            }
            Err(Failure::Program(error)) => error,
            Err(Failure::Unavailable(error)) => break error,
        };
        tracing::debug!("обчислення: {error}\n{code}");
        if fixes == MAX_FIXES || crate::progress::check().is_err() {
            break error;
        }
        fixes += 1;
        let request = format!("The program failed:\n{error}\n\nFix it. Reply with the complete corrected program in one ```python block and nothing else.");
        match ask(&request).and_then(|answer| program(&answer)) {
            Some(fixed) if fixed != code => code = fixed,
            _ => break error,
        }
    };
    let plain = if crate::progress::check().is_ok() {
        ask("The program cannot be used. Answer the original request yourself, without code: write the steps one by one, then the result.")
    } else {
        None
    };
    Some(Solution {
        reply: plain.unwrap_or_else(|| reply.to_owned()),
        charts: vec![],
        notes: vec![],
        warnings: vec![format!("Програма для обчислення не спрацювала ({error}), тож числа порахувала сама модель. Перевірте їх.")],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculation_is_recognized() {
        for message in [
            "Обчисли середнє та стандартне відхилення: 12, 15, 11, 19, 14",
            "Кредит 250000 грн під 18% річних на 3 роки. Який щомісячний платіж?",
            "Знайди похідну x^3*sin(x)",
            "Розв'яжи рівняння 2x^2 - 5x + 1 = 0",
            "Побудуй графік функції y = x^2 - 3x від -2 до 5",
            "Переведи 65 миль на годину в км/год",
            "Скільки буде 72 км/год у м/с?",
            "Потяг їде 80 км/год, а другий назустріч 60 км/год. Між ними 420 км. Через скільки годин вони зустрінуться?",
            "У Марії було 12 яблук, вона віддала третину. Скільки лишилося?",
            "Скільки літер «а» у слові «карамелька»?",
            "Яка ймовірність викинути дві шістки двома кубиками?",
            "Порахуй площу круга з радіусом 7 см",
            "What is the standard deviation of 3, 5, 8, 9?",
        ] {
            assert!(needed(message, None), "{message}");
        }
    }

    #[test]
    fn conversation_stays_without_programs() {
        for message in [
            "Привіт!", "Що таке похідна?", "Поясни, що таке стандартне відхилення", "Скільки людей живе у Львові?", "Хто написав «Кобзар»?",
            "Яка висота Говерли?", "Скільки людей загинуло у 1932-1933 роках?", "Який король правив у 1066 році?", "Напиши функцію, яка рахує середнє двох чисел",
            "Напиши вірш про зиму на 8 рядків", "Порадь 3 книжки на вихідні", "Коли почалася Перша світова війна?", "Знайди помилку в реченні",
            "Чому небо синє?", "Мене звати Богдан, мені 25 років", "Розкажи про три закони Ньютона",
            "Яка сила тяжіння на Марсі порівняно з Землею у 3 реченнях?", "Які 5 книжок про енергію варто прочитати?",
        ] {
            assert!(!needed(message, None), "{message}");
        }
    }

    #[test]
    fn only_needless_digits_are_dropped() {
        assert_eq!(shorten("σ = 3.8622100754188224, M = 9038.098883979254 грн; 0.30000000000000004"), "σ = 3.862210075, M = 9038.098884 грн; 0.3");
        let kept = "π = 3.14159265358979323846264338327950288; 1.2345678901234567e-19; 12.5; 1/3 = 0.3333333333";
        assert_eq!(shorten(kept), kept);
    }

    #[test]
    fn follow_up_continues_the_calculation() {
        let previous = format!("Платіж: 100 грн\n\n{PROGRAM}print(1)\n```");
        assert!(needed("А якщо під 12%?", Some(&previous)));
        assert!(!needed("А якщо під 12%?", Some("Звичайна відповідь")) && !needed("Дякую!", Some(&previous)));
    }

    #[test]
    fn answer_is_what_the_program_printed() {
        let python = Python::new(std::path::Path::new("/nonexistent"));
        if !python.available() {
            return;
        }
        let never = |_: &str| -> Option<String> { panic!("модель тут не потрібна") };
        assert!(solve(&python, "Рахувати нічого.", never).is_none());
        let solved = solve(&python, "```python\nprint('Разом:', 6 * 7, 'грн')\n```", never).unwrap();
        assert_eq!(solved.reply, "Разом: 42 грн\n\nЯк пораховано:\n```python\nprint('Разом:', 6 * 7, 'грн')\n```");
        assert!(solved.warnings.is_empty() && solved.notes.len() == 1);

        let mut asked = vec![];
        let solved = solve(&python, "```python\nprint(1 / 0)\n```", |request| {
            asked.push(request.to_owned());
            Some("```python\nprint(1 / 4)\n```".into())
        }).unwrap();
        assert!(solved.reply.starts_with("0.25\n") && asked.len() == 1 && asked[0].contains("line 1: ZeroDivisionError"), "{asked:?}");

        // Модель не впоралася: відповідає сама, і людина про це знає.
        let solved = solve(&python, "```python\nprint(1 / 0)\n```", |request| {
            Some(if request.contains("yourself") { "Приблизно 5".into() } else { "```python\nprint(1 / 0)\n```".into() })
        }).unwrap();
        assert_eq!(solved.reply, "Приблизно 5");
        assert!(solved.notes.is_empty() && solved.warnings[0].contains("ZeroDivisionError"), "{:?}", solved.warnings);
    }
}
