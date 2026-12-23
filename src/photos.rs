//! Фото в чаті: чи вистачить розпізнаного тексту, чи на зображення має подивитися модель із зором.
//!
//! Розпізнавання тексту займає секунди, а погляд моделі на процесорі — до хвилини. Тому модель
//! дивиться лише тоді, коли питають про саме зображення або тексту на ньому замало.

use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::agent::when::normalize;
use crate::hf::HfTokenizer;
use crate::ocr::Text;

const EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff"];
/// Скільки фото приймає одне повідомлення і скільки їх водночас бачить модель.
pub const MAX: usize = 4;
/// Скільки розпізнаного тексту отримує модель, символів.
const MAX_TEXT: usize = 6000;

/// Фото, про яке йшлося в чаті.
#[derive(Clone, Debug)]
pub struct Photo {
    pub name: String,
    pub path: PathBuf,
    /// Модель дивиться на саме зображення, а не лише на розпізнаний текст.
    pub seen: bool,
}

impl Photo {
    /// Так фото позначено в історії чату. Для моделі із зором замість позначки стає зображення.
    pub fn mark(&self) -> String {
        format!("[Фото: {}]", self.name)
    }
}

pub fn is_photo(name: &str) -> bool {
    EXTENSIONS.contains(&extension(name).as_str())
}

/// Формат телефонів, який Kerno не вміє читати.
pub fn is_heic(name: &str) -> bool {
    ["heic", "heif", "avif"].contains(&extension(name).as_str())
}

fn extension(name: &str) -> String {
    Path::new(name).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// Додані фото, названі в повідомленні повним ім'ям. Порожньо, якщо поруч названо й інший файл:
/// таке завдання виконує помічник для документів.
pub fn named(files: &[String], message: &str) -> Vec<String> {
    let message = message.to_lowercase();
    let found: Vec<&String> = files.iter().filter(|f| message.contains(&f.to_lowercase())).collect();
    if found.iter().any(|f| !is_photo(f)) {
        return vec![];
    }
    found.into_iter().take(MAX).cloned().collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// Питають про написане.
    Text,
    /// Питають про саме зображення.
    Look,
    /// Із запитання не видно: вирішує те, скільки тексту на фото.
    Either,
}

fn words(message: &str) -> Vec<String> {
    message.split_whitespace().map(normalize).filter(|w| !w.is_empty()).collect()
}

fn has(words: &[String], starts: &[&str], whole: &[&str]) -> bool {
    words.iter().any(|w| whole.contains(&w.as_str()) || starts.iter().any(|s| w.starts_with(s)))
}

pub fn need(message: &str) -> Need {
    let words = words(message);
    let text = has(&words, &[
        "текст", "напис", "перепиш", "розпізна", "переклад", "прочита", "квитанц", "рахун", "заплат", "витрат", "кошту", "документ", "договор", "договір",
        "text", "translat", "receipt", "invoice",
    ], &["чек", "чека", "чеку", "чеки", "чеком", "сума", "суму", "суми", "ціна", "ціну", "ціни", "read"]);
    let look = has(&words, &[
        "опиши", "опис", "колір", "кольор", "схем", "діаграм", "графік", "вигляда", "рослин", "квітк", "квіти", "тварин", "пород", "намальован", "зображен", "стил",
        "люд", "одяг", "одягн", "подивис", "придивис", "глян", "describ", "colo", "diagram", "chart",
    ], &["хто", "who", "look"]);
    match (text, look) {
        (true, false) => Need::Text,
        (false, true) => Need::Look,
        _ => Need::Either,
    }
}

/// Чи просять сам розпізнаний текст, без перекладу чи пояснень. Його краще віддати дослівно, без моделі.
pub fn verbatim(message: &str) -> bool {
    let words = words(message);
    let wants = ["розпізнай текст", "перепиши текст", "витягни текст", "дістань текст", "який текст", "який тут текст", "що написано", "що тут написано", "прочитай текст", "extract text", "extract the text"];
    let phrase = words.join(" ");
    words.len() <= 8 && wants.iter().any(|w| phrase.contains(w))
        && !has(&words, &["перекла", "поясн", "підсум", "коротк", "стисл", "виправ", "порахуй", "склад", "зроби", "англійськ", "українськ", "translat"], &["і", "та", "й", "and"])
}

/// Чи йдеться про фото, надіслане раніше.
pub fn mentions(message: &str) -> bool {
    has(&words(message), &["фото", "світлин", "картин", "зображен", "скрин", "скрін", "знімок", "знімк", "photo", "picture", "image", "screenshot"], &[])
}

/// Чи досить моделі розпізнаного тексту.
pub fn text_is_enough(need: Need, text: &Text) -> bool {
    match need {
        Need::Text => text.words >= 3 && text.confidence >= 70.0,
        Need::Look => false,
        Need::Either => text.words >= 15 && text.confidence >= 75.0,
    }
}

/// Чи варто показувати розпізнане моделі, яка й сама бачить фото: дрібні літери вона читає гірше за OCR.
pub fn is_hint(text: &Text) -> bool {
    text.words >= 3 && text.confidence >= 60.0
}

/// Запис про фото перед запитанням: позначка й розпізнаний текст.
pub fn block(photo: &Photo, text: Option<&Text>) -> String {
    match text {
        Some(text) => format!(
            "{}\nТекст із цього фото, розпізнаний програмою (в окремих літерах і цифрах можливі помилки):\n{}",
            photo.mark(), crate::agent::tools::clip(&text.text, MAX_TEXT)
        ),
        None => photo.mark(),
    }
}

/// Повідомлення в історії чату: фото, потім запитання.
pub fn with_message(block: &str, message: &str) -> String {
    if block.is_empty() { message.to_owned() } else { format!("{block}\n\n{message}") }
}

/// Чи записане в історії `turn` — це повідомлення `message`, можливо, з фото.
pub fn is_turn(turn: &str, message: &str) -> bool {
    turn == message || turn.starts_with("[Фото: ") && turn.strip_suffix(message).is_some_and(|start| start.ends_with("\n\n"))
}

/// Токени запиту, де замість позначок фото стоять самі зображення.
pub fn encode(tok: &HfTokenizer, mut text: &str, shown: &[(String, Vec<u32>)]) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    let mut before = "";
    while let Some((at, mark, image)) = shown.iter().filter_map(|(mark, image)| Some((text.find(mark.as_str())?, mark, image))).min_by_key(|f| f.0) {
        // Порожні рядки навколо зображення такі самі, як у навчальних даних Gemma 3.
        out.extend(tok.encode(&format!("{before}{}\n\n<start_of_image>", &text[..at]))?);
        out.extend(image);
        before = "<end_of_image>\n\n";
        text = text[at + mark.len()..].trim_start_matches('\n');
    }
    out.extend(tok.encode(&format!("{before}{text}"))?);
    Ok(out)
}

/// Що відповісти, коли на фото треба подивитися, а модель цього не вміє.
pub fn blind(model: Option<&str>, text: Option<&Text>, ocr: Option<&anyhow::Error>) -> String {
    let mut out = String::from("Я не бачу цього зображення: ");
    match model {
        Some(name) => out.push_str(&format!("для моделі «{name}» немає файлу зору.")),
        None => out.push_str("готової моделі із зором немає."),
    }
    out.push_str(
        " Зір мають моделі на основі Gemma 3, зокрема MamayLM і Lapa. Завантажте файл, що відповідає розміру моделі, у теку з моделями:\n\n\
         - для 12B:\n```\ncurl -L -o models/gemma-3-12b-mmproj.gguf https://huggingface.co/ggml-org/gemma-3-12b-it-GGUF/resolve/main/mmproj-model-f16.gguf\n```\n\
         - для 4B:\n```\ncurl -L -o models/gemma-3-4b-mmproj.gguf https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/mmproj-model-f16.gguf\n```\n\
         Перезапускати Kerno не треба: просто запитайте ще раз.",
    );
    if let Some(text) = text.filter(|t| is_hint(t)) {
        out.push_str(&format!("\n\nТекст, який вдалося розпізнати на фото:\n\n{}", text.text));
    } else if let Some(error) = ocr {
        out.push_str(&format!("\n\nТекст на фото теж не прочитано: {error:#}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(words: usize, confidence: f32) -> Text {
        Text { text: "текст".into(), words, confidence }
    }

    #[test]
    fn the_question_and_the_photo_decide_who_reads_it() {
        for message in ["Переклади українською", "Яка сума в чеку?", "Що тут написано? Прочитай", "Скільки заплатили?", "Про що цей документ?"] {
            assert_eq!(need(message), Need::Text, "{message}");
        }
        for message in ["Опиши, що тут відбувається", "Якого кольору машина?", "Хто на фото?", "Поясни схему", "Подивись на фото", "Що це за квітка?"] {
            assert_eq!(need(message), Need::Look, "{message}");
        }
        for message in ["Що на фото?", "Що за помилка на скріншоті?", "Чого він чекає?", "Де моя сумка?"] {
            assert_eq!(need(message), Need::Either, "{message}");
        }
        let (page, sign, noise) = (text(60, 92.0), text(4, 90.0), text(20, 41.0));
        assert!(text_is_enough(Need::Either, &page) && !text_is_enough(Need::Either, &sign) && !text_is_enough(Need::Either, &noise));
        assert!(text_is_enough(Need::Text, &sign) && !text_is_enough(Need::Text, &noise));
        assert!(!text_is_enough(Need::Look, &page));
    }

    #[test]
    fn plain_text_is_returned_without_a_model() {
        for message in ["Розпізнай текст", "Перепиши текст з фото", "Що тут написано?", "Витягни текст, будь ласка"] {
            assert!(verbatim(message), "{message}");
        }
        for message in ["Розпізнай текст і переклади англійською", "Поясни, що тут написано", "Що на фото?", "Яка сума?"] {
            assert!(!verbatim(message), "{message}");
        }
    }

    #[test]
    fn photos_are_found_by_name_but_not_next_to_documents() {
        let files: Vec<String> = ["кіт.JPG", "чек.png", "витрати.xlsx"].map(str::to_owned).into();
        assert_eq!(named(&files, "Хто на Кіт.jpg?"), ["кіт.JPG"]);
        assert!(named(&files, "Порівняй чек.png з витрати.xlsx").is_empty());
        assert!(named(&files, "Привіт").is_empty());
        assert!(is_photo("a.JPEG") && !is_photo("a.pdf") && is_heic("IMG_1.HEIC"));
    }

    #[test]
    fn a_message_is_recognized_with_its_photo() {
        let photo = Photo { name: "a.jpg".into(), path: "a.jpg".into(), seen: false };
        for block in [block(&photo, None), block(&photo, Some(&text(5, 90.0)))] {
            let turn = with_message(&block, "Що це?");
            assert!(is_turn(&turn, "Що це?") && !is_turn(&turn, "це?"), "{turn}");
        }
        assert!(is_turn("Що це?", "Що це?") && !is_turn("Ну\n\nЩо це?", "Що це?"));
    }
}
