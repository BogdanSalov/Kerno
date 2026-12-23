//! Текст із зображення: його розпізнає Tesseract, встановлений у системі. Мовна модель тут не працює.

use std::collections::HashMap;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use image::imageops::FilterType;
use image::RgbImage;

/// Що встановити, коли Tesseract або українського словника немає.
pub const INSTALL: &str = "Fedora: sudo dnf install tesseract tesseract-langpack-ukr; Ubuntu чи Debian: sudo apt install tesseract-ocr tesseract-ocr-ukr";
const TIME: Duration = Duration::from_secs(90);
/// Слово, якому Tesseract вірить менше, для оцінки якості не рахується.
const SURE: f32 = 60.0;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Text {
    pub text: String,
    /// Скільки слів розпізнано впевнено.
    pub words: usize,
    /// Середня впевненість за всіма словами, 0–100.
    pub confidence: f32,
}

/// Встановлені мови з тих, які потрібні Kerno, у форматі Tesseract: «ukr+eng».
fn languages() -> Result<String> {
    let out = Command::new("tesseract").arg("--list-langs").stdin(Stdio::null()).output()
        .with_context(|| format!("щоб читати текст із фото, встановіть Tesseract. {INSTALL}"))?;
    // Старі версії друкують перелік у stderr.
    let list = [out.stdout, out.stderr].concat();
    let list = String::from_utf8_lossy(&list);
    let found: Vec<&str> = ["ukr", "eng"].into_iter().filter(|l| list.lines().any(|line| line.trim() == *l)).collect();
    ensure!(found.contains(&"ukr"), "Tesseract не знає української. {INSTALL}");
    Ok(found.join("+"))
}

/// Розпізнає текст. Порожній результат — на зображенні його немає.
pub fn read(image: &RgbImage) -> Result<Text> {
    let languages = languages()?;
    crate::progress::emit(|| serde_json::json!({"kind":"stage", "text":"Читаю текст на фото…"}));
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("photo.png");
    prepare(image).save(&source)?;
    let mut child = Command::new("tesseract").arg(&source).arg(dir.path().join("out"))
        .args(["-l", &languages, "--psm", "3", "-c", "tessedit_create_tsv=1"])
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        let stop = crate::progress::check().err().or_else(|| (started.elapsed() > TIME).then(|| anyhow::anyhow!("розпізнавання тексту триває задовго")));
        if let Some(error) = stop {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        std::thread::sleep(Duration::from_millis(30));
    };
    if !status.success() {
        bail!("Tesseract не зміг обробити зображення");
    }
    Ok(parse(&std::fs::read_to_string(dir.path().join("out.tsv"))?))
}

/// Сірий кадр зручного розміру: зайві мегапікселі лише сповільнюють, а дрібні літери не читаються.
fn prepare(image: &RgbImage) -> image::GrayImage {
    let gray = image::imageops::grayscale(image);
    let (w, h) = gray.dimensions();
    let long = w.max(h);
    let scale = match long {
        0..=1000 => 2.0,
        1001..=3500 => return gray,
        _ => 3500.0 / long as f32,
    };
    let side = |n: u32| ((n as f32 * scale) as u32).max(1);
    image::imageops::resize(&gray, side(w), side(h), FilterType::Triangle)
}

struct Line {
    block: u32,
    paragraph: u32,
    words: Vec<(f32, String)>,
    /// Середина рядка по вертикалі разом із нахилом кадру і висота літер.
    middle: f32,
    height: f32,
}

impl Line {
    fn text(&self) -> String {
        self.words.iter().map(|w| w.1.as_str()).collect::<Vec<_>>().join(" ")
    }
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

fn parse(tsv: &str) -> Text {
    struct Word { x: f32, y: f32, height: f32, confidence: f32, text: String }
    let mut order: Vec<[u32; 3]> = Vec::new();
    let mut lines: HashMap<[u32; 3], Vec<Word>> = HashMap::new();
    let (mut words, mut total, mut count) = (0, 0.0, 0);
    for row in tsv.lines().skip(1) {
        let cells: Vec<&str> = row.splitn(12, '\t').collect();
        let [level, _, block, paragraph, line, _, left, top, width, height, confidence, text] = cells[..] else { continue };
        let text = text.trim();
        if level != "5" || text.is_empty() {
            continue;
        }
        let number = |s: &str| s.parse::<f32>().unwrap_or(0.0);
        let confidence = number(confidence);
        total += confidence;
        count += 1;
        if confidence >= SURE && text.chars().filter(|c| c.is_alphanumeric()).count() >= 2 {
            words += 1;
        }
        let key = [block, paragraph, line].map(|n| n.parse().unwrap_or(0));
        let entry = lines.entry(key).or_insert_with(|| {
            order.push(key);
            Vec::new()
        });
        let height = number(height);
        entry.push(Word { x: number(left) + number(width) / 2.0, y: number(top) + height / 2.0, height, confidence, text: text.to_owned() });
    }
    // Фото рідко буває рівним: нахил видно з довгих рядків.
    let tilt = median(order.iter().filter_map(|key| {
        let line = &lines[key];
        let (first, last) = (line.first()?, line.last()?);
        (line.len() >= 3 && last.x > first.x).then(|| (last.y - first.y) / (last.x - first.x))
    }).collect());
    let lines: Vec<Line> = order.iter().filter_map(|key| {
        let line = &lines[key];
        // Плями й візерунки Tesseract теж читає як літери, але з низькою впевненістю.
        if line.iter().map(|w| w.confidence).sum::<f32>() / (line.len() as f32) < 30.0 {
            return None;
        }
        Some(Line {
            block: key[0],
            paragraph: key[1],
            middle: median(line.iter().map(|w| w.y - tilt * w.x).collect()),
            height: median(line.iter().map(|w| w.height).collect()),
            words: line.iter().map(|w| (w.x, w.text.clone())).collect(),
        })
    }).collect();
    Text { text: layout(lines), words, confidence: if count == 0 { 0.0 } else { total / count as f32 } }
}

/// Складає рядки в текст. Стовпець цін Tesseract читає окремо від назв, тож числа повертаються у свої рядки.
fn layout(lines: Vec<Line>) -> String {
    let numeric = |line: &Line| {
        let text = line.text();
        let letters = text.chars().filter(|c| c.is_alphabetic()).count();
        text.chars().any(|c| c.is_ascii_digit()) && letters * 3 <= text.chars().filter(|c| c.is_ascii_digit()).count()
    };
    let (numbers, mut rows): (Vec<Line>, Vec<Line>) = lines.into_iter().partition(numeric);
    for line in numbers {
        let near = rows.iter_mut().filter(|row| row.block != line.block || row.paragraph != line.paragraph)
            .map(|row| ((row.middle - line.middle).abs(), row)).min_by(|a, b| a.0.total_cmp(&b.0));
        match near {
            Some((distance, row)) if distance < 0.7 * row.height.max(line.height) => row.words.extend(line.words),
            _ => {
                // Самостійний рядок із чисел стає після найближчого вищого.
                let at = rows.iter().rposition(|row| row.middle <= line.middle).map_or(0, |i| i + 1);
                rows.insert(at, line);
            }
        }
    }
    let mut out = String::new();
    let mut last = None;
    for mut row in rows {
        row.words.sort_by(|a, b| a.0.total_cmp(&b.0));
        let place = (row.block, row.paragraph);
        if last.is_some_and(|l| l != place) {
            out.push('\n');
        }
        last = Some(place);
        out.push_str(&row.text());
        out.push('\n');
    }
    out.trim_end().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n";

    fn word(at: [u32; 3], x: u32, y: u32, confidence: u32, text: &str) -> String {
        format!("5\t1\t{}\t{}\t{}\t1\t{x}\t{y}\t100\t40\t{confidence}\t{text}\n", at[0], at[1], at[2])
    }

    #[test]
    fn prices_return_to_their_rows_on_a_tilted_receipt() {
        // Кадр нахилено: праворуч усе на 60 точок вище.
        let tsv = [
            HEAD.to_owned(),
            word([1, 1, 1], 0, 100, 95, "Чек"), word([1, 1, 1], 500, 70, 90, "АТБ"), word([1, 1, 1], 1000, 40, 92, "Київ"),
            word([2, 1, 1], 0, 200, 96, "Хліб"), word([2, 1, 2], 0, 260, 96, "Молоко"), word([2, 1, 3], 0, 320, 96, "Сума"),
            word([3, 1, 1], 1000, 140, 91, "32,50"), word([3, 1, 2], 1000, 200, 91, "89,80"), word([3, 1, 3], 1000, 260, 91, "122,30"),
            word([4, 1, 1], 0, 900, 12, "~~|"),
        ].concat();
        let text = parse(&tsv);
        assert_eq!(text.text, "Чек АТБ Київ\n\nХліб 32,50\nМолоко 89,80\nСума 122,30");
        assert_eq!(text.words, 9);
        assert_eq!(parse(HEAD), Text::default());
    }

    #[test]
    fn numbers_without_a_row_keep_their_place() {
        let tsv = [
            HEAD.to_owned(),
            word([1, 1, 1], 0, 100, 95, "Телефон"), word([1, 1, 2], 0, 200, 95, "0441234567"), word([1, 1, 3], 0, 300, 95, "Адреса"),
        ].concat();
        assert_eq!(parse(&tsv).text, "Телефон\n0441234567\nАдреса");
    }
}
