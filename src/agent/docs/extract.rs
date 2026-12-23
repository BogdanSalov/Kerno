//! Текст із файлів: PDF, Word, OpenDocument, PowerPoint, Excel, CSV, HTML і будь-які текстові файли.
//! Кожна частина пам'ятає своє місце (сторінка, розділ, рядки), щоб відповідь могла на нього послатися.

use std::io::Read;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use calamine::{Data, Reader as _};
use quick_xml::events::Event;

use super::table::Table;

/// Розширення, які Kerno вважає документами в теці проєкту. Доданий користувачем файл може мати будь-яке:
/// якщо для нього немає окремого розбору, вирішує вміст.
pub const EXTENSIONS: &[&str] = &[
    "pdf", "docx", "docm", "odt", "pptx", "pptm", "ppsx", "odp", "xlsx", "xlsm", "xlsb", "xls", "ods", "csv", "tsv", "txt", "md", "html", "htm",
];
pub const TABLES: &[&str] = &["xlsx", "xlsm", "xlsb", "xls", "ods", "csv", "tsv"];
pub const MAX_FILE: u64 = 50 * 1024 * 1024;
/// Скільки тексту береться з одного файлу. Для архівів це ще й захист від zip-бомби.
const MAX_TEXT: u64 = 64 * 1024 * 1024;
const MAX_ROWS: usize = 200_000;
/// Приблизний розмір частини у файлах без сторінок і заголовків.
const PART: usize = 3000;

pub struct Part {
    /// «с. 3», «слайд 2», «розділ «Оплата»», «рядки 2–31».
    pub place: String,
    pub text: String,
}

#[derive(Default)]
pub struct Document {
    pub parts: Vec<Part>,
    pub tables: Vec<Table>,
    /// Таблиці всередині тексту PDF.
    pub embedded: Vec<super::layout::Embedded>,
    /// Що прочитати не вдалося.
    pub notes: Vec<String>,
}

pub fn extension(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_lowercase()
}

pub fn load(path: &Path) -> Result<Document> {
    let size = std::fs::metadata(path).context("файл не знайдено")?.len();
    ensure!(size <= MAX_FILE, "файл більший за {} МБ", MAX_FILE / 1024 / 1024);
    let document = match extension(path).as_str() {
        "pdf" => pdf(path)?,
        "docx" | "docm" => docx(path)?,
        "odt" | "odp" => odt(path)?,
        "pptx" | "pptm" | "ppsx" => pptx(path)?,
        "xlsx" | "xlsm" | "xlsb" | "xls" | "ods" => sheets(path)?,
        "csv" | "tsv" => csv(&decode(&std::fs::read(path)?))?,
        "html" | "htm" => plain(&crate::web::html_to_text(&decode(&std::fs::read(path)?)).1),
        "txt" | "md" => plain(&decode(&std::fs::read(path)?)),
        _ => {
            let bytes = std::fs::read(path)?;
            check_text(&bytes)?;
            by_lines(&decode(&bytes))
        }
    };
    ensure!(
        document.parts.iter().any(|p| !p.text.trim().is_empty()),
        "у файлі немає тексту. Якщо це скан, його спершу треба розпізнати (OCR)"
    );
    Ok(document)
}

/// Чи зможе Kerno прочитати файл із такою назвою і вмістом. Пошкоджений документ знайдеться лише під час читання.
pub fn check(name: &str, bytes: &[u8]) -> Result<()> {
    if EXTENSIONS.contains(&extension(Path::new(name)).as_str()) { Ok(()) } else { check_text(bytes) }
}

/// Текст упізнається за вмістом: у зображеннях, архівах і програмах є керівні символи, у тексті їх немає.
fn check_text(bytes: &[u8]) -> Result<()> {
    // RTF складається з друкованих символів, але це розмітка, а не текст.
    let marked = encoding_rs::Encoding::for_bom(bytes).is_some();
    let binary = |b: &u8| *b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r' | 0x0c | 0x1b) || *b == 0x7f;
    ensure!((marked || !bytes.iter().any(binary)) && !bytes.starts_with(b"{\\rtf"), "Kerno не може прочитати текст із цього файлу");
    Ok(())
}

/// UTF-8, UTF-16 з міткою або Windows-1251, у якому Excel часто зберігає український CSV.
fn decode(bytes: &[u8]) -> String {
    if let Some((encoding, _)) = encoding_rs::Encoding::for_bom(bytes) {
        return encoding.decode(bytes).0.into_owned();
    }
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_owned(),
        Err(_) => encoding_rs::WINDOWS_1251.decode(bytes).0.into_owned(),
    }
}

fn pdf(path: &Path) -> Result<Document> {
    // Бібліотека панікує на деяких пошкоджених файлах: така сторінка пропускається, а не валить сервер.
    let doc = catch_unwind(|| {
        let mut doc = pdf_extract::Document::load(path)?;
        if doc.is_encrypted() {
            doc.decrypt("")?;
        }
        Ok::<_, pdf_extract::Error>(doc)
    });
    let doc = match doc {
        Ok(Ok(doc)) => doc,
        Ok(Err(pdf_extract::Error::Decryption(_) | pdf_extract::Error::InvalidPassword)) => bail!("PDF захищено паролем"),
        Ok(Err(error)) => bail!("не вдалося прочитати PDF: {error}"),
        Err(_) => bail!("не вдалося прочитати PDF: файл пошкоджено"),
    };
    let mut out = Document::default();
    let mut unread = Vec::new();
    for page in doc.get_pages().into_keys() {
        crate::progress::check()?;
        let text = catch_unwind(AssertUnwindSafe(|| {
            let mut text = String::new();
            let mut output = super::layout::Layout::new(&mut text);
            pdf_extract::output_doc_page(&doc, &mut output, page)?;
            let tables = output.tables(page);
            Ok::<_, pdf_extract::OutputError>((text, tables))
        }));
        match text {
            Ok(Ok((text, tables))) if !text.trim().is_empty() => {
                // «Table 2 (continued)» на наступній сторінці не замінює початку таблиці.
                let new = tables.into_iter().filter(|t| !out.embedded.iter().any(|old| old.number == t.number)).collect::<Vec<_>>();
                out.embedded.extend(new);
                let text = super::layout::unligatured(&text);
                // Рядки PDF — це верстка, а не абзаци: зшиваємо їх, порожній рядок лишається межею.
                let text = text.split("\n\n").map(joined)
                    .filter(|p| !p.is_empty()).collect::<Vec<_>>().join("\n");
                out.parts.push(Part { place: format!("с. {page}"), text });
            }
            _ => unread.push(page.to_string()),
        }
    }
    if !unread.is_empty() && !out.parts.is_empty() {
        let shown = unread.iter().take(10).cloned().collect::<Vec<_>>().join(", ");
        let more = if unread.len() > 10 { " та інших" } else { "" };
        out.notes.push(format!("без тексту або не прочитано сторінки {shown}{more}"));
    }
    Ok(out)
}

/// Рядки абзацу одним текстом. Слово, перенесене на новий рядок, зростається: «консолі-|дація».
fn joined(paragraph: &str) -> String {
    let mut out = String::with_capacity(paragraph.len());
    for line in paragraph.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let hyphen = out.strip_suffix(['-', '\u{ad}', '\u{2010}']).is_some_and(|w| w.ends_with(char::is_alphabetic));
        if hyphen && line.starts_with(char::is_lowercase) {
            out.pop();
        } else if !out.is_empty() {
            out.push(' ');
        }
        out.extend(line.split_whitespace().enumerate().flat_map(|(i, w)| [if i > 0 { " " } else { "" }, w]));
    }
    out
}

type Archive = zip::ZipArchive<std::io::BufReader<std::fs::File>>;

fn open_zip(path: &Path) -> Result<Archive> {
    let file = std::io::BufReader::new(std::fs::File::open(path)?);
    zip::ZipArchive::new(file).context("файл пошкоджено або це не той формат")
}

fn entry(archive: &mut Archive, name: &str) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    archive.by_name(name).with_context(|| format!("у файлі немає {name}"))?.take(MAX_TEXT + 1).read_to_end(&mut data)?;
    ensure!(data.len() as u64 <= MAX_TEXT, "документ завеликий");
    Ok(data)
}

/// Абзац: заголовок чи звичайний текст.
struct Paragraph {
    heading: bool,
    text: String,
}

/// Збирає абзаци, поки читається XML. Рядок таблиці стає одним абзацом «клітинка | клітинка».
#[derive(Default)]
struct Collector {
    out: Vec<Paragraph>,
    text: String,
    heading: bool,
    row: Vec<String>,
    /// Вкладеність рядків: таблиця в клітинці вливається у зовнішній рядок.
    rows: usize,
}

impl Collector {
    fn end_paragraph(&mut self) {
        let text = std::mem::take(&mut self.text);
        let heading = std::mem::take(&mut self.heading);
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        match self.row.last_mut().filter(|_| self.rows > 0) {
            Some(cell) => {
                if !cell.is_empty() {
                    cell.push(' ');
                }
                cell.push_str(text);
            }
            None => self.out.push(Paragraph { heading, text: text.to_owned() }),
        }
    }

    fn end_row(&mut self) {
        self.rows = self.rows.saturating_sub(1);
        if self.rows == 0 {
            let cells = std::mem::take(&mut self.row);
            if cells.iter().any(|c| !c.is_empty()) {
                self.out.push(Paragraph { heading: false, text: cells.join(" | ") });
            }
        }
    }
}

/// Абзаци з XML Word, PowerPoint чи OpenDocument.
fn paragraphs(xml: &[u8]) -> Result<Vec<Paragraph>> {
    let mut reader = quick_xml::Reader::from_reader(xml);
    let mut c = Collector::default();
    // У форматах Microsoft текст лежить лише в w:t та a:t, в ODF — прямо в абзаці.
    let (mut inside, mut hidden) = (0usize, 0usize);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match reader.read_event_into(&mut buf).context("пошкоджений XML у документі")? {
            Event::Eof => break,
            Event::Text(t) if inside > 0 && hidden == 0 => c.text.push_str(&t.decode()?),
            Event::GeneralRef(r) if inside > 0 && hidden == 0 => {
                if let Some(ch) = r.resolve_char_ref()? {
                    c.text.push(ch);
                } else if let Some(text) = quick_xml::escape::resolve_predefined_entity(&r.decode()?) {
                    c.text.push_str(text);
                }
            }
            Event::Empty(e) => match e.name().as_ref() {
                b"w:tab" | b"w:br" | b"a:br" | b"text:tab" | b"text:s" | b"text:line-break" => c.text.push(' '),
                b"w:pStyle" => {
                    let style = e.attributes().flatten().find(|a| a.key.as_ref() == b"w:val")
                        .map(|a| String::from_utf8_lossy(&a.value).to_lowercase()).unwrap_or_default();
                    // Локалізований Word називає стилі заголовків просто «1», «2».
                    c.heading = ["heading", "title", "заголов"].iter().any(|p| style.starts_with(p))
                        || style.parse::<u8>().is_ok_and(|n| (1..=6).contains(&n));
                }
                b"w:tc" | b"a:tc" | b"table:table-cell" if c.rows == 1 => c.row.push(String::new()),
                _ => {}
            },
            Event::Start(e) => match e.name().as_ref() {
                b"w:t" | b"a:t" => inside += 1,
                b"text:p" | b"text:h" => {
                    inside += 1;
                    c.heading = e.name().as_ref() == b"text:h";
                }
                // Видалений у режимі рецензування текст і примітки не є частиною документа.
                b"w:del" | b"office:annotation" | b"text:tracked-changes" => hidden += 1,
                b"w:tr" | b"a:tr" | b"table:table-row" => c.rows += 1,
                b"w:tc" | b"a:tc" | b"table:table-cell" if c.rows == 1 => c.row.push(String::new()),
                _ => {}
            },
            Event::End(e) => match e.name().as_ref() {
                b"w:t" | b"a:t" => inside = inside.saturating_sub(1),
                b"text:p" | b"text:h" => {
                    inside = inside.saturating_sub(1);
                    c.end_paragraph();
                }
                b"w:p" | b"a:p" => c.end_paragraph(),
                b"w:del" | b"office:annotation" | b"text:tracked-changes" => hidden = hidden.saturating_sub(1),
                b"w:tr" | b"a:tr" | b"table:table-row" => c.end_row(),
                _ => {}
            },
            _ => {}
        }
    }
    c.end_paragraph();
    Ok(c.out)
}

/// Ділить абзаци за заголовками, а якщо їх немає — на частини приблизно однакового розміру.
fn by_headings(paragraphs: Vec<Paragraph>) -> Document {
    let mut parts: Vec<Part> = Vec::new();
    let mut plain = 0;
    let titled = paragraphs.iter().any(|p| p.heading);
    for p in paragraphs {
        let start = match parts.last() {
            None => true,
            Some(_) if titled => p.heading,
            Some(part) => part.text.len() + p.text.len() > PART * 2,
        };
        if start {
            let place = if p.heading {
                format!("розділ «{}»", super::super::tools::clip(&p.text, 60))
            } else if titled {
                "початок".into()
            } else {
                plain += 1;
                format!("частина {plain}")
            };
            parts.push(Part { place, text: String::new() });
        }
        let text = &mut parts.last_mut().expect("частину щойно додано").text;
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&p.text);
    }
    Document { parts, ..Default::default() }
}

fn plain(text: &str) -> Document {
    let mut fenced = false;
    by_headings(text.lines().map(str::trim).filter(|l| !l.is_empty()).map(|line| {
        if line.starts_with("```") {
            fenced = !fenced;
        }
        let title = line.trim_start_matches('#');
        let level = line.len() - title.len();
        // Довгі рядки без переносів (сторінка HTML) діляться на речення, щоб працювали межі частин.
        Paragraph { heading: !fenced && (1..=6).contains(&level) && title.starts_with(' '), text: if level > 0 && !fenced { title.trim().into() } else { line.into() } }
    }).flat_map(|p| {
        if p.text.len() <= PART {
            return vec![p];
        }
        crate::web::chunk_text(&p.text, PART / 2).into_iter().map(|text| Paragraph { heading: false, text }).collect()
    }).collect())
}

/// Код, журнали, налаштування: відступи й порожні рядки зберігаються, місце — номери рядків.
fn by_lines(text: &str) -> Document {
    let mut parts: Vec<Part> = Vec::new();
    let (mut part, mut first) = (String::new(), 1);
    let lines = text.lines().count();
    for (n, line) in text.lines().enumerate() {
        part.push_str(line);
        part.push('\n');
        if part.len() > PART || n + 1 == lines {
            parts.push(Part { place: format!("рядки {first}–{}", n + 1), text: std::mem::take(&mut part) });
            first = n + 2;
        }
    }
    Document { parts, ..Default::default() }
}

fn docx(path: &Path) -> Result<Document> {
    let mut archive = open_zip(path)?;
    let mut paragraphs = paragraphs(&entry(&mut archive, "word/document.xml")?)?;
    if let Ok(notes) = entry(&mut archive, "word/footnotes.xml") {
        paragraphs.extend(self::paragraphs(&notes)?);
    }
    Ok(by_headings(paragraphs))
}

fn odt(path: &Path) -> Result<Document> {
    Ok(by_headings(paragraphs(&entry(&mut open_zip(path)?, "content.xml")?)?))
}

fn pptx(path: &Path) -> Result<Document> {
    let mut archive = open_zip(path)?;
    let number = |name: &str| name.strip_prefix("ppt/slides/slide")?.strip_suffix(".xml")?.parse::<u32>().ok();
    let mut slides: Vec<(u32, String)> = archive.file_names().filter_map(|n| {
        let n = n.ok()?;
        Some((number(&n)?, n.into_owned()))
    }).collect();
    slides.sort();
    let mut out = Document::default();
    for (n, name) in slides {
        let text = paragraphs(&entry(&mut archive, &name)?)?.into_iter().map(|p| p.text).collect::<Vec<_>>().join("\n");
        if !text.is_empty() {
            out.parts.push(Part { place: format!("слайд {n}"), text });
        }
    }
    Ok(out)
}

fn sheets(path: &Path) -> Result<Document> {
    // calamine розпаковує аркуш цілком, тож розмір перевіряємо до нього.
    if extension(path) != "xls" {
        let mut archive = open_zip(path)?;
        let mut total = 0;
        for i in 0..archive.len() {
            total += archive.by_index(i)?.size();
        }
        ensure!(total <= MAX_TEXT * 4, "таблиця завелика");
    }
    let book = catch_unwind(|| -> Result<Vec<(String, Vec<Vec<String>>)>> {
        let mut book = calamine::open_workbook_auto(path)?;
        let mut out = Vec::new();
        for name in book.sheet_names() {
            let Ok(range) = book.worksheet_range(&name) else { continue };
            out.push((name, range.rows().take(MAX_ROWS).map(|row| row.iter().map(cell).collect()).collect()));
        }
        Ok(out)
    }).map_err(|_| anyhow::anyhow!("файл таблиці пошкоджено"))?.context("не вдалося прочитати таблицю")?;
    let mut out = Document::default();
    for (name, rows) in book {
        add_table(&mut out, name, rows);
    }
    Ok(out)
}

fn cell(value: &Data) -> String {
    match value {
        Data::Empty | Data::Error(_) => String::new(),
        Data::Float(n) => super::super::calc::format(*n),
        Data::DateTime(d) => d.as_datetime().map_or_else(|| value.to_string(), |d| {
            let format = if d.time() == chrono::NaiveTime::MIN { "%Y-%m-%d" } else { "%Y-%m-%d %H:%M" };
            d.format(format).to_string()
        }),
        other => other.to_string().trim().to_owned(),
    }
}

fn csv(text: &str) -> Result<Document> {
    let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or_default();
    let delimiter = [';', '\t', ','].into_iter().max_by_key(|d| (first.matches(*d).count(), *d == ';')).unwrap_or(',');
    let mut rows = Vec::new();
    let mut reader = csv::ReaderBuilder::new().has_headers(false).flexible(true).delimiter(delimiter as u8).from_reader(text.as_bytes());
    for record in reader.records().take(MAX_ROWS) {
        rows.push(record?.iter().map(|c| c.trim().to_owned()).collect());
    }
    let mut out = Document::default();
    add_table(&mut out, String::new(), rows);
    Ok(out)
}

fn add_table(out: &mut Document, name: String, rows: Vec<Vec<String>>) {
    if rows.len() == MAX_ROWS {
        out.notes.push(format!("прочитано лише перші {MAX_ROWS} рядків"));
    }
    let Some(table) = Table::new(name, rows) else { return };
    for (i, chunk) in table.rows.chunks(25).enumerate() {
        let from = table.first_row + i * 25;
        let place = format!("рядки {from}–{}", from + chunk.len() - 1);
        let place = if table.name.is_empty() { place } else { format!("аркуш «{}», {place}", table.name) };
        let text = std::iter::once(table.header.join(" | ")).chain(chunk.iter().map(|r| r.join(" | "))).collect::<Vec<_>>().join("\n");
        out.parts.push(Part { place, text });
    }
    out.tables.push(table);
}
