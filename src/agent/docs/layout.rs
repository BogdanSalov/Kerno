//! Таблиці в PDF. Файл зберігає лише літери та їхні місця на сторінці, тож рядки й стовпці
//! відновлюються за відстанями: спершу підпис «Таблиця 2», далі рядки поруч із ним, поділені
//! широкими проміжками.

use std::sync::LazyLock;

use pdf_extract::{MediaBox, OutputDev, OutputError, PlainTextOutput, Transform};
use regex::Regex;

use super::table::Table;

/// Таблиця зі статті разом із підписом і сторінкою.
pub struct Embedded {
    pub number: String,
    pub caption: String,
    pub page: u32,
    pub table: Table,
}

struct Glyph {
    x: f64,
    end: f64,
    y: f64,
    size: f64,
    text: String,
}

/// Звичайний текст сторінки й місця її літер за один прохід.
pub struct Layout<'a> {
    text: PlainTextOutput<&'a mut String>,
    glyphs: Vec<Glyph>,
}

impl<'a> Layout<'a> {
    pub fn new(text: &'a mut String) -> Self {
        Layout { text: PlainTextOutput::new(text), glyphs: Vec::new() }
    }

    pub fn tables(self, page: u32) -> Vec<Embedded> {
        find(rows(self.glyphs), page)
    }
}

type Done = Result<(), OutputError>;

impl OutputDev for Layout<'_> {
    fn begin_page(&mut self, page: u32, media: &MediaBox, art: Option<(f64, f64, f64, f64)>) -> Done {
        self.text.begin_page(page, media, art)
    }
    fn end_page(&mut self) -> Done {
        self.text.end_page()
    }
    fn output_character(&mut self, at: &Transform, width: f64, spacing: f64, font_size: f64, char: &str) -> Done {
        // Повернутий текст (підписи осей, штамп arXiv на полі) до таблиць не належить.
        if at.m12.abs() < 1e-3 && at.m11 > 0.0 {
            let size = (font_size * at.m11 * font_size * at.m22.abs()).sqrt();
            if !char.trim().is_empty() && size > 0.0 {
                self.glyphs.push(Glyph { x: at.m31, end: at.m31 + width * size, y: at.m32, size, text: unligatured(char) });
            }
        }
        self.text.output_character(at, width, spacing, font_size, char)
    }
    fn begin_word(&mut self) -> Done {
        self.text.begin_word()
    }
    fn end_word(&mut self) -> Done {
        self.text.end_word()
    }
    fn end_line(&mut self) -> Done {
        self.text.end_line()
    }
}

/// «ﬁ» одним знаком шрифту: інакше «fine» і «ﬁne» були б різними словами.
pub fn unligatured(text: &str) -> String {
    [("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬀ", "ff"), ("ﬃ", "ffi"), ("ﬄ", "ffl"), ("ﬅ", "st"), ("ﬆ", "st")].iter().fold(text.to_owned(), |t, (from, to)| if t.contains(from) { t.replace(from, to) } else { t })
}

#[derive(Clone, Debug)]
struct Cell {
    x: f64,
    end: f64,
    text: String,
}

#[derive(Clone, Debug)]
struct Row {
    y: f64,
    size: f64,
    cells: Vec<Cell>,
}

/// Літери одного рядка сторінки, зібрані в шматки: між словами проміжок вузький, між стовпцями широкий.
fn rows(mut glyphs: Vec<Glyph>) -> Vec<Row> {
    glyphs.sort_by(|a, b| b.y.total_cmp(&a.y));
    let mut lines: Vec<Vec<Glyph>> = Vec::new();
    for glyph in glyphs {
        // Індекси й степені трохи зміщені, але лишаються у своєму рядку.
        match lines.last_mut().filter(|line| line[0].y - glyph.y < 0.45 * line[0].size.max(glyph.size)) {
            Some(line) => line.push(glyph),
            None => lines.push(vec![glyph]),
        }
    }
    lines.into_iter().map(|mut line| {
        line.sort_by(|a, b| a.x.total_cmp(&b.x));
        let size = line.iter().map(|g| g.size).fold(0.0, f64::max);
        let mut cells: Vec<Cell> = Vec::new();
        for glyph in &line {
            // Сусідні числа належать різним стовпцям і тоді, коли стовпці стоять тісно.
            let numeric = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit() || matches!(c, '-' | '–' | '—'));
            let limit = |cell: &Cell| if numeric(cell.text.chars().last()) && numeric(glyph.text.chars().next()) { 0.5 } else { 0.9 };
            match cells.last_mut().filter(|cell| glyph.x - cell.end < size * limit(cell)) {
                Some(cell) => {
                    if glyph.x - cell.end > size * 0.15 {
                        cell.text.push(' ');
                    }
                    cell.text.push_str(&glyph.text);
                    cell.end = cell.end.max(glyph.end);
                }
                None => cells.push(Cell { x: glyph.x, end: glyph.end, text: glyph.text.clone() }),
            }
        }
        Row { y: line[0].y, size, cells }
    }).collect()
}

/// Сторінка у дві колонки має порожню смугу посередині; тоді таблиця займає лише свою половину.
fn middle(rows: &[Row]) -> Option<f64> {
    let left = rows.iter().flat_map(|r| &r.cells).map(|c| c.x).fold(f64::MAX, f64::min);
    let right = rows.iter().flat_map(|r| &r.cells).map(|c| c.end).fold(f64::MIN, f64::max);
    let middle = (left + right) / 2.0;
    let crossing = rows.iter().filter(|r| r.cells.iter().any(|c| c.x < middle && c.end > middle)).count();
    (rows.len() >= 12 && crossing * 3 < rows.len()).then_some(middle)
}

fn within(row: &Row, from: f64, to: f64) -> Option<Row> {
    let cells: Vec<Cell> = row.cells.iter().filter(|c| { let at = (c.x + c.end) / 2.0; at >= from && at <= to }).cloned().collect();
    (!cells.is_empty()).then(|| Row { cells, ..row.clone() })
}

fn find(rows: Vec<Row>, page: u32) -> Vec<Embedded> {
    static CAPTION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?i:table|таблиця|табл\.)\s*([0-9]{1,3}(?:\.[0-9]{1,3})*|[IVXLC]{1,6}|[A-ZА-Я]\.?[0-9]{1,2})(?:[.:\s—–|-]|$)").expect("вираз перевірено тестами")
    });
    let middle = middle(&rows);
    let mut out: Vec<Embedded> = Vec::new();
    for (at, row) in rows.iter().enumerate() {
        for cell in &row.cells {
            let Some(found) = CAPTION.captures(&cell.text) else { continue };
            // «Table 2 shows that…» посеред тексту — згадка, а не підпис.
            let rest = cell.text[found[0].len()..].trim_start();
            if rest.starts_with(|c: char| c.is_lowercase()) && !found[0].ends_with(['.', ':']) {
                continue;
            }
            let (from, to) = match middle {
                Some(m) if cell.end < m + 2.0 * row.size => (f64::MIN, m),
                Some(m) if cell.x > m - 2.0 * row.size => (m, f64::MAX),
                _ => (f64::MIN, f64::MAX),
            };
            let below: Vec<Row> = rows[at + 1..].iter().filter_map(|r| within(r, from, to)).collect();
            let above: Vec<Row> = rows[..at].iter().rev().filter_map(|r| within(r, from, to)).collect();
            let (down, more) = body(row, &below);
            let (mut up, _) = body(row, &above);
            up.reverse();
            // Підпис буває над таблицею і під нею: таблиця там, де більше рядків зі стовпцями.
            let (down, up) = (grid(down), grid(up));
            let height = |t: &Option<Table>| t.as_ref().map_or(0, |t| t.rows.len());
            let under = height(&down) >= height(&up);
            let mut caption = cell.text.clone();
            if under {
                for line in more {
                    caption.push(' ');
                    caption.push_str(&line);
                }
            }
            let Some(table) = (if under { down } else { up }) else { continue };
            let number = found[1].to_owned();
            if !out.iter().any(|t| t.number == number) {
                out.push(Embedded { number, caption, page, table });
            }
        }
    }
    out
}

/// Рядки таблиці, що йдуть від підпису, і продовження самого підпису перед ними.
fn body(caption: &Row, rows: &[Row]) -> (Vec<Row>, Vec<String>) {
    const MAX_CAPTION: usize = 6;
    let mut table: Vec<Row> = Vec::new();
    let mut lead = Vec::new();
    let mut last = caption.y;
    for (i, row) in rows.iter().enumerate() {
        let gap = (row.y - last).abs();
        let size = row.size.max(caption.size);
        if table.is_empty() {
            if gap > size * 4.0 || lead.len() > MAX_CAPTION {
                break;
            }
            if row.cells.len() < 2 {
                lead.push(row.cells[0].text.clone());
                last = row.y;
                continue;
            }
        } else if gap > size * 3.0 {
            break;
        } else if row.cells.len() < 2 && rows.get(i + 1).is_none_or(|next| next.cells.len() < 2 || (next.y - row.y).abs() > size * 3.0) {
            // Поодинокий підзаголовок усередині таблиці лишається, звичайний текст після неї — ні.
            break;
        }
        last = row.y;
        table.push(row.clone());
    }
    (table, lead)
}

/// Розкладає шматки рядків по стовпцях. Стовпці задають рядки, де заповнено найбільше клітинок.
fn grid(rows: Vec<Row>) -> Option<Table> {
    let widest = rows.iter().map(|r| r.cells.len()).max()?;
    if rows.len() < 2 || widest < 2 {
        return None;
    }
    let mut columns: Vec<(f64, f64)> = Vec::new();
    for row in rows.iter().filter(|r| r.cells.len() == widest) {
        for cell in &row.cells {
            columns.push((cell.x, cell.end));
        }
    }
    columns.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (x, end) in columns {
        match merged.last_mut().filter(|last| x < last.1) {
            Some(last) => last.1 = last.1.max(end),
            None => merged.push((x, end)),
        }
    }
    if merged.len() < 2 {
        return None;
    }
    let distance = |cell: &Cell, (x, end): (f64, f64)| {
        let overlap = cell.end.min(end) - cell.x.max(x);
        if overlap > 0.0 { -overlap } else { (cell.x - end).max(x - cell.end) }
    };
    let filled: Vec<Vec<String>> = rows.iter().map(|row| {
        let mut line = vec![String::new(); merged.len()];
        for cell in &row.cells {
            let column = (0..merged.len()).min_by(|&a, &b| distance(cell, merged[a]).total_cmp(&distance(cell, merged[b]))).unwrap_or(0);
            if !line[column].is_empty() {
                line[column].push(' ');
            }
            line[column].push_str(&cell.text);
        }
        line
    }).collect();
    // Абзаци у дві колонки поруч із підписом теж стоять рядами, але їхні рядки довгі.
    let cells: Vec<usize> = filled.iter().flatten().filter(|c| !c.is_empty()).map(|c| c.chars().count()).collect();
    if merged.len() == 2 && cells.iter().filter(|n| **n > 32).count() * 2 > cells.len() {
        return None;
    }
    // Два стовпці без жодного числа — це радше список або текст у дві колонки.
    let numbers = filled.iter().skip(1).flatten().filter(|c| c.contains(|c: char| c.is_ascii_digit())).count();
    if numbers == 0 && (merged.len() < 3 || filled.len() < 3) {
        return None;
    }
    Table::new(String::new(), filled)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(y: f64, cells: &[(f64, &str)]) -> Row {
        Row { y, size: 10.0, cells: cells.iter().map(|(x, t)| Cell { x: *x, end: x + t.chars().count() as f64 * 5.0, text: (*t).into() }).collect() }
    }

    #[test]
    fn table_under_its_caption() {
        let found = find(vec![
            row(700.0, &[(50.0, "Table 1 shows that models differ in many ways and so on.")]),
            row(660.0, &[(50.0, "Table 1: Accuracy of the models")]),
            row(648.0, &[(50.0, "on the test set.")]),
            row(630.0, &[(50.0, "Model"), (150.0, "Accuracy"), (250.0, "F1")]),
            row(618.0, &[(50.0, "Baseline"), (160.0, "71.2"), (250.0, "0.69")]),
            row(606.0, &[(50.0, "Ours"), (160.0, "84.5"), (250.0, "0.83")]),
            row(570.0, &[(50.0, "The next paragraph starts here.")]),
        ], 3);
        assert_eq!(found.len(), 1);
        let t = &found[0];
        assert_eq!((t.number.as_str(), t.page, t.caption.as_str()), ("1", 3, "Table 1: Accuracy of the models on the test set."));
        assert_eq!(t.table.header, ["Model", "Accuracy", "F1"]);
        assert_eq!(t.table.rows, [["Baseline", "71.2", "0.69"], ["Ours", "84.5", "0.83"]]);
    }

    #[test]
    fn caption_below_and_empty_cells() {
        let found = find(vec![
            row(630.0, &[(50.0, "Група"), (150.0, "n"), (250.0, "Середнє")]),
            row(618.0, &[(50.0, "Сон"), (150.0, "20"), (250.0, "14,2")]),
            row(606.0, &[(50.0, "Контроль"), (250.0, "11,8")]),
            row(585.0, &[(50.0, "Таблиця 2. Відтворення слів")]),
        ], 5);
        assert_eq!(found[0].table.rows[1], ["Контроль", "", "11,8"]);
    }

    #[test]
    fn a_wide_table_above_two_columns_of_text() {
        let mut page = vec![
            row(720.0, &[(50.0, "System"), (200.0, "MNLI"), (300.0, "QQP")]),
            row(708.0, &[(50.0, "BERT"), (200.0, "86.7"), (300.0, "72.1")]),
            row(690.0, &[(50.0, "Table 2.1: GLUE test results for all of the systems that were compared in this work.")]),
        ];
        page.extend((0..12).map(|i| row(670.0 - 12.0 * f64::from(i), &[(50.0, "we use a batch size of 32 and tune for 3 epochs"), (330.0, "the task is to predict the answer in the text")])));
        let found = find(page, 6);
        assert_eq!((found[0].number.as_str(), &found[0].table.rows[0]), ("2.1", &vec!["BERT".to_owned(), "86.7".into(), "72.1".into()]));
    }

    #[test]
    fn a_column_of_text_is_not_a_table() {
        let mut page: Vec<Row> = (0..20).map(|i| row(700.0 - 12.0 * f64::from(i), &[(50.0, "left column text goes here"), (320.0, "right column text goes here")])).collect();
        page[4].cells[0].text = "Table 3: Results".into();
        assert!(find(page, 1).is_empty());
    }
}
