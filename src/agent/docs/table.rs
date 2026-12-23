//! Підрахунки в таблицях. Мала модель помиляється, додаючи навіть десяток чисел, тому вона лише
//! називає стовпець і дію, а рахує сервер.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};

use anyhow::{bail, Context, Result};
use chrono::{Datelike, NaiveDate};
use serde_json::{json, Value};

use super::stems;
use crate::agent::calc;

const SHOW_ROWS: usize = 20;
/// Початки назв місяців у різних відмінках; «квіти» чи «трава» сюди не потрапляють.
const MONTHS: [&[&str]; 12] = [
    &["січн", "січен"], &["лютий", "лютого", "лютому"], &["берез"], &["квітн", "квітен"], &["травн", "травен"], &["червн", "червен"],
    &["липн", "липен"], &["серпн", "серпен"], &["вересн", "вересен"], &["жовтн", "жовтен"], &["листопад"], &["грудн", "груден"],
];
/// Початки слів, які не звужують запит: питання про суму чи назва самої дії.
const NEUTRAL: [&str; 34] = [
    "скільк", "сум", "разом", "всього", "усього", "загал", "середн", "найбіл", "максим", "найдорож", "найменш", "мінім", "найдеш", "кількіст", "разів",
    "рядк", "витрат", "витрач", "потрат", "прода", "купи", "куплен", "заплат", "сплат", "пішло", "кошту", "грн", "грив", "файл", "таблиц", "кожн",
    "порах", "підрах", "розбив",
];

pub struct Table {
    /// Назва аркуша; порожня для CSV.
    pub name: String,
    pub header: Vec<String>,
    pub rows: Vec<Vec<String>>,
    /// Номер першого рядка даних у файлі, як його показує Excel.
    pub first_row: usize,
}

/// Число з тексту: «1 234,56», «1,234.56», «850 грн», «12%».
pub fn number(text: &str) -> Option<f64> {
    let mut s: String = text.chars().filter(|c| !c.is_whitespace() && *c != '\u{a0}' && *c != '\u{202f}').collect();
    s = s.replace('−', "-");
    for unit in ["грн.", "грн", "₴", "uah", "usd", "eur", "$", "€", "%"] {
        let lower = s.to_lowercase();
        if let Some(rest) = lower.strip_suffix(unit).or_else(|| lower.strip_prefix(unit)) {
            s = rest.to_owned();
            break;
        }
    }
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    let unsigned = s.strip_prefix('-').unwrap_or(&s);
    if !unsigned.starts_with(|c: char| c.is_ascii_digit()) || !unsigned.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | 'e' | 'E' | '-' | '+')) {
        return None;
    }
    let normal = match (s.rfind(','), s.rfind('.')) {
        // Останній розділювач — десятковий, інший ділить тисячі.
        (Some(comma), Some(dot)) if comma > dot => s.replace('.', "").replace(',', "."),
        (Some(_), Some(_)) => s.replace(',', ""),
        (Some(_), None) if s.matches(',').count() == 1 => s.replace(',', "."),
        (Some(_), None) if s.split(',').skip(1).all(|g| g.len() == 3 && digits(g)) => s.replace(',', ""),
        (Some(_), None) => return None,
        _ => s,
    };
    normal.parse().ok().filter(|n: &f64| n.is_finite())
}

/// Дата з клітинки або умови: «2026-11-05», «05.11.2026», з часом або без.
pub fn date(text: &str) -> Option<NaiveDate> {
    let day = text.split(['T', ' ']).next()?;
    ["%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y"].iter().find_map(|f| NaiveDate::parse_from_str(day, f).ok()).filter(|d| (1000..3000).contains(&d.year()))
}

fn key(text: &str) -> String {
    text.trim().to_lowercase().replace(['’', 'ʼ'], "'")
}

impl Table {
    /// Заголовок — перший рядок, де заповнено більшість клітинок. Порожні рядки пропускаються.
    pub fn new(name: String, rows: Vec<Vec<String>>) -> Option<Self> {
        let filled = |r: &Vec<String>| r.iter().filter(|c| !c.is_empty()).count();
        let widest = rows.iter().take(50).map(filled).max().filter(|n| *n > 0)?;
        let top = rows.iter().position(|r| filled(r) * 2 > widest)?;
        let width = rows.iter().skip(top).map(Vec::len).max()?;
        let mut header = rows[top].clone();
        header.resize(width, String::new());
        for (i, title) in header.iter_mut().enumerate() {
            if title.is_empty() {
                *title = format!("стовпець {}", i + 1);
            }
        }
        let rows = rows.into_iter().skip(top + 1).map(|mut r| { r.resize(width, String::new()); r }).collect::<Vec<_>>();
        // Порожні рядки лишаються лише для нумерації, якщо вони всередині таблиці.
        let last = rows.iter().rposition(|r| filled(r) > 0).map_or(0, |i| i + 1);
        Some(Table { name, header, rows: rows.into_iter().take(last).collect(), first_row: top + 2 })
    }

    pub fn column(&self, name: &str) -> Result<usize> {
        let wanted = key(name);
        if let Some(i) = self.header.iter().position(|h| key(h) == wanted) {
            return Ok(i);
        }
        let near: Vec<usize> = self.header.iter().enumerate()
            .filter(|(_, h)| !wanted.is_empty() && (key(h).contains(&wanted) || wanted.contains(&key(h)))).map(|(i, _)| i).collect();
        match near[..] {
            [i] => Ok(i),
            _ => bail!("немає стовпця «{name}». Є: {}", self.header.join(", ")),
        }
    }

    /// Дати й ціни з таблиці котирувань. З кількох цін береться скоригована або ціна закриття.
    pub fn prices(&self) -> Result<Vec<(NaiveDate, f64)>> {
        const NAMES: &[&str] = &["adj close", "adjusted close", "close", "закритт", "ціна", "price", "курс", "rate", "value", "значення"];
        let columns = 0..self.header.len();
        let day = columns.clone().find(|c| self.share(*c, |cell| date(cell).is_some())).context("немає стовпця з датами")?;
        let numeric: Vec<usize> = columns.filter(|c| *c != day && self.numeric(*c)).collect();
        let price = NAMES.iter().find_map(|name| numeric.iter().find(|c| key(&self.header[**c]).contains(name)))
            .or(if let [one] = &numeric[..] { Some(one) } else { None })
            .with_context(|| format!("не зрозуміло, де ціна. Назвіть потрібний стовпець «Ціна». Є: {}", self.header.join(", ")))?;
        Ok(self.rows.iter().filter_map(|row| Some((date(&row[day])?, number(&row[*price])?))).collect())
    }

    fn numeric(&self, column: usize) -> bool {
        self.share(column, |c| number(c).is_some())
    }

    /// Стовпці, підсумки числових стовпців і перші рядки.
    pub fn overview(&self) -> String {
        let mut out = format!("{} рядків. Стовпці:", self.rows.iter().filter(|r| r.iter().any(|c| !c.is_empty())).count());
        for (i, title) in self.header.iter().enumerate().take(20) {
            if self.numeric(i) {
                let values: Vec<f64> = self.rows.iter().filter_map(|r| number(&r[i])).collect();
                let sum: f64 = values.iter().sum();
                let (min, max) = values.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
                out.push_str(&format!("\n- {title}: сума {}, від {} до {}", show(sum), show(min), show(max)));
            } else {
                let mut values: Vec<&str> = self.rows.iter().map(|r| r[i].as_str()).filter(|c| !c.is_empty()).collect();
                values.sort_unstable();
                values.dedup();
                let list = if values.len() <= 6 { format!(": {}", values.join(", ")) } else { String::new() };
                out.push_str(&format!("\n- {title}: {} різних значень{list}", values.len()));
            }
        }
        out.push_str(&format!("\nПерші рядки:\n{}", self.header.join(" | ")));
        for row in self.rows.iter().take(3) {
            out.push_str(&format!("\n{}", row.join(" | ")));
        }
        out
    }

    /// `where`: «Місто=Київ», «Сума>1000», «Назва~кава»; кілька умов через «;» мають справдитися всі.
    fn matching(&self, filter: &str) -> Result<Vec<&Vec<String>>> {
        let mut conditions = Vec::new();
        for part in filter.split(';').map(str::trim).filter(|p| !p.is_empty()) {
            let (at, op) = ["!=", ">=", "<=", "=", ">", "<", "~"].iter()
                .filter_map(|op| part.find(op).map(|i| (i, *op)))
                .min_by_key(|(i, op)| (*i, std::cmp::Reverse(op.len())))
                .with_context(|| format!("умова «{part}» має бути на зразок Місто=Київ, Сума>1000 або Назва~кава"))?;
            conditions.push((self.column(&part[..at])?, op, part[at + op.len()..].trim().trim_matches(['"', '\'', '«', '»']).to_owned()));
        }
        Ok(self.rows.iter().filter(|r| r.iter().any(|c| !c.is_empty())).filter(|row| conditions.iter().all(|(column, op, wanted)| {
            let cell = &row[*column];
            if *op == "~" {
                return key(cell).contains(&key(wanted));
            }
            // Порожня клітинка не менша й не більша за жодне число.
            let order = match (number(cell), number(wanted)) {
                (Some(a), Some(b)) => a.partial_cmp(&b),
                _ if date(cell).is_some() && date(wanted).is_some() => date(cell).partial_cmp(&date(wanted)),
                _ if !cell.is_empty() => Some(key(cell).cmp(&key(wanted))),
                _ => None,
            };
            match *op {
                "=" => order == Some(Ordering::Equal),
                "!=" => order != Some(Ordering::Equal),
                ">" => order == Some(Ordering::Greater),
                "<" => order == Some(Ordering::Less),
                ">=" => matches!(order, Some(Ordering::Greater | Ordering::Equal)),
                _ => matches!(order, Some(Ordering::Less | Ordering::Equal)),
            }
        })).collect())
    }

    fn share(&self, column: usize, test: impl Fn(&str) -> bool) -> bool {
        let values: Vec<&String> = self.rows.iter().map(|r| &r[column]).filter(|c| c.contains(char::is_alphanumeric)).take(500).collect();
        !values.is_empty() && values.iter().filter(|v| test(v)).count() * 10 >= values.len() * 8
    }

    /// Запит до таблиці зі звичайного питання: «скільки я витратив на їжу в листопаді».
    /// None, якщо хоч щось неоднозначне: тоді модель побачить огляд таблиці й складе запит сама.
    pub fn understand(&self, question: &str) -> Option<Value> {
        let lower = question.to_lowercase();
        let has = |options: &[&str]| options.iter().any(|o| lower.contains(o));
        let op = if has(&["середн", "average"]) {
            "avg"
        } else if has(&["найбільш", "максим", "найдорож"]) {
            "max"
        } else if has(&["найменш", "мінім", "найдешев"]) {
            "min"
        } else if has(&["скільки разів", "скільки рядків", "кількість", "how many"]) {
            "count"
        } else if has(&["скільки", "сума", "суму", "разом", "всього", "усього", "загалом", "total", "how much", "sum"]) {
            "sum"
        } else {
            return None;
        };
        if has(&["тиж", "вчора", "сьогодні", "квартал", "більше ніж", "менше ніж", "понад", "крім", "без ", "не ", "порівня", "різниц", "відсот", "після ", "до ", "між"]) {
            return None;
        }
        let asked: HashSet<String> = stems(question).into_iter().collect();
        let names = |i: usize| -> bool { stems(&self.header[i]).iter().any(|s| asked.contains(s)) };
        let numeric: Vec<usize> = (0..self.header.len()).filter(|i| self.numeric(*i) && !["№", "id", "рік", "номер", "n"].contains(&key(&self.header[*i]).as_str())).collect();
        let named: Vec<usize> = numeric.iter().copied().filter(|i| names(*i)).collect();
        let column = match (&named[..], &numeric[..]) {
            ([one], _) | ([], [one]) => *one,
            _ if op == "count" => 0,
            _ => return None,
        };
        let mut filters = Vec::new();
        let dates = (0..self.header.len()).find(|i| self.share(*i, |c| date(c).is_some()));
        for i in (0..self.header.len()).filter(|i| !numeric.contains(i) && Some(*i) != dates) {
            let values: HashSet<&str> = self.rows.iter().map(|r| r[i].as_str()).filter(|c| !c.is_empty()).collect();
            let hits: Vec<&str> = values.into_iter().filter(|v| {
                let parts = stems(v);
                !parts.is_empty() && !v.contains([';', '=', '<', '>', '~']) && parts.iter().all(|p| asked.contains(p))
            }).collect();
            match hits[..] {
                [] => {}
                [one] => filters.push(format!("{}={one}", self.header[i])),
                // «На їжу й транспорт» — дві групи, одним підрахунком не відповісти.
                _ => return None,
            }
        }
        // Період або порівняння, яке не вдалося розібрати, дало б хибне число.
        let words: Vec<&str> = lower.split(|c: char| !(c.is_alphanumeric() || matches!(c, '\'' | '’' | 'ʼ'))).filter(|w| !w.is_empty()).collect();
        let is_month = |word: &str, month: &[&str]| month.iter().any(|m| word.starts_with(m));
        let months: Vec<u32> = MONTHS.iter().enumerate().filter(|(_, m)| words.iter().any(|w| is_month(w, m))).map(|(i, _)| i as u32 + 1).collect();
        let years: Vec<i32> = question.split(|c: char| !c.is_ascii_digit()).filter(|w| w.len() == 4).filter_map(|w| w.parse().ok()).filter(|y| (1990..2100).contains(y)).collect();
        if !months.is_empty() || !years.is_empty() {
            let column = dates?;
            let present: HashSet<(i32, u32)> = self.rows.iter().filter_map(|r| date(&r[column])).map(|d| (d.year(), d.month())).collect();
            let year = match (&years[..], &months[..]) {
                ([year], _) => *year,
                ([], [month]) => {
                    let mut years: Vec<i32> = present.iter().filter(|(_, m)| m == month).map(|(y, _)| *y).collect();
                    match (years.pop(), years.is_empty()) { (Some(year), true) => year, _ => return None }
                }
                _ => return None,
            };
            let (from, to) = match months[..] {
                [] => (NaiveDate::from_ymd_opt(year, 1, 1)?, NaiveDate::from_ymd_opt(year + 1, 1, 1)?),
                [m] => {
                    let from = NaiveDate::from_ymd_opt(year, m, 1)?;
                    (from, from.checked_add_months(chrono::Months::new(1))?)
                }
                _ => return None,
            };
            filters.push(format!("{0}>={from}; {0}<{to}", self.header[column]));
        }
        let group = (0..self.header.len()).find(|i| !numeric.contains(i) && Some(*i) != dates && names(*i) && has(&["по ", "за ", "кожн", "розбив"]));
        // Невідоме слово може бути умовою, якої тут не видно, тож мовчки рахувати все не можна.
        let mut known: HashSet<String> = stems(&self.header[column]).into_iter().chain(filters.iter().flat_map(|f| stems(f))).collect();
        known.extend(group.iter().flat_map(|i| stems(&self.header[*i])));
        let period = !months.is_empty() || !years.is_empty();
        let explained = |w: &str| {
            NEUTRAL.iter().any(|n| w.starts_with(n)) || MONTHS.iter().any(|m| is_month(w, m)) || (period && (w.starts_with("рок") || w.starts_with("рік") || w.starts_with("місяц")))
                || stems(w).iter().all(|s| known.contains(s))
        };
        if !words.iter().all(|w| explained(w)) || (group.is_some() && !filters.is_empty()) {
            return None;
        }
        // Доходи й витрати в одному стовпці: загальна сума не відповість на «скільки витратив».
        let signs: HashSet<bool> = self.rows.iter().filter_map(|r| number(&r[column])).filter(|n| *n != 0.0).map(|n| n > 0.0).collect();
        if op == "sum" && signs.len() > 1 {
            return None;
        }
        let mut query = json!({"op": op});
        if op != "count" {
            query["column"] = self.header[column].clone().into();
        }
        if !filters.is_empty() {
            query["where"] = filters.join("; ").into();
        } else if let Some(i) = group {
            query["group_by"] = self.header[i].clone().into();
        }
        Some(query)
    }

    pub fn query(&self, args: &Value) -> Result<String> {
        let text = |k: &str| args[k].as_str().map(str::trim).filter(|s| !s.is_empty());
        let filter = text("where").unwrap_or_default();
        let rows = self.matching(filter)?;
        let scope = if filter.is_empty() { String::new() } else { format!(" (де {filter})") };
        let op = text("op").unwrap_or("list").to_lowercase();
        if rows.is_empty() {
            return Ok(format!("Немає рядків{scope}."));
        }
        if op == "list" {
            let mut out = format!("Знайдено рядків: {}{scope}\n{}", rows.len(), self.header.join(" | "));
            for row in rows.iter().take(SHOW_ROWS) {
                out.push_str(&format!("\n{}", row.join(" | ")));
            }
            if rows.len() > SHOW_ROWS {
                out.push_str(&format!("\n…і ще {}", rows.len() - SHOW_ROWS));
            }
            return Ok(out);
        }
        let column = match text("column") {
            Some(name) => Some(self.column(name)?),
            None if op == "count" => None,
            None => bail!("для {op} потрібен column. Є: {}", self.header.join(", ")),
        };
        let label = match (op.as_str(), column) {
            ("count", _) => "Кількість рядків".to_owned(),
            ("sum", Some(c)) => format!("Сума «{}»", self.header[c]),
            ("avg", Some(c)) => format!("Середнє «{}»", self.header[c]),
            ("min", Some(c)) => format!("Мінімум «{}»", self.header[c]),
            ("max", Some(c)) => format!("Максимум «{}»", self.header[c]),
            _ => bail!("невідома дія «{op}»; є sum, avg, min, max, count, list"),
        };
        let mut skipped = 0;
        let mut compute = |rows: &[&Vec<String>]| -> Option<f64> {
            let Some(column) = column.filter(|_| op != "count") else { return Some(rows.len() as f64) };
            let values: Vec<f64> = rows.iter().filter_map(|r| number(&r[column])).collect();
            skipped += rows.len() - values.len();
            let sum: f64 = values.iter().sum();
            match op.as_str() {
                _ if values.is_empty() => None,
                "sum" => Some(sum),
                "avg" => Some(sum / values.len() as f64),
                "min" => values.into_iter().reduce(f64::min),
                _ => values.into_iter().reduce(f64::max),
            }
        };
        let mut out = match text("group_by") {
            Some(name) => {
                let by = self.column(name)?;
                let mut groups: BTreeMap<&str, Vec<&Vec<String>>> = BTreeMap::new();
                for row in &rows {
                    groups.entry(row[by].as_str()).or_default().push(row);
                }
                let mut values: Vec<(&str, f64)> = groups.into_iter().filter_map(|(k, rows)| Some((k, compute(&rows)?))).collect();
                values.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut out = format!("{label} за «{}»{scope}:", self.header[by]);
                for (name, value) in values.iter().take(SHOW_ROWS) {
                    out.push_str(&format!("\n- {}: {}", if name.is_empty() { "(порожньо)" } else { name }, show(*value)));
                }
                if values.len() > SHOW_ROWS {
                    out.push_str(&format!("\n…і ще {} груп", values.len() - SHOW_ROWS));
                }
                out
            }
            None => match compute(&rows) {
                Some(value) if op == "count" => format!("{label}{scope}: {}", show(value)),
                Some(value) => format!("{label}{scope}: {} (рядків: {})", show(value), rows.len()),
                None => bail!("у стовпці немає чисел"),
            },
        };
        if skipped > 0 {
            out.push_str(&format!("\nПропущено клітинок без числа: {skipped}"));
        }
        Ok(out)
    }
}

/// Округлення прибирає двійковий шум на зразок 0.30000000000000004.
fn show(value: f64) -> String {
    calc::format((value * 1e6).round() / 1e6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn table() -> Table {
        let rows = [
            "Витрати за грудень||", "||", "Дата|Категорія|Сума", "2026-12-01|Їжа|1 200,50", "2026-12-02|Транспорт|80 грн",
            "2026-12-05|Їжа|799,5", "2026-12-09|Подарунки|—",
        ].iter().map(|r| r.split('|').map(str::to_owned).collect()).collect();
        Table::new(String::new(), rows).unwrap()
    }

    #[test]
    fn reads_numbers_in_local_formats() {
        for (text, want) in [("1 234,56", 1234.56), ("1,234.56", 1234.56), ("1.234,56", 1234.56), ("850 грн", 850.0), ("₴12", 12.0), ("−3,5", -3.5), ("12%", 12.0), ("1,234,567", 1234567.0)] {
            assert_eq!(number(text), Some(want), "{text}");
        }
        for text in ["", "—", "2026-12-01", "кв. 5", "1,2,3", "12.12.2026"] {
            assert_eq!(number(text), None, "{text}");
        }
    }

    #[test]
    fn counts_without_the_model() {
        let t = table();
        assert_eq!(t.header, ["Дата", "Категорія", "Сума"]);
        assert_eq!(t.first_row, 4);
        let q = |args: Value| t.query(&args).unwrap();
        assert_eq!(q(json!({"op": "sum", "column": "сума"})), "Сума «Сума»: 2080 (рядків: 4)\nПропущено клітинок без числа: 1");
        assert_eq!(q(json!({"op": "sum", "column": "Сума", "where": "Категорія=їжа"})), "Сума «Сума» (де Категорія=їжа): 2000 (рядків: 2)");
        assert!(q(json!({"op": "sum", "column": "Сума", "group_by": "Категорія"})).contains("- Їжа: 2000\n- Транспорт: 80"));
        assert_eq!(q(json!({"op": "count", "where": "Дата>=2026-12-02; Дата<2026-12-09"})), "Кількість рядків (де Дата>=2026-12-02; Дата<2026-12-09): 2");
        assert!(q(json!({"where": "Категорія~трансп"})).contains("2026-12-02 | Транспорт"));
        assert_eq!(q(json!({"op": "count", "where": "Категорія=Книги"})), "Немає рядків (де Категорія=Книги).");
        assert!(t.query(&json!({"op": "sum", "column": "Ціна"})).unwrap_err().to_string().contains("Дата, Категорія, Сума"));
        let ask = |q: &str| t.understand(q);
        assert_eq!(ask("Скільки я витратив на їжу?"), Some(json!({"op": "sum", "column": "Сума", "where": "Категорія=Їжа"})));
        assert_eq!(ask("Яка сума за кожною категорією?"), Some(json!({"op": "sum", "column": "Сума", "group_by": "Категорія"})));
        assert_eq!(ask("Скільки витрачено в грудні?"), Some(json!({"op": "sum", "column": "Сума", "where": "Дата>=2026-12-01; Дата<2027-01-01"})));
        for unclear in ["Скільки витрачено в листопаді?", "Скільки пішло на їжу й транспорт?", "Скільки витратив минулого тижня?", "Скільки витратив на ліки?", "Скільки витратила Олена?", "Що тут написано?"] {
            assert_eq!(ask(unclear), None, "{unclear}");
        }
        assert!(t.overview().contains("Категорія: 3 різних значень: Їжа, Подарунки, Транспорт"));
    }
}
