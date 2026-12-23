//! Показ тексту: відповіді з простим Markdown, блоки коду, diff і кроки агента.

use eframe::egui;
use egui::text::{LayoutJob, TextFormat};
use egui::{Color32, FontId, RichText};

use crate::highlight::{highlight, Kind};
use crate::theme::{palette, quiet};

/// Текст відповіді: заголовки, списки, **жирний**, `код` і блоки ``` з кнопкою «Копіювати».
pub fn rich_text(ui: &mut egui::Ui, text: &str, idx: usize) {
    for (n, (is_code, lang, part)) in split_code(text).into_iter().enumerate() {
        if !is_code {
            let t = part.trim_matches('\n');
            if !t.is_empty() {
                let job = markdown(ui, t);
                ui.add(egui::Label::new(job).wrap().selectable(true));
            }
            continue;
        }
        let p = palette(ui);
        egui::Frame::new()
            .fill(p.code)
            .stroke(egui::Stroke::new(1.0, p.border))
            .corner_radius(8.0)
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(if lang.is_empty() { "код" } else { lang.as_str() }).small().weak());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if quiet(ui, RichText::new("Копіювати").small(), "Копіювати код").clicked() {
                            ui.ctx().copy_text(part.clone());
                        }
                    });
                });
                egui::ScrollArea::both()
                    .id_salt(("code", idx, n))
                    .max_width(ui.available_width())
                    .max_height(320.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        if lang == "diff" {
                            ui.add(egui::Label::new(diff(ui, &part)).extend().selectable(true));
                        } else {
                            ui.add(egui::Label::new(code(ui, &part, &lang)).extend().selectable(true));
                        }
                    });
            });
    }
}

fn markdown(ui: &egui::Ui, text: &str) -> LayoutJob {
    let p = palette(ui);
    let body = egui::TextStyle::Body.resolve(ui.style());
    let mut job = LayoutJob::default();
    for (n, line) in text.lines().enumerate() {
        if n > 0 {
            job.append("\n", 0.0, TextFormat::simple(body.clone(), p.text));
        }
        let trimmed = line.trim_start();
        let level = trimmed.bytes().take_while(|b| *b == b'#').count();
        if (1..=4).contains(&level) && trimmed[level..].starts_with(' ') {
            let size = body.size * if level <= 2 { 1.25 } else { 1.1 };
            job.append(&trimmed[level + 1..].replace("**", ""), 0.0, TextFormat::simple(FontId::proportional(size), p.strong));
            continue;
        }
        let mut rest = line;
        if let Some(item) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
            let indent = line.len() - trimmed.len();
            job.append(&format!("{}•  ", " ".repeat(indent)), 0.0, TextFormat::simple(body.clone(), p.muted));
            rest = item;
        }
        for (kind, part) in inline(rest) {
            let format = match kind {
                Inline::Text => TextFormat::simple(body.clone(), p.text),
                Inline::Bold => TextFormat::simple(body.clone(), p.strong),
                Inline::Code => TextFormat { background: p.card, ..TextFormat::simple(FontId::monospace(body.size * 0.92), p.strong) },
            };
            job.append(part, 0.0, format);
        }
    }
    job
}

#[derive(Debug, PartialEq, Clone, Copy)]
enum Inline {
    Text,
    Bold,
    Code,
}

/// Ділить рядок на звичайний текст, **жирний** і `код`. Незакрита позначка лишається текстом.
fn inline(line: &str) -> Vec<(Inline, &str)> {
    let mut out = Vec::new();
    let (mut start, mut at) = (0, 0);
    while let Some(found) = line[at..].find(['`', '*']) {
        let open = at + found;
        let (mark, kind) = if line[open..].starts_with("**") {
            ("**", Inline::Bold)
        } else if line[open..].starts_with('`') {
            ("`", Inline::Code)
        } else {
            at = open + 1;
            continue;
        };
        let inner = open + mark.len();
        match line[inner..].find(mark) {
            Some(len) if len > 0 => {
                if open > start {
                    out.push((Inline::Text, &line[start..open]));
                }
                out.push((kind, &line[inner..inner + len]));
                start = inner + len + mark.len();
                at = start;
            }
            _ => at = inner,
        }
    }
    if start < line.len() {
        out.push((Inline::Text, &line[start..]));
    }
    out
}

/// Код із кольорами за мовою.
fn code(ui: &egui::Ui, text: &str, lang: &str) -> LayoutJob {
    let p = palette(ui);
    let font = egui::TextStyle::Monospace.resolve(ui.style());
    let mut job = LayoutJob::default();
    for (kind, part) in highlight(text, lang) {
        let color = match kind {
            Kind::Plain => p.text,
            Kind::Keyword => p.keyword,
            Kind::Str => p.ok,
            Kind::Comment => p.muted,
            Kind::Number => p.warn,
            Kind::Name => p.accent,
        };
        job.append(part, 0.0, TextFormat::simple(font.clone(), color));
    }
    job
}

/// Diff: додані рядки зелені, вилучені червоні.
pub fn diff(ui: &egui::Ui, text: &str) -> LayoutJob {
    let p = palette(ui);
    let font = FontId::monospace(egui::TextStyle::Small.resolve(ui.style()).size);
    let mut job = LayoutJob::default();
    for line in text.split_inclusive('\n') {
        job.append(line, 0.0, TextFormat::simple(font.clone(), diff_color(p, line)));
    }
    job
}

fn diff_color(p: &crate::theme::Palette, line: &str) -> Color32 {
    match line.as_bytes().first() {
        Some(b'+') => p.ok,
        Some(b'-') => p.err,
        Some(b'@') => p.accent,
        _ => p.text,
    }
}

/// Ділить текст на звичайні шматки й блоки коду: (це код, мова, вміст).
pub fn split_code(text: &str) -> Vec<(bool, String, String)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        out.push((false, String::new(), rest[..start].to_string()));
        let after = &rest[start + 3..];
        let (lang, body) = match after.find('\n') {
            Some(nl) => (after[..nl].trim().to_string(), &after[nl + 1..]),
            None => (String::new(), after),
        };
        match body.find("```") {
            Some(end) => {
                out.push((true, lang, body[..end].trim_end_matches('\n').to_string()));
                rest = &body[end + 3..];
            }
            None => {
                out.push((true, lang, body.trim_end_matches('\n').to_string()));
                rest = "";
            }
        }
    }
    if !rest.is_empty() {
        out.push((false, String::new(), rest.to_string()));
    }
    out
}

/// Крок агента з рядка, який складає `api::agent_steps`.
#[derive(Debug, PartialEq)]
pub struct Step<'a> {
    pub number: &'a str,
    pub thought: &'a str,
    /// Інструмент з аргументами; порожньо, якщо це крок із відповіддю.
    pub call: &'a str,
    pub result: &'a str,
    pub failed: bool,
    pub answer: bool,
}

impl<'a> Step<'a> {
    pub fn parse(line: &'a str) -> Self {
        let (head, result) = line.split_once("\n   → ").unwrap_or((line, ""));
        let (number, head) = head.split_once('.').unwrap_or(("", head));
        let find = |mark: &str| head.rfind(mark).map(|at| (&head[..at], head[at + mark.len()..].trim()));
        let (thought, call, failed, answer) = if let Some((thought, call)) = find("\n   🔧 ") {
            (thought, call, false, false)
        } else if let Some((thought, call)) = find("\n   ⚠ ") {
            (thought, call, true, false)
        } else if let Some((thought, _)) = find("\n   ✅") {
            (thought, "", false, true)
        } else {
            (head, "", false, false)
        };
        Self { number, thought: thought.trim().trim_start_matches('💭').trim(), call, result, failed, answer }
    }

    /// Один рядок для згорнутого вигляду.
    pub fn title(&self) -> String {
        // Службові кроки (план, перевірка) підписано словами, інструменти — ім'ям з аргументами.
        let tool = self.call.split(" {").next().unwrap_or("");
        let thought = self.thought.lines().next().unwrap_or("");
        match (thought.is_empty(), tool.is_empty()) {
            (false, false) => format!("{}. {thought} · {tool}", self.number),
            (false, true) => format!("{}. {thought}", self.number),
            _ => format!("{}. {tool}", self.number),
        }
    }
}

/// «45 с», «12 хв 05 с», «3 год 07 хв».
pub fn plural(n: u64, one: &'static str, few: &'static str, many: &'static str) -> &'static str {
    match (n % 10, n % 100) {
        (_, 11..=14) => many,
        (1, _) => one,
        (2..=4, _) => few,
        _ => many,
    }
}

pub fn duration(secs: u64) -> String {
    match secs {
        0..60 => format!("{secs} с"),
        60..3600 => format!("{} хв {:02} с", secs / 60, secs % 60),
        _ => format!("{} год {:02} хв", secs / 3600, secs % 3600 / 60),
    }
}

pub fn human_size(b: f64) -> String {
    if b >= 1e9 {
        format!("{:.1} ГБ", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} МБ", b / 1e6)
    } else {
        format!("{:.0} КБ", b / 1e3)
    }
}

pub fn fmt_num(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_blocks() {
        let p = split_code("Ось:\n```rust\nfn main() {}\n```\nГотово");
        assert_eq!(p.len(), 3);
        assert!(!p[0].0 && p[0].2 == "Ось:\n");
        assert_eq!((p[1].0, p[1].1.as_str(), p[1].2.as_str()), (true, "rust", "fn main() {}"));
        assert_eq!(p[2].2, "\nГотово");
        // Незакритий блок теж код.
        let p = split_code("```\nx = 1");
        assert_eq!(p.last().map(|x| (x.0, x.2.as_str())), Some((true, "x = 1")));
        assert_eq!(split_code("без коду").len(), 1);
    }

    #[test]
    fn inline_marks() {
        assert_eq!(
            inline("Файл `a*b.rs` **важливий** 2*3"),
            [(Inline::Text, "Файл "), (Inline::Code, "a*b.rs"), (Inline::Text, " "), (Inline::Bold, "важливий"), (Inline::Text, " 2*3")]
        );
        // Під час генерації позначка ще може бути незакритою.
        assert_eq!(inline("це **ще"), [(Inline::Text, "це **ще")]);
        assert_eq!(inline("****"), [(Inline::Text, "****")]);
    }

    #[test]
    fn agent_steps_are_parsed_back() {
        let run = serde_json::json!({"steps":[
            {"n":1, "thought":"Знайду функцію", "tool":"code_read", "args":{"path":"a.rs"}, "ok":true, "observation":"рядок\n→ ще"},
            {"n":2, "tool":"run", "args":{}, "ok":false, "observation":"код 1"},
            {"n":3, "thought":"Готово", "answer":"ok"},
            {"n":4, "tool":"verify", "args":{"command":"cargo test"}, "ok":true, "observation":"код 0", "answer":"ok"},
        ]});
        let lines = crate::api::agent_steps(&run);
        let first = Step::parse(&lines[0]);
        assert_eq!(first.title(), "1. Знайду функцію · code_read");
        assert_eq!((first.call, first.failed), ("code_read {\"path\":\"a.rs\"}", false));
        assert!(first.result.starts_with("рядок"));
        let second = Step::parse(&lines[1]);
        assert_eq!((second.title().as_str(), second.failed), ("2. run", true));
        assert!(Step::parse(&lines[2]).answer);
        assert_eq!(Step::parse(&lines[3]).title(), "4. перевірка змін: cargo test");
    }

    #[test]
    fn plurals() {
        let tokens = |n| plural(n, "токен", "токени", "токенів");
        assert_eq!([1, 3, 5, 11, 13, 21, 80, 112].map(tokens), ["токен", "токени", "токенів", "токенів", "токенів", "токен", "токенів", "токенів"]);
    }

    #[test]
    fn durations() {
        assert_eq!(duration(45), "45 с");
        assert_eq!(duration(725), "12 хв 05 с");
        assert_eq!(duration(11_220), "3 год 07 хв");
    }
}
