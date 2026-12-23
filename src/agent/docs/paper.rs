//! Наукова стаття як документ: анотація, метод, результати й обмеження з номерами сторінок,
//! порівняння кількох статей і таблиці. Речення дослівні: їх вибирає програма, а не модель.

use std::collections::HashSet;
use std::fmt::Write as _;

use anyhow::{bail, ensure, Result};

use super::extract::Document;
use super::{clip, stems, BUDGET};
use crate::rank::bm25;

/// Про що речення. Порядок задає порядок у конспекті.
const FACETS: [(&str, &[&str]); 4] = [
    ("Мета", &["we propose", "we present", "we introduce", "this paper", "this study", "this article", "we investigate", "we aim", "aim of", "the goal", "the purpose", "our objective",
        "у статті", "у роботі", "метою", "мета ", "запропоновано", "розглянуто"]),
    ("Метод", &["we used", "we use ", "method", "dataset", "data set", "participants", "patients", "were trained", "we train", "was measured", "were measured", "sample", "randomi", "n =", "survey",
        "вибірк", "метод", "учасник", "пацієнт", "вимірюва", "набір даних"]),
    ("Результат", &["results show", "we found", "we find", "we show", "significant", "p <", "p=", "p =", "outperform", "improve", "achiev", "increase", "decrease", "compared with", "compared to", "%",
        "виявлено", "встановлено", "результат", "показал", "зросл", "зменши"]),
    ("Обмеження", &["limitation", "limited by", "future work", "further research", "caution", "did not include", "small sample", "обмежен", "подальш"]),
];

struct Sentence<'d> {
    page: &'d str,
    text: String,
}

/// Заголовок списку літератури: після нього йдуть чужі назви, а не зміст статті.
fn references(line: &str) -> bool {
    let line = line.trim_start_matches(|c: char| c.is_ascii_digit() || matches!(c, '.' | ' ')).to_lowercase();
    ["references", "bibliography", "literature cited", "список літератури", "список використаних джерел", "література", "перелік джерел"].iter()
        .any(|h| line.strip_prefix(h).is_some_and(|rest| rest.trim().is_empty() || rest.trim_start().starts_with(['[', '1', ':'])))
}

fn sentences(doc: &Document) -> Vec<Sentence<'_>> {
    let mut out = Vec::new();
    let half = doc.parts.len() / 2;
    for (i, part) in doc.parts.iter().enumerate() {
        // Згадка «References» у змісті на початку не обриває статтю.
        let end = if i >= half { part.text.lines().position(references) } else { None };
        let text: String = part.text.lines().take(end.unwrap_or(usize::MAX)).collect::<Vec<_>>().join("\n");
        out.extend(crate::sources::sentences(&text).into_iter().map(|text| Sentence { page: &part.place, text }));
        if end.is_some() {
            break;
        }
    }
    out
}

/// Чи це наукова стаття: PDF з анотацією та списком літератури.
pub fn is_paper(doc: &Document) -> bool {
    let start: String = doc.parts.iter().take(2).map(|p| p.text.to_lowercase()).collect();
    let about = ["abstract", "анотація", "summary", "keywords", "ключові слова", "резюме"].iter().any(|w| start.contains(w));
    doc.parts.first().is_some_and(|p| p.place.starts_with("с. ")) && about && doc.parts.iter().any(|p| p.text.lines().any(references))
}

/// Анотація: текст після слова «Abstract» до вступу.
fn abstract_of(doc: &Document) -> Option<(&str, String)> {
    let part = doc.parts.iter().take(2).find_map(|p| {
        let lower = p.text.to_lowercase();
        // Зміна регістру деяких літер міняє довжину: тоді межі не збіглися б.
        (lower.len() == p.text.len()).then_some(())?;
        let start = ["abstract", "анотація", "резюме"].iter().filter_map(|w| lower.find(w).map(|i| i + w.len())).min()?;
        Some((p, start, lower))
    });
    let (part, start, lower) = part?;
    let end = ["introduction", "keywords", "key words", "ключові слова", "вступ\n", "index terms"].iter().filter_map(|w| lower[start..].find(w)).filter(|n| *n > 200).min();
    let text = &part.text[start..end.map_or(part.text.len(), |n| start + n)];
    let text = text.trim_start_matches(|c: char| !c.is_alphanumeric()).split_whitespace().collect::<Vec<_>>().join(" ");
    let text = text.trim_end_matches(|c: char| c.is_ascii_digit() || c.is_whitespace());
    (text.chars().count() > 100).then(|| (part.place.as_str(), text.to_owned()))
}

/// Початок і кінець анотації: головний результат зазвичай стоїть в останніх реченнях.
fn ends(text: &str, half: usize) -> String {
    if text.chars().count() <= half * 2 {
        return text.to_owned();
    }
    let sentences = crate::sources::sentences(text);
    let fit = |order: &mut dyn Iterator<Item = &String>| {
        let mut used = 0;
        order.take_while(|s| { used += s.chars().count(); used <= half }).count()
    };
    let (head, tail) = (fit(&mut sentences.iter()).max(1), fit(&mut sentences.iter().rev()));
    if head + tail >= sentences.len() {
        return clip(text, half * 2);
    }
    format!("{} … {}", sentences[..head].join(" "), sentences[sentences.len() - tail..].join(" "))
}

/// Найкращі речення кожного виду. `query` додає вагу тому, про що питають.
fn facets<'d>(all: &'d [Sentence], query: Option<&str>) -> Vec<(&'static str, Vec<&'d Sentence<'d>>)> {
    let words: Vec<Vec<String>> = all.iter().map(|s| stems(&s.text)).collect();
    let asked = query.map(|q| bm25(&words.iter().map(Vec::as_slice).collect::<Vec<_>>(), q));
    let mut taken = HashSet::new();
    FACETS.iter().map(|(name, cues)| {
        let mut scored: Vec<(f64, usize)> = all.iter().enumerate().filter_map(|(i, s)| {
            let lower = s.text.to_lowercase();
            let cues = cues.iter().filter(|c| lower.contains(**c)).count();
            // Підписи, заголовки й обривки формул не пояснюють нічого.
            let whole = (8..=60).contains(&s.text.split_whitespace().count()) && lower.ends_with(['.', '!', '?', '%', ')']);
            // «У майбутньому варто залучити старших учасників» — про обмеження, а не про метод.
            let limits = *name != "Обмеження" && FACETS[3].1.iter().any(|c| lower.contains(c));
            let legal = ["permission", "copyright", "creative commons", "license", "all rights reserved"].iter().any(|w| lower.contains(w));
            if cues == 0 || !whole || limits || legal {
                return None;
            }
            let digits = lower.contains(|c: char| c.is_ascii_digit());
            // Речення з кількома посиланнями переказує чужі роботи.
            let others = if s.text.matches("et al").count() + s.text.matches("; ").count() > 1 { 0.3 } else { 1.0 };
            let place = i as f64 / all.len() as f64;
            let expected = match *name {
                "Мета" => 1.5 - place,
                "Результат" => 0.8 + place * 0.4 + if digits { 0.4 } else { 0.0 },
                "Обмеження" => 0.5 + place,
                _ => 1.0,
            };
            Some((cues as f64 * expected * others + asked.as_ref().map_or(0.0, |a| a[i] * 0.7), i))
        }).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let picked = scored.into_iter().filter(|(_, i)| taken.insert(*i)).take(2).map(|(_, i)| &all[i]).collect();
        (*name, picked)
    }).collect()
}

/// Конспект статті в межах результату інструмента.
pub fn notes(doc: &Document) -> String {
    let mut out = String::new();
    if let Some((page, text)) = abstract_of(doc) {
        let _ = write!(out, "\n[{page}] Анотація: {}", ends(&text, 350));
    }
    let all = sentences(doc);
    for (name, found) in facets(&all, None) {
        for sentence in found {
            let line = format!("\n[{}] {name}: {}", sentence.page, clip(&sentence.text, 240));
            // Речення з анотації вже є вище.
            if !out.contains(sentence.text.as_str()) && out.chars().count() + line.chars().count() < BUDGET - 150 {
                out.push_str(&line);
            }
        }
    }
    if !doc.embedded.is_empty() {
        let list = doc.embedded.iter().map(|t| format!("{} (с. {})", t.number, t.page)).collect::<Vec<_>>().join(", ");
        let _ = write!(out, "\nТаблиці: {}", clip(&list, 120));
    }
    out
}

/// Ті самі відомості про кожну статтю поруч: модель лише зіставляє їх.
pub fn compare(docs: &[(String, std::sync::Arc<Document>)], query: Option<&str>) -> Result<String> {
    ensure!(docs.len() >= 2, "для порівняння потрібно щонайменше дві статті");
    let share = BUDGET / docs.len();
    let mut out = String::new();
    for (name, doc) in docs {
        let _ = write!(out, "{}{name}", if out.is_empty() { "" } else { "\n\n" });
        let start = out.chars().count();
        let all = sentences(doc);
        let found = facets(&all, query);
        let lines = found.iter().filter(|(_, s)| !s.is_empty()).count().max(1);
        // Спершу по одному реченню кожного виду, а якщо лишилося місце — ще по одному.
        for turn in 0..2 {
            for (kind, sentences) in &found {
                let Some(sentence) = sentences.get(turn) else { continue };
                let line = format!("\n[{}] {kind}: {}", sentence.page, clip(&sentence.text, (share / lines).clamp(120, 260) - 25));
                if out.chars().count() - start + line.chars().count() <= share - name.chars().count().min(share / 4) {
                    out.push_str(&line);
                }
            }
        }
        if out.chars().count() == start {
            let _ = write!(out, "\n{}", clip(&all.iter().take(3).map(|s| s.text.as_str()).collect::<Vec<_>>().join(" "), share.saturating_sub(120)));
        }
    }
    Ok(out)
}

/// Таблиця рівними стовпцями: чат показує її моноширинним шрифтом.
fn aligned(table: &super::table::Table) -> String {
    let rows: Vec<&Vec<String>> = std::iter::once(&table.header).chain(&table.rows).collect();
    let widths: Vec<usize> = (0..table.header.len()).map(|c| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0).min(40)).collect();
    rows.iter().map(|row| {
        let line: Vec<String> = row.iter().zip(&widths).map(|(cell, width)| format!("{cell:<width$}")).collect();
        line.join(" | ").trim_end().to_owned()
    }).collect::<Vec<_>>().join("\n")
}

/// Одна таблиця статті або перелік усіх, якщо номера не названо.
pub fn table(name: &str, doc: &Document, wanted: Option<&str>) -> Result<String> {
    let caption = |t: &super::layout::Embedded| format!("[{name}, с. {}] {}", t.page, clip(&t.caption, 200));
    ensure!(!doc.embedded.is_empty(), "у {name} не знайдено таблиць. Таблиця-зображення не розпізнається");
    let one = match wanted {
        Some(number) => doc.embedded.iter().find(|t| t.number.eq_ignore_ascii_case(number)),
        None if doc.embedded.len() == 1 => doc.embedded.first(),
        None => None,
    };
    match (one, wanted) {
        (Some(t), _) => Ok(format!("{}\n```\n{}\n```", caption(t), clip(&aligned(&t.table), BUDGET - 250))),
        (None, Some(number)) => bail!("таблиці {number} у {name} немає. Є: {}", doc.embedded.iter().map(|t| t.number.as_str()).collect::<Vec<_>>().join(", ")),
        (None, None) => {
            let list = doc.embedded.iter().map(|t| format!("с. {}: {}", t.page, clip(&t.caption, 90))).collect::<Vec<_>>().join("\n");
            Ok(clip(&format!("Таблиці в {name}:\n{list}"), BUDGET))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::json;

    use super::super::{answers_itself, first_step, mentioned, needs_translation, read_papers, run, Library};

    /// Дві вигадані статті: у дві колонки та в одну.
    fn library() -> Library<'static> {
        Library { uploads: Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/papers")), project: None }
    }

    #[test]
    fn notes_give_pages_and_skip_the_bibliography() {
        let notes = run(library(), "doc_summary", &json!({"path": "Walker 2019 Sleep.pdf"})).unwrap();
        for text in ["[с. 1] Анотація: In this study we investigate", "sample of 40 participants", "Результат: Results show that recall improved by 20.5%", "Обмеження: A limitation of the study", "Таблиці: 1 (с. 1)"] {
            assert!(notes.contains(text), "{text}\n{notes}");
        }
        assert!(!notes.contains("unrelated study"), "{notes}");
    }

    #[test]
    fn papers_are_compared_side_by_side() {
        let (tool, args) = first_step(library(), "Порівняй методи й результати статей").unwrap();
        assert_eq!(tool, "doc_compare");
        let out = run(library(), tool, &args).unwrap();
        for text in ["Walker 2019 Sleep.pdf\n[с. ", "Lee 2021 Naps.pdf\n[с. ", "40 participants", "90 students", "20.5%", "9%"] {
            assert!(out.contains(text), "{text}\n{out}");
        }
        assert!(out.chars().count() < 2000);
    }

    #[test]
    fn a_table_is_extracted_and_counted() {
        let task = "Витягни таблицю 1 зі статті Walker";
        let (tool, args) = first_step(library(), task).unwrap();
        assert_eq!((tool, &args), ("doc_table", &json!({"path": "Walker 2019 Sleep.pdf", "table": "1"})));
        assert!(answers_itself(tool, task) && !answers_itself(tool, "Поясни таблицю 1 зі статті Walker"));
        let out = run(library(), tool, &args).unwrap();
        assert!(out.contains("Table 1: Recall by group") && out.contains("Sleep | 20 | 14.2") && out.contains("Wake  | 20 | 11.8"), "{out}");
        let max = run(library(), "table_query", &json!({"path": "Lee", "op": "max", "column": "After"})).unwrap();
        assert!(max.contains("22.9"), "{max}");
        assert!(run(library(), "doc_table", &json!({"path": "Lee", "table": 7})).unwrap_err().to_string().contains("Є: 1"));
    }

    #[test]
    fn an_english_paper_needs_english_keywords() {
        assert!(needs_translation(library(), Some("Lee 2021 Naps.pdf"), "Скільки студентів узяло участь?"));
        assert!(!needs_translation(library(), Some("Lee 2021 Naps.pdf"), "How many students took part?"));
        let papers = ["Lee 2021 Naps.pdf".to_owned()];
        assert_eq!(read_papers(library(), &papers, "Прочитай статтю 2").unwrap().0, "doc_summary");
        assert_eq!(read_papers(library(), &papers, "Скільки студентів у статті 2?").unwrap().0, "doc_search");
        let files = ["Walker 2019 Sleep.pdf".to_owned(), "Walker 2021 Naps.pdf".to_owned(), "Lee 2021 Naps.pdf".to_owned()];
        assert_eq!(mentioned(&files, "що писав Walker у 2021?"), ["Walker 2021 Naps.pdf"]);
    }
}
