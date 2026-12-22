//! Пошук за словами без моделі: груба основа слова й BM25. Спільне для документів і вебджерел.

use std::collections::{HashMap, HashSet};

const STOP: &[&str] = &[
    "що", "як", "які", "який", "яка", "яке", "це", "цей", "ця", "цьому", "той", "для", "про", "або", "але", "при", "над", "під", "від",
    "чи", "коли", "де", "хто", "мене", "мені", "мій", "його", "він", "вона", "вони", "буде", "було", "був", "була", "бути", "так", "також",
    "скільки", "знайди", "покажи", "скажи", "поясни", "напиши", "прочитай", "документ", "документі", "документа", "документу", "файл", "файлі",
    "файлу", "the", "and", "for", "what", "with", "from", "this", "that", "are", "is",
];

/// Груба основа слова: початок без кінцевих голосних, спільний для відмінків
/// («договір» і «договору» ділять «догов», «плата» й «плату» — «плат»).
pub(crate) fn stems(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || matches!(c, '\'' | '’' | 'ʼ')))
        .map(crate::agent::when::normalize)
        .filter(|w| w.chars().any(char::is_numeric) || (w.chars().count() > 2 && !STOP.contains(&w.as_str())))
        .map(|w| if w.chars().any(char::is_numeric) { w } else {
            // Чергування «Київ — Києва», «Львів — Львова», «рік — року» зводимо до однієї літери.
            let mut stem: Vec<char> = w.replace('\'', "").replace('ї', "є").replace('і', "о").chars().take(5).collect();
            while stem.len() > 2 && stem.last().is_some_and(|c| "аеиіїоуюяєйь".contains(*c)) {
                stem.pop();
            }
            stem.into_iter().collect()
        })
        .collect()
}

/// Оцінка BM25 кожного тексту (його основ) щодо запиту; 0 — спільних слів немає.
pub(crate) fn bm25(texts: &[&[String]], query: &str) -> Vec<f64> {
    let terms: HashSet<String> = stems(query).into_iter().collect();
    let average = texts.iter().map(|t| t.len()).sum::<usize>().max(1) as f64 / texts.len().max(1) as f64;
    let mut frequency: HashMap<&str, usize> = HashMap::new();
    for text in texts {
        for stem in text.iter().map(String::as_str).collect::<HashSet<_>>() {
            *frequency.entry(stem).or_default() += 1;
        }
    }
    texts.iter().map(|text| {
        terms.iter().map(|term| {
            let tf = text.iter().filter(|s| *s == term).count() as f64;
            let df = frequency.get(term.as_str()).copied().unwrap_or(0) as f64;
            let idf = (1.0 + (texts.len() as f64 - df + 0.5) / (df + 0.5)).ln();
            idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * text.len() as f64 / average))
        }).sum()
    }).collect()
}
