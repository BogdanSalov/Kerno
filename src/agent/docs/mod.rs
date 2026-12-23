//! Документи користувача: перелік, пошук із посиланням на місце, стислий огляд і таблиці.
//!
//! Усе тут робить алгоритм: BM25 знаходить уривки, частотність слів вибирає головні речення.
//! Модель отримує вже відібраний текст, тож великий файл не мусить влазити в її контекст.

mod extract;
mod layout;
mod paper;
mod table;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::SystemTime;

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};

use super::code::CodeConfig;
use super::tools::{clip, MAX_OBSERVATION};
use crate::rank::{bm25, stems};
use crate::web::chunk_text;
pub use extract::{check, Document, MAX_FILE};
use extract::{EXTENSIONS, TABLES};
pub use table::number;

const MAX_LISTED: usize = 200;
/// Скільки файлів переглядає пошук без вказаного шляху.
const MAX_SEARCHED: usize = 40;
const CACHED: usize = 8;
/// Скільки статей порівнювати разом: на більше не вистачило б місця для змісту.
const MAX_COMPARED: usize = 4;
/// Запас на заголовок і примітки в межах результату інструмента.
const BUDGET: usize = MAX_OBSERVATION - 200;

/// Скільки файлів переглядати, коли людина не назвала жодного.
const MAX_GUESSED: usize = 8;

pub const TOOLS: &[&str] = &["doc_list", "doc_search", "doc_summary", "doc_read", "doc_compare", "doc_table", "table_query"];

/// Документи чату: додані у вебчаті й ті, що лежать у теці проєкту.
#[derive(Clone, Copy)]
pub struct Library<'a> {
    pub uploads: &'a Path,
    pub project: Option<&'a CodeConfig>,
}

impl Library<'_> {
    /// Імена файлів відносно теки, з розміром. Спершу додані користувачем.
    pub fn list(&self) -> Vec<(String, u64)> {
        let readable = |name: &str| EXTENSIONS.contains(&extract::extension(Path::new(name)).as_str());
        let mut out: Vec<(String, u64)> = super::tools::list_sandbox(self.uploads);
        if let Some(project) = self.project {
            let known: HashSet<String> = out.iter().map(|f| f.0.clone()).collect();
            out.extend(project.files().into_iter().filter(|(n, _)| readable(n) && !known.contains(n)));
        }
        out.truncate(MAX_LISTED);
        out
    }

    /// Файл за шляхом або за однозначною частиною назви.
    pub fn resolve(&self, name: &str) -> Result<(String, PathBuf)> {
        let name = name.trim().trim_start_matches("./");
        if let Ok(path) = super::tools::sandbox_path(self.uploads, name) {
            if path.is_file() {
                return Ok((name.to_owned(), path));
            }
        }
        if let Some(path) = self.project.and_then(|p| p.path(name, true).ok()).filter(|p| p.is_file()) {
            return Ok((name.to_owned(), path));
        }
        let files = self.list();
        let wanted = name.to_lowercase();
        let near: Vec<&String> = files.iter().map(|f| &f.0).filter(|f| !wanted.is_empty() && f.to_lowercase().contains(&wanted)).collect();
        // «Lee» є і в «Lee 2021», і в «…Sleep»: початок назви важливіший.
        let starts: Vec<&String> = near.iter().copied().filter(|f| f.to_lowercase().starts_with(&wanted)).collect();
        match if starts.len() == 1 { &starts[..] } else { &near[..] } {
            [one] => self.path(one).map(|p| ((*one).clone(), p)).with_context(|| format!("{one} не знайдено")),
            _ if files.is_empty() => bail!("документів немає: додайте файл кнопкою «Файл» або виберіть проєкт"),
            _ => bail!("документа «{name}» немає. Є: {}", names(&files, 20)),
        }
    }

    fn path(&self, listed: &str) -> Option<PathBuf> {
        super::tools::sandbox_path(self.uploads, listed).ok().filter(|p| p.is_file())
            .or_else(|| self.project?.path(listed, true).ok())
    }
}

fn names(files: &[(String, u64)], limit: usize) -> String {
    let mut out = files.iter().take(limit).map(|f| f.0.as_str()).collect::<Vec<_>>().join(", ");
    if files.len() > limit {
        out.push_str(&format!(" та ще {}", files.len() - limit));
    }
    out
}

type CacheKey = (PathBuf, SystemTime, u64);
type Cache = Vec<(CacheKey, Arc<Document>)>;
static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);

/// Розібраний документ. Повторні запити до того самого файлу беруть його з пам'яті.
fn open(path: &Path) -> Result<Arc<Document>> {
    let meta = std::fs::metadata(path).context("файл не знайдено")?;
    let key = (path.to_owned(), meta.modified()?, meta.len());
    let lock = || CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((_, doc)) = lock().iter().find(|(k, _)| *k == key) {
        return Ok(doc.clone());
    }
    let doc = Arc::new(extract::load(path)?);
    let mut cache = lock();
    cache.retain(|(k, _)| k.0 != key.0);
    if cache.len() >= CACHED {
        cache.remove(0);
    }
    cache.push((key, doc.clone()));
    Ok(doc)
}

struct Chunk<'d> {
    file: &'d str,
    place: &'d str,
    text: String,
    stems: Vec<String>,
}

/// Уривки, найближчі до запиту, за BM25.
fn best<'c, 'd>(chunks: &'c [Chunk<'d>], query: &str) -> Vec<&'c Chunk<'d>> {
    let scores = bm25(&chunks.iter().map(|c| c.stems.as_slice()).collect::<Vec<_>>(), query);
    let mut scored: Vec<(f64, usize)> = scores.into_iter().zip(0..).filter(|(score, _)| *score > 0.0).collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, i)| &chunks[i]).collect()
}

/// Заголовок у кінці уривка переходить до наступного: «5.1 Дані» без самих даних нічого не каже.
fn with_headings(mut chunks: Vec<String>) -> Vec<String> {
    for i in 1..chunks.len() {
        while let Some((rest, last)) = chunks[i - 1].rsplit_once('\n') {
            if last.chars().count() > 80 || last.ends_with(['.', '!', '?', ':', ';', ',']) || !last.contains(char::is_alphabetic) || rest.trim().is_empty() {
                break;
            }
            let (rest, last) = (rest.to_owned(), last.to_owned());
            chunks[i].insert_str(0, &format!("{last}\n"));
            chunks[i - 1] = rest;
        }
    }
    chunks
}

fn search(library: Library, query: &str, path: Option<&str>) -> Result<String> {
    let files: Vec<(String, PathBuf)> = match path {
        Some(name) => vec![library.resolve(name)?],
        None => library.list().into_iter().take(MAX_SEARCHED).filter_map(|(n, _)| Some((n.clone(), library.path(&n)?))).collect(),
    };
    ensure!(!files.is_empty(), "документів немає: додайте файл кнопкою «Файл» або виберіть проєкт");
    let mut failed = Vec::new();
    let mut docs = Vec::new();
    for (name, file) in &files {
        crate::progress::check()?;
        match open(file) {
            Ok(doc) => docs.push((name, doc)),
            Err(error) if path.is_some() => return Err(error),
            Err(error) => failed.push(format!("{name}: {error:#}")),
        }
    }
    let mut chunks = Vec::new();
    for (name, doc) in &docs {
        for part in &doc.parts {
            for text in with_headings(chunk_text(&part.text, 450)) {
                // Назва файлу й розділу теж підказує, про що уривок.
                let stems = stems(&format!("{name} {} {text}", part.place));
                chunks.push(Chunk { file: name.as_str(), place: &part.place, text, stems });
            }
        }
    }
    let found = best(&chunks, query);
    let mut out = String::new();
    for chunk in found.iter().take(6) {
        let entry = format!("[{}, {}]\n{}\n\n", chunk.file, chunk.place, clip(&chunk.text, 700));
        if !out.is_empty() && out.chars().count() + entry.chars().count() > BUDGET {
            break;
        }
        out.push_str(&entry);
    }
    if out.is_empty() {
        out = format!("За запитом «{query}» нічого не знайдено в: {}. Спробуйте інші слова або doc_summary.", names(&docs.iter().map(|d| (d.0.clone(), 0)).collect::<Vec<_>>(), 10));
    }
    if !failed.is_empty() {
        out.push_str(&format!("\nНе прочитано: {}", clip(&failed.join("; "), 180)));
    }
    Ok(out.trim_end().to_owned())
}

/// Огляд: головні речення з усіх частин документа, а не лише з початку.
fn summary(name: &str, doc: &Document) -> String {
    let words: usize = doc.parts.iter().map(|p| p.text.split_whitespace().count()).sum();
    let mut out = format!("{name}: частин {}, слів {words}.", doc.parts.len());
    if !doc.notes.is_empty() {
        out.push_str(&format!(" Увага: {}.", doc.notes.join("; ")));
    }
    if let [table] = &doc.tables[..] {
        return format!("{out}\n{}", table.overview());
    }
    if !doc.tables.is_empty() {
        for table in &doc.tables {
            out.push_str(&format!("\n\nАркуш «{}»: {}", table.name, table.overview()));
        }
        return out;
    }
    if paper::is_paper(doc) {
        return out + &paper::notes(doc);
    }
    let mut frequency: HashMap<String, usize> = HashMap::new();
    let mut sentences = Vec::new();
    // Колонтитули й шаблонні фрази повторюються, але в огляді досить одного разу.
    let mut seen = HashSet::new();
    for part in &doc.parts {
        for (i, sentence) in part.text.split_inclusive(['\n', '!', '?']).flat_map(|s| s.split_inclusive(". ")).map(str::trim).enumerate() {
            let stems = stems(sentence);
            for stem in &stems {
                *frequency.entry(stem.clone()).or_default() += 1;
            }
            if (4..=70).contains(&stems.len()) && seen.insert(sentence) {
                sentences.push((part.place.as_str(), i, sentence, stems));
            }
        }
    }
    if words < 250 || sentences.is_empty() {
        for part in &doc.parts {
            out.push_str(&format!("\n[{}]\n{}", part.place, part.text));
        }
        return out;
    }
    let score = |(_, position, _, stems): &(&str, usize, &str, Vec<String>)| {
        let unique: HashSet<&String> = stems.iter().collect();
        // Слово, що трапилося раз, нічого не каже про тему документа.
        let weight: f64 = unique.iter().map(|s| frequency[*s] as f64).filter(|f| *f > 1.0).map(f64::ln).sum();
        weight / (stems.len() as f64).sqrt() * if *position == 0 { 1.3 } else { 1.0 }
    };
    // Документ ділиться на рівні відрізки, і з кожного береться найкраще речення.
    const PICKS: usize = 8;
    let size = sentences.len().div_ceil(PICKS);
    let mut last = "";
    for group in sentences.chunks(size) {
        let Some(sentence) = group.iter().max_by(|a, b| score(a).total_cmp(&score(b))) else { continue };
        let place = if sentence.0 == last { String::new() } else { format!("\n[{}]", sentence.0) };
        last = sentence.0;
        out.push_str(&format!("{place}\n{}", clip(sentence.2, BUDGET / PICKS - 40)));
    }
    out
}

/// Послідовне читання: документ ділиться на шматки, що влазять у результат інструмента.
fn read(name: &str, doc: &Document, wanted: usize) -> Result<String> {
    let mut pieces: Vec<(String, String)> = Vec::new();
    for part in &doc.parts {
        for text in chunk_text(&part.text, 800) {
            for text in split(&text, BUDGET - 200) {
                match pieces.last_mut() {
                    Some((place, last)) if *place == part.place && last.chars().count() + text.chars().count() < BUDGET - 100 => {
                        last.push('\n');
                        last.push_str(&text);
                    }
                    _ => pieces.push((part.place.clone(), text)),
                }
            }
        }
    }
    let (place, text) = pieces.get(wanted.max(1) - 1).with_context(|| format!("у документі лише {} частин", pieces.len()))?;
    Ok(format!("[{name}, {place}] частина {} з {}\n{text}", wanted.max(1), pieces.len()))
}

fn split(text: &str, size: usize) -> Vec<String> {
    text.chars().collect::<Vec<_>>().chunks(size).map(|c| c.iter().collect()).collect()
}

/// Виконує інструмент документів.
pub fn run(library: Library, tool: &str, args: &Value) -> Result<String> {
    let text = |k: &str| args[k].as_str().map(str::trim).filter(|s| !s.is_empty());
    let need = |k: &str| text(k).with_context(|| format!("потрібен рядковий аргумент \"{k}\""));
    match tool {
        "doc_list" => {
            let files = library.list();
            Ok(if files.is_empty() {
                "документів немає".into()
            } else {
                files.iter().map(|(n, size)| format!("{n} ({} КБ)", size.div_ceil(1024))).collect::<Vec<_>>().join("\n")
            })
        }
        "doc_search" => search(library, need("query")?, text("path")),
        "doc_summary" => {
            let (name, path) = library.resolve(need("path")?)?;
            Ok(summary(&name, &*open(&path)?))
        }
        "doc_read" => {
            let (name, path) = library.resolve(need("path")?)?;
            let part = args["part"].as_u64().or_else(|| args["part"].as_str()?.trim().parse().ok()).unwrap_or(1);
            read(&name, &*open(&path)?, part as usize)
        }
        "doc_compare" => {
            let files: Vec<String> = args["paths"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
            ensure!(files.len() <= MAX_COMPARED, "за раз можна порівняти до {MAX_COMPARED} статей");
            let docs = files.iter().map(|f| { let (name, path) = library.resolve(f)?; Ok((name, open(&path)?)) }).collect::<Result<Vec<_>>>()?;
            paper::compare(&docs, text("query"))
        }
        "doc_table" => {
            let (name, path) = library.resolve(need("path")?)?;
            let number = args["table"].as_u64().map(|n| n.to_string()).or_else(|| text("table").map(str::to_owned));
            paper::table(&name, &*open(&path)?, number.as_deref())
        }
        "table_query" => {
            let (name, path) = library.resolve(need("path")?)?;
            let doc = open(&path)?;
            let table = match (text("sheet"), &doc.tables[..]) {
                (None, []) if doc.embedded.len() == 1 => &doc.embedded[0].table,
                (Some(number), []) if doc.embedded.iter().any(|t| t.number == number) => &doc.embedded.iter().find(|t| t.number == number).expect("щойно знайдено").table,
                (_, []) if !doc.embedded.is_empty() => bail!("у \"sheet\" вкажіть номер таблиці. Є: {}", doc.embedded.iter().map(|t| t.number.as_str()).collect::<Vec<_>>().join(", ")),
                (_, []) => bail!("{name} не є таблицею. Для тексту є doc_search і doc_read"),
                (None, tables) => &tables[0],
                (Some(sheet), tables) => tables.iter().find(|t| t.name.to_lowercase() == sheet.to_lowercase())
                    .with_context(|| format!("немає аркуша «{sheet}». Є: {}", tables.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ")))?,
            };
            Ok(format!("[{name}] {}", table.query(args)?))
        }
        _ => bail!("невідомий інструмент {tool}"),
    }
}

/// Файли зі списку, названі в тексті: повним ім'ям або помітною частиною назви.
pub fn mentioned(files: &[String], text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let base = |f: &str| f.rsplit('/').next().unwrap_or(f).to_lowercase();
    let exact: Vec<String> = files.iter().filter(|f| lower.contains(&base(f))).cloned().collect();
    if !exact.is_empty() {
        return exact;
    }
    let words: HashSet<String> = stems(text).into_iter().collect();
    // «Що писав Walker?» — статті в бібліотеці названо «Walker 2019 …».
    let years: Vec<&str> = lower.split(|c: char| !c.is_ascii_digit()).filter(|n| n.len() == 4).collect();
    let by_author: Vec<String> = files.iter().filter(|f| {
        let name = base(f);
        let mut start = name.split(' ');
        let (author, year) = (start.next().unwrap_or_default(), start.next().unwrap_or_default());
        name.ends_with(".pdf") && author.chars().count() > 2 && year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit())
            && lower.split(|c: char| !(c.is_alphanumeric() || c == '-')).any(|w| w == author) && (years.is_empty() || years.contains(&year))
    }).cloned().collect();
    if !by_author.is_empty() {
        return by_author;
    }
    files.iter().filter(|f| {
        let name = base(f);
        let title = name.rsplit_once('.').map_or(name.as_str(), |(t, _)| t);
        let parts: Vec<String> = stems(&title.replace(['_', '-'], " ")).into_iter().filter(|s| s.chars().count() >= 3 && !s.chars().all(char::is_numeric)).collect();
        !parts.is_empty() && parts.iter().all(|p| words.contains(p))
    }).cloned().collect()
}

/// Підрахунок, який однозначно підходить рівно до однієї з таблиць.
fn calculation(library: Library, files: &[String], task: &str) -> Option<Value> {
    let mut queries = files.iter().filter(|f| TABLES.contains(&extract::extension(Path::new(f)).as_str())).take(MAX_GUESSED).filter_map(|name| {
        let doc = open(&library.path(name)?).ok()?;
        let [table] = &doc.tables[..] else { return None };
        // Слова з назви файлу — не умова: «витрати листопад» у питанні лише називають таблицю.
        let question = task.to_lowercase().replace(&name.rsplit('/').next().unwrap_or(name).to_lowercase(), " ");
        let mut query = table.understand(&question)?;
        query["path"] = name.clone().into();
        Some(query)
    });
    let one = queries.next()?;
    queries.next().is_none().then_some(one)
}

/// Чи є відповідь у доданих файлах, хоча людина їх не назвала: «скільки я витратив на їжу?».
/// Потрібен явний збіг, бо інакше звичайна розмова опинилась би в пошуку по документах.
pub fn covers(library: Library, task: &str) -> bool {
    let added = Library { project: None, ..library };
    let files: Vec<String> = added.list().into_iter().filter(|(_, size)| *size <= 5 << 20).map(|f| f.0).collect();
    if files.is_empty() || task.split_whitespace().count() > 25 {
        return false;
    }
    if calculation(added, &files, task).is_some_and(|q| q.get("where").or(q.get("group_by")).is_some()) {
        return true;
    }
    let asked: HashSet<String> = stems(task).into_iter().collect();
    asked.len() >= 2 && files.iter().take(MAX_GUESSED).filter_map(|f| open(&added.path(f)?).ok()).any(|doc| {
        doc.tables.is_empty() && doc.parts.iter().flat_map(|p| chunk_text(&p.text, 450)).any(|text| {
            let found: HashSet<String> = stems(&text).into_iter().collect();
            asked.is_subset(&found)
        })
    })
}

/// Номер таблиці з прохання «витягни таблицю 2»; порожній, якщо просять перелік таблиць.
/// «Які таблиці є у статті?»: достатньо переліку.
fn lists_tables(lower: &str) -> bool {
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    words.windows(2).any(|w| (w[1].starts_with("таблиц") || w[1] == "tables") && ["які", "скільки", "список", "перелік", "перелічи", "which", "what", "list"].contains(&w[0]))
}

fn asked_table(lower: &str) -> Option<String> {
    let words: Vec<&str> = lower.split(|c: char| !(c.is_alphanumeric() || c == '.')).map(|w| w.trim_matches('.')).filter(|w| !w.is_empty()).collect();
    let at = words.iter().position(|w| w.starts_with("таблиц") || w.starts_with("table"))?;
    let number = words.get(at + 1).filter(|w| w.len() <= 5 && w.starts_with(|c: char| c.is_ascii_digit()));
    let shows = ["витягни", "покажи", "дай", "випиши", "extract", "show"].iter().any(|w| words.contains(w));
    match number {
        Some(n) => Some((*n).to_owned()),
        None => (shows || lists_tables(lower)).then(String::new),
    }
}

/// Чи досить показати результат як є: просять саму таблицю, а не пояснення до неї.
pub fn answers_itself(tool: &str, task: &str) -> bool {
    let lower = task.to_lowercase();
    tool == "table_query" || tool == "doc_table" && (lists_tables(&lower) || ["витягни", "покажи", "дай", "випиши", "extract", "show"].iter().any(|w| lower.split(|c: char| !c.is_alphanumeric()).any(|x| x == *w)))
        && !["поясни", "що означа", "порівня", "висновк", "explain"].iter().any(|w| lower.contains(w))
}

/// Чи написані документи іншою абеткою, ніж запит. Тоді пошук за словами запиту нічого не дасть,
/// і ключові слова має перекласти модель.
pub fn needs_translation(library: Library, path: Option<&str>, task: &str) -> bool {
    let cyrillic = |text: &str| {
        let letters = text.chars().filter(|c| c.is_alphabetic()).take(4000);
        let (all, own) = letters.fold((0, 0), |(all, own), c| (all + 1, own + usize::from(('\u{400}'..='\u{52f}').contains(&c))));
        (all > 0).then(|| own * 2 > all)
    };
    let files: Vec<String> = match path {
        Some(path) => vec![path.to_owned()],
        None => library.list().into_iter().take(MAX_GUESSED).map(|f| f.0).collect(),
    };
    let texts: Vec<bool> = files.iter().filter_map(|f| {
        let doc = open(&library.resolve(f).ok()?.1).ok()?;
        cyrillic(&doc.parts.iter().take(5).map(|p| p.text.as_str()).collect::<String>())
    }).collect();
    cyrillic(task) == Some(true) && !texts.is_empty() && texts.iter().all(|own| !own)
}

/// Перший крок, який сервер робить за модель: огляд названого файлу або пошук за запитом.
pub fn first_step(library: Library, task: &str) -> Option<(&'static str, Value)> {
    let files: Vec<String> = library.list().into_iter().map(|f| f.0).collect();
    let named = mentioned(&files, task);
    step_for(library, &files, named, task)
}

/// Те саме для статей, які щойно завантажено на прохання людини: інші документи тут не до чого.
pub fn read_papers(library: Library, papers: &[String], task: &str) -> Option<(&'static str, Value)> {
    // «Прочитай статтю 2» не каже, що саме шукати, тож потрібен огляд.
    const READING: &[&str] = &["прочи", "вивчи", "відкр", "одкр", "розка", "розбе", "проан", "завант", "збере", "додай", "статт", "робот", "публо", "будь", "ласка", "read", "open", "paper", "artic", "about", "pdf"];
    let words = task.split_whitespace().filter(|w| !w.contains('/')).collect::<Vec<_>>().join(" ");
    let vague = !stems(&words).iter().any(|s| !s.contains(|c: char| c.is_ascii_digit()) && !READING.iter().any(|r| s.starts_with(r) || r.starts_with(s.as_str())));
    match papers {
        [one] if vague => Some(("doc_summary", json!({"path": one}))),
        _ => step_for(library, papers, papers.to_vec(), task),
    }
}

fn step_for(library: Library, files: &[String], named: Vec<String>, task: &str) -> Option<(&'static str, Value)> {
    let one = match (&named[..], files) {
        ([one], _) => Some(one),
        ([], [one]) => Some(one),
        _ => None,
    };
    if let Some(query) = calculation(library, if named.is_empty() { files } else { &named }, task) {
        return Some(("table_query", query));
    }
    let lower = task.to_lowercase();
    let is_pdf = |f: &&String| f.to_lowercase().ends_with(".pdf");
    let papers: Vec<&String> = if named.is_empty() { files.iter().filter(is_pdf).collect() } else { named.iter().filter(is_pdf).collect() };
    if ["порівня", "спільн", "відмінн", "відрізня", "розбіжн", "compar", "differ"].iter().any(|w| lower.contains(w)) && (2..=MAX_COMPARED).contains(&papers.len()) {
        return Some(("doc_compare", json!({"paths": papers})));
    }
    if let (Some(path), Some(number)) = (one.filter(is_pdf), asked_table(&lower)) {
        return Some(("doc_table", if number.is_empty() { json!({"path": path}) } else { json!({"path": path, "table": number}) }));
    }
    let overview = ["перекаж", "підсум", "стисл", "резюм", "про що", "огляд", "коротк", "головн", "summar", "конспект", "переклад"].iter().any(|w| lower.contains(w));
    match one {
        Some(path) => {
            let table = library.resolve(path).ok().and_then(|(_, p)| open(&p).ok()).is_some_and(|d| !d.tables.is_empty());
            Some(if table || overview { ("doc_summary", json!({"path": path})) } else { ("doc_search", json!({"query": task, "path": path})) })
        }
        None if files.is_empty() => None,
        None if overview => Some(("doc_list", json!({}))),
        None => Some(("doc_search", json!({"query": task}))),
    }
}

/// Число з однорядкового результату підрахунку: «Сума «Ціна» (де Місто=Київ): 1300 (рядків: 2)».
pub fn computed_value(result: &str) -> Option<&str> {
    let end = result.rfind(" (рядків:").unwrap_or(result.len());
    let value = result[..end].rsplit_once(": ")?.1.trim();
    number(value).map(|_| value)
}

/// До двох речень дослівно з уривка, що найкраще відповідає на запитання: за ними людина перевірить переказ моделі.
pub fn quote(observation: &str, question: &str) -> Option<(String, String)> {
    let asked: HashSet<String> = stems(question).into_iter().collect();
    let lower = question.to_lowercase();
    let number = ["скільки", "відсот", "how many", "how much", "percent"].iter().any(|w| lower.contains(w));
    let mut best: Option<(usize, String, String)> = None;
    for entry in observation.split("\n\n[") {
        let Some((place, passage)) = entry.trim_start_matches('[').split_once("]\n") else { continue };
        let mut found: Vec<(usize, usize, &str)> = passage.split_inclusive(['\n', '!', '?']).flat_map(|s| s.split_inclusive(". ")).map(str::trim).enumerate()
            .filter(|(_, s)| s.split_whitespace().count() >= 4)
            .map(|(i, s)| (stems(s).into_iter().collect::<HashSet<_>>().intersection(&asked).count() * 2, i, s))
            .filter(|(score, ..)| *score > 0)
            // На «скільки» відповідає речення з числом.
            .map(|(score, i, s)| (score + if number && s.contains(|c: char| c.is_ascii_digit()) { 3 } else { 0 }, i, s)).collect();
        found.sort_by_key(|(score, i, _)| (std::cmp::Reverse(*score), *i));
        found.truncate(2);
        let Some(top) = found.first().map(|f| f.0).filter(|top| best.as_ref().is_none_or(|b| *top > b.0)) else { continue };
        found.sort_by_key(|(_, i, _)| *i);
        let text = found.iter().map(|(_, _, s)| *s).collect::<Vec<_>>().join(" ");
        best = Some((top, place.to_owned(), clip(&text, 400)));
    }
    best.map(|(_, place, text)| (place, text))
}

/// Місця, з яких узято результат інструмента: «договір.pdf, с. 3».
pub fn places(observation: &str) -> impl Iterator<Item = &str> {
    observation.lines().filter_map(|l| l.strip_prefix('[')?.split_once(']').map(|(place, _)| place)).filter(|p| p.contains(", ") && p.contains('.'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn zip(path: &Path, files: &[(&str, &str)]) {
        let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        for (name, text) in files {
            zip.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
    }

    fn lib(dir: &Path) -> Library<'_> {
        Library { uploads: dir, project: None }
    }

    const CONTRACT: &str = r#"<w:document xmlns:w="w"><w:body>
        <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Предмет договору</w:t></w:r></w:p>
        <w:p><w:r><w:t xml:space="preserve">Орендодавець передає квартиру </w:t></w:r><w:r><w:t>на вул. Лесі &amp; Франка.</w:t></w:r></w:p>
        <w:p><w:pPr><w:pStyle w:val="1"/></w:pPr><w:r><w:t>Оплата</w:t></w:r></w:p>
        <w:p><w:r><w:t>Орендна плата становить 12000 грн на місяць.</w:t></w:r><w:del><w:r><w:t>Старий текст.</w:t></w:r></w:del></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Застава</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>6000 грн</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        </w:body></w:document>"#;

    #[test]
    fn word_answers_come_with_their_place() {
        let dir = tempfile::tempdir().unwrap();
        zip(&dir.path().join("Договір оренди.docx"), &[("word/document.xml", CONTRACT)]);
        std::fs::write(dir.path().join("нотатки.txt"), "Купити фарбу.").unwrap();
        let found = run(lib(dir.path()), "doc_search", &json!({"query": "яка орендна плата?"})).unwrap();
        assert!(found.starts_with("[Договір оренди.docx, розділ «Оплата»]"), "{found}");
        assert!(found.contains("12000 грн") && found.contains("Застава | 6000 грн") && !found.contains("Старий"), "{found}");
        assert_eq!(places(&found).next(), Some("Договір оренди.docx, розділ «Оплата»"));
        let text = run(lib(dir.path()), "doc_read", &json!({"path": "договір"})).unwrap();
        assert!(text.contains("квартиру на вул. Лесі & Франка."), "{text}");
        assert!(run(lib(dir.path()), "doc_read", &json!({"path": "договір", "part": 9})).is_err());
        assert!(run(lib(dir.path()), "doc_read", &json!({"path": "../secret.txt"})).is_err());
    }

    #[test]
    fn long_text_is_shortened_from_all_its_parts() {
        let dir = tempfile::tempdir().unwrap();
        let text: String = (1..=60).map(|n| format!("# Глава {n}\nГерой мандрує степом і шукає скарб у главі {n}. Дощ падав на дорогу весь довгий день.\n")).collect();
        std::fs::write(dir.path().join("book.md"), text).unwrap();
        let out = run(lib(dir.path()), "doc_summary", &json!({"path": "book.md"})).unwrap();
        assert!(out.chars().count() <= MAX_OBSERVATION, "{}", out.chars().count());
        let chapters: Vec<usize> = out.split("Глава ").skip(1).filter_map(|s| s.split('»').next()?.parse().ok()).collect();
        assert!(chapters.len() == 8 && chapters[0] <= 8 && chapters[7] >= 53, "{out}");
        let first = run(lib(dir.path()), "doc_read", &json!({"path": "book.md"})).unwrap();
        assert!(first.contains("частина 1 з 60"), "{first}");
    }

    #[test]
    fn tables_from_csv_in_windows_1251() {
        let dir = tempfile::tempdir().unwrap();
        let (bytes, ..) = encoding_rs::WINDOWS_1251.encode("Місто;Сума\nКиїв;1 200,50\nЛьвів;300\nКиїв;99,5\n");
        std::fs::write(dir.path().join("продажі.csv"), bytes).unwrap();
        let out = run(lib(dir.path()), "table_query", &json!({"path": "продажі", "op": "sum", "column": "Сума", "group_by": "Місто"})).unwrap();
        assert_eq!(out, "[продажі.csv] Сума «Сума» за «Місто»:\n- Київ: 1300\n- Львів: 300");
        assert_eq!(first_step(lib(dir.path()), "Скільки продали в Києві?").unwrap(), ("table_query", json!({"path": "продажі.csv", "op": "sum", "column": "Сума", "where": "Місто=Київ"})));
        std::fs::write(dir.path().join("оренда.txt"), "Застава 5000 грн. Її повертають протягом 10 днів після виїзду.").unwrap();
        assert_eq!(first_step(lib(dir.path()), "Скільки продали в Києві?").unwrap().0, "table_query");
        for task in ["Скільки продали в Києві?", "Коли повертають заставу?"] {
            assert!(covers(lib(dir.path()), task), "{task}");
        }
        for task in ["Привіт!", "Скільки?", "Скільки коштує квиток до Києва?", "Скільки років Києву?", "Коли повертають податки?", "Розкажи про заставу"] {
            assert!(!covers(lib(dir.path()), task), "{task}");
        }
        std::fs::remove_file(dir.path().join("оренда.txt")).unwrap();
        assert!(lists_tables("які таблиці є у статті lee?") && !lists_tables("яка точність у таблиці?"));
        assert!(answers_itself("doc_table", "Які таблиці є у статті Lee?") && !answers_itself("doc_table", "Поясни, які таблиці є у статті"));
        assert_eq!(first_step(lib(dir.path()), "Що в таблиці?").unwrap().0, "doc_summary");
        let found = "[договір.pdf, с. 3]\n5. Розірвання\nОрендар може розірвати договір, попередивши за 60 днів. Адреса: Київ.\n\n[договір.pdf, с. 1]\nІнше про розірвання договору тут.";
        assert_eq!(quote(found, "За скільки днів попередити про розірвання?"), Some(("договір.pdf, с. 3".into(), "Орендар може розірвати договір, попередивши за 60 днів.".into())));
        assert_eq!(quote(found, "Яка погода?"), None);
        let paper = "[a.pdf, с. 1]\nWe study whether sleep improves recall.\n\n[a.pdf, с. 4]\nOverall recall improved by 20.5% after sleep.";
        assert_eq!(quote(paper, "На скільки відсотків краще? recall sleep").unwrap().0, "a.pdf, с. 4");
        assert_eq!(computed_value("Сума «Сума» (де Місто=Київ): 1300 (рядків: 2)"), Some("1300"));
    }

    #[test]
    fn any_text_file_is_read_by_its_content() {
        let dir = tempfile::tempdir().unwrap();
        let script: String = (1..=300).map(|n| format!("# крок {n}\n    x = {n}\n")).collect();
        for (name, text) in [("script.py", script.as_bytes()), ("Makefile", b"all:\n\tcargo build\n"), ("data.json", b"{\"a\": 1}")] {
            check(name, text).unwrap();
            std::fs::write(dir.path().join(name), text).unwrap();
        }
        assert_eq!(lib(dir.path()).list().len(), 3);
        let code = run(lib(dir.path()), "doc_read", &json!({"path": "script.py"})).unwrap();
        assert!(code.starts_with("[script.py, рядки 1–") && code.contains("# крок 1\n    x = 1\n"), "{code}");
        let (win, ..) = encoding_rs::WINDOWS_1251.encode("Привіт із журналу");
        check("old.log", &win).unwrap();
        check("report.pdf", b"%PDF\0").unwrap();
        for (name, bytes) in [("photo.jpg", &b"\xff\xd8\xff\xe0\0\x10JFIF"[..]), ("a.zip", b"PK\x03\x04"), ("b.rtf", b"{\\rtf1 x}")] {
            assert!(check(name, bytes).is_err(), "{name}");
        }
    }

    #[test]
    fn slides_from_libreoffice() {
        let dir = tempfile::tempdir().unwrap();
        zip(&dir.path().join("План.odp"), &[("content.xml", r#"<o xmlns:text="t" xmlns:draw="d"><draw:page><draw:frame><text:p>Відкриття о десятій</text:p></draw:frame></draw:page></o>"#)]);
        let found = run(lib(dir.path()), "doc_summary", &json!({"path": "План.odp"})).unwrap();
        assert!(found.contains("Відкриття о десятій"), "{found}");
    }

    #[test]
    fn broken_files_are_reported() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.pdf", "b.docx", "c.xlsx", "d.pptx"] {
            std::fs::write(dir.path().join(name), "not really").unwrap();
            assert!(run(lib(dir.path()), "doc_summary", &json!({"path": name})).is_err(), "{name}");
        }
        std::fs::write(dir.path().join("empty.txt"), " \n").unwrap();
        assert!(run(lib(dir.path()), "doc_read", &json!({"path": "empty.txt"})).unwrap_err().to_string().contains("немає тексту"));
        assert!(run(lib(dir.path()), "doc_search", &json!({"query": "щось"})).unwrap().contains("Не прочитано: a.pdf"));
    }

    #[test]
    fn finds_the_file_a_person_means() {
        let files: Vec<String> = ["Договір_оренди.pdf", "звіт-2026.xlsx", "a/README.md"].map(str::to_owned).into();
        assert_eq!(mentioned(&files, "що в договорі оренди про заставу?"), ["Договір_оренди.pdf"]);
        assert_eq!(mentioned(&files, "відкрий readme.md"), ["a/README.md"]);
        assert_eq!(mentioned(&files, "порахуй суму у звіті"), ["звіт-2026.xlsx"]);
        assert!(mentioned(&files, "привіт").is_empty());
    }
}
