//! Наукові статті: пошук в arXiv, Semantic Scholar, PubMed і OpenAlex та завантаження відкритих PDF.
//!
//! Бази опитуються одночасно, ту саму роботу з різних баз зведено в одну, а порядок задають місця
//! статті у видачі та збіг слів запиту з назвою й анотацією. Модель читає лише відібрані речення
//! анотацій під номерами. Автора, рік, журнал і адресу програма бере з бази, тож вигадати їх не можна.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use quick_xml::events::Event;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::LazyLock;
use url::Url;

use crate::agent::docs::MAX_FILE;
use crate::rank::{bm25, stems};
use crate::web::{SearchHit, WebClient};

/// Скільки статей дістає модель: більше не вміщається в результат інструмента.
pub const SHOWN: usize = 5;
/// Скільки статей просити в кожної бази.
const PER_BASE: usize = 10;
/// Речення анотації на одну статтю, символів.
const ABSTRACT: usize = 220;
const MAX_ANSWER: u64 = 8 * 1024 * 1024;
const PDF_TIMEOUT: Duration = Duration::from_secs(90);

/// Адреси баз і необов'язкові ключі (`[papers]` у `kerno.toml`). Без ключів пошук теж працює.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct PapersConfig {
    pub openalex_key: Option<String>,
    pub semantic_scholar_key: Option<String>,
    #[serde(skip)]
    pub arxiv: String,
    #[serde(skip)]
    pub semantic_scholar: String,
    #[serde(skip)]
    pub pubmed: String,
    #[serde(skip)]
    pub openalex: String,
}

impl Default for PapersConfig {
    fn default() -> Self {
        PapersConfig {
            openalex_key: None,
            semantic_scholar_key: None,
            arxiv: "https://export.arxiv.org/api/query".into(),
            semantic_scholar: "https://api.semanticscholar.org/graph/v1".into(),
            pubmed: "https://eutils.ncbi.nlm.nih.gov/entrez/eutils".into(),
            openalex: "https://api.openalex.org".into(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Paper {
    /// Номер у чаті: `[2]` у відповіді й «прочитай статтю 2» означають одну роботу.
    pub number: usize,
    pub title: String,
    /// Прізвища з ініціалами або повні імена, як їх дає база.
    pub authors: Vec<String>,
    pub year: Option<i32>,
    pub venue: String,
    pub summary: String,
    pub doi: Option<String>,
    pub arxiv: Option<String>,
    pub url: String,
    /// Адреси відкритого PDF, від найнадійнішої.
    pub pdf: Vec<String>,
    pub citations: Option<u64>,
    pub retracted: bool,
}

#[derive(Debug, Default)]
pub struct Found {
    pub query: String,
    pub papers: Vec<Paper>,
    /// Бази, які не відповіли.
    pub errors: Vec<String>,
}

fn squeeze(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn surname(author: &str) -> &str {
    // PubMed дає «Walker MP», решта — «Matthew P. Walker».
    let mut words = author.split_whitespace();
    let (first, last) = (words.next().unwrap_or(author), words.next_back());
    match last {
        Some(last) if last.chars().count() <= 3 && last.chars().all(char::is_uppercase) => author[..author.len() - last.len()].trim_end(),
        Some(last) => last,
        None => first,
    }
}

impl Paper {
    /// «Walker, Stickgold (2019)», «Walker та ін. (2019)».
    pub fn cite(&self) -> String {
        let names = match &self.authors[..] {
            [] => String::new(),
            [one] => surname(one).to_owned(),
            [one, two] => format!("{}, {}", surname(one), surname(two)),
            [one, ..] => format!("{} та ін.", surname(one)),
        };
        match self.year {
            Some(year) if names.is_empty() => format!("({year})"),
            Some(year) => format!("{names} ({year})"),
            None => names,
        }
    }

    /// Рядок переліку джерел: автори, рік, назва, журнал.
    fn heading(&self) -> String {
        let mut out = self.cite();
        if !out.is_empty() {
            out.push_str(". ");
        }
        out.push_str(self.title.trim_end_matches('.'));
        if !self.venue.is_empty() {
            out.push_str(&format!(". {}", self.venue));
        }
        if self.retracted {
            out.push_str(" ⚠ СТАТТЮ ВІДКЛИКАНО");
        }
        out
    }

    pub fn hit(&self) -> SearchHit {
        SearchHit { title: self.heading(), url: self.url.clone(), snippet: self.summary.clone() }
    }

    /// Назва файлу в бібліотеці: «Walker 2019 Sleep dependent memory consolidation.pdf».
    pub fn file_name(&self) -> String {
        let mut words: Vec<String> = Vec::new();
        words.extend(self.authors.first().map(|a| surname(a).to_owned()));
        words.extend(self.year.map(|y| y.to_string()));
        words.extend(self.title.split(|c: char| !(c.is_alphanumeric() || matches!(c, '-' | '\'' | '’'))).filter(|w| !w.is_empty()).take(6).map(str::to_owned));
        let name: String = words.join(" ").chars().filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '\'' | '’')).take(80).collect();
        format!("{}.pdf", if name.trim().is_empty() { "стаття" } else { name.trim() })
    }

    fn key(&self) -> String {
        self.title.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
    }

    /// Доповнює запис тим, що знає про ту саму роботу інша база.
    fn merge(&mut self, other: Paper) {
        if self.summary.len() < other.summary.len() {
            self.summary = other.summary;
        }
        // Препринт і надрукована стаття: журнал інформативніший за «arXiv».
        if self.venue.is_empty() || (self.venue == ARXIV && !other.venue.is_empty()) {
            self.venue = other.venue;
        }
        if self.authors.is_empty() {
            self.authors = other.authors;
        }
        self.year = self.year.or(other.year);
        if self.doi.is_none() && other.doi.is_some() {
            self.doi = other.doi;
            self.url = other.url;
        }
        self.arxiv = self.arxiv.take().or(other.arxiv);
        self.citations = self.citations.max(other.citations);
        self.retracted |= other.retracted;
        for url in other.pdf {
            if !self.pdf.contains(&url) {
                self.pdf.push(url);
            }
        }
    }
}

const ARXIV: &str = "arXiv";

/// Найбільше стільки текстових вузлів і полів має сенс читати з відповіді бази.
fn xml_texts(xml: &str, mut each: impl FnMut(&[(String, HashMap<String, String>)], Option<&str>)) -> Result<()> {
    let mut reader = quick_xml::Reader::from_str(xml);
    let mut path: Vec<(String, HashMap<String, String>)> = Vec::new();
    let element = |e: &quick_xml::events::BytesStart| {
        let name = String::from_utf8_lossy(e.local_name().as_ref()).into_owned();
        let attributes = e.attributes().flatten().map(|a| {
            let value = String::from_utf8_lossy(&a.value).replace("&amp;", "&");
            (String::from_utf8_lossy(a.key.local_name().as_ref()).into_owned(), value)
        }).collect();
        (name, attributes)
    };
    loop {
        match reader.read_event().context("пошкоджений XML")? {
            Event::Eof => return Ok(()),
            Event::Start(e) => {
                path.push(element(&e));
                each(&path, None);
            }
            Event::Empty(e) => {
                path.push(element(&e));
                each(&path, None);
                path.pop();
            }
            Event::End(_) => {
                path.pop();
            }
            Event::Text(t) => each(&path, Some(&t.decode()?)),
            Event::CData(t) => each(&path, Some(&t.decode()?)),
            Event::GeneralRef(r) => {
                if let Some(c) = r.resolve_char_ref()? {
                    each(&path, Some(c.encode_utf8(&mut [0; 4])));
                } else if let Some(text) = quick_xml::escape::resolve_predefined_entity(&r.decode()?) {
                    each(&path, Some(text));
                }
            }
            _ => {}
        }
    }
}

/// Номер arXiv без версії: «2301.01234», «hep-th/9901001».
fn arxiv_id(text: &str) -> Option<String> {
    static ID: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:arxiv\.org/(?:abs|pdf|html)/|arxiv:\s*|10\.48550/arxiv\.)(\d{4}\.\d{4,5}|[a-z][a-z.\-]*/\d{7})").expect("вираз перевірено тестами")
    });
    ID.captures(text).map(|m| m[1].to_owned())
}

fn doi(text: &str) -> Option<String> {
    static DOI: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?i)\b10\.\d{4,9}/[^\s"<>«»,;]+"#).expect("вираз перевірено тестами"));
    let found = DOI.find(text)?.as_str().trim_end_matches(['.', '?', '!', ':']);
    // Дужка належить DOI, лише якщо її там і відкрито.
    let extra = found.matches(')').count() > found.matches('(').count();
    let found = if extra { found.strip_suffix(')').unwrap_or(found) } else { found };
    Some(found.to_lowercase())
}

fn from_arxiv(xml: &str) -> Result<Vec<Paper>> {
    let mut out: Vec<Paper> = Vec::new();
    let mut failed = false;
    xml_texts(xml, |path, text| {
        let Some(at) = path.iter().position(|p| p.0 == "entry") else { return };
        let (name, attributes) = path.last().expect("шлях не порожній");
        if path.len() == at + 1 && text.is_none() {
            out.push(Paper { venue: ARXIV.into(), ..Default::default() });
        }
        let Some(paper) = out.last_mut() else { return };
        let Some(text) = text else {
            if name == "name" && path.len() == at + 3 {
                paper.authors.push(String::new());
            }
            if name == "link" && attributes.get("title").is_some_and(|t| t == "pdf") {
                paper.pdf.extend(attributes.get("href").map(|h| h.replace("http://", "https://")));
            }
            return;
        };
        match name.as_str() {
            "id" => paper.url.push_str(text),
            "title" => paper.title.push_str(text),
            "summary" => paper.summary.push_str(text),
            "published" => paper.year = paper.year.or(text.get(..4).and_then(|y| y.parse().ok())),
            "name" => if let Some(author) = paper.authors.last_mut() { author.push_str(text) },
            "doi" => paper.doi = Some(text.trim().to_lowercase()),
            _ => {}
        }
    })?;
    for paper in &mut out {
        failed |= paper.url.contains("/api/errors");
        paper.arxiv = arxiv_id(&paper.url);
        if let Some(id) = &paper.arxiv {
            paper.url = format!("https://arxiv.org/abs/{id}");
        }
    }
    ensure!(!failed, "arXiv не прийняв запит");
    Ok(out)
}

fn from_pubmed(xml: &str) -> Result<Vec<Paper>> {
    let mut out: Vec<Paper> = Vec::new();
    let mut pmids: Vec<String> = Vec::new();
    xml_texts(xml, |path, text| {
        let names: Vec<&str> = path.iter().map(|p| p.0.as_str()).collect();
        // У списку літератури статті є ті самі поля, але інших робіт.
        if names.contains(&"ReferenceList") || names.contains(&"CommentsCorrectionsList") {
            return;
        }
        let Some((last, attributes)) = path.last() else { return };
        if last == "PubmedArticle" && text.is_none() {
            out.push(Paper::default());
            pmids.push(String::new());
        }
        let (Some(paper), Some(pmid)) = (out.last_mut(), pmids.last_mut()) else { return };
        let Some(text) = text else {
            match last.as_str() {
                "Author" => paper.authors.push(String::new()),
                // Частини анотації («Методи», «Результати») йдуть окремими полями.
                "AbstractText" if !paper.summary.is_empty() => paper.summary.push(' '),
                _ => {}
            }
            return;
        };
        let id_type = attributes.get("IdType").map(String::as_str);
        if names.contains(&"ArticleTitle") {
            paper.title.push_str(text);
        } else if names.contains(&"AbstractText") && !names.contains(&"OtherAbstract") {
            paper.summary.push_str(text);
        } else if last == "LastName" || last == "CollectiveName" {
            if let Some(author) = paper.authors.last_mut() { author.push_str(text) }
        } else if last == "Initials" {
            if let Some(author) = paper.authors.last_mut() { author.push_str(&format!(" {text}")) }
        } else if names.ends_with(&["Journal", "Title"]) {
            paper.venue.push_str(text);
        } else if names.contains(&"PubDate") && matches!(last.as_str(), "Year" | "MedlineDate") {
            paper.year = paper.year.or(text.get(..4).and_then(|y| y.parse().ok()));
        } else if last == "PMID" && names.ends_with(&["MedlineCitation", "PMID"]) {
            pmid.push_str(text.trim());
        } else if last == "ArticleId" && id_type == Some("doi") {
            paper.doi = Some(text.trim().to_lowercase());
        } else if last == "ArticleId" && id_type == Some("pmc") {
            // Сам PMC віддає програмам не файл, а перевірку браузера; Europe PMC має ті самі статті.
            paper.pdf.push(format!("https://europepmc.org/articles/{}?pdf=render", text.trim()));
        } else if last == "PublicationType" && text.trim() == "Retracted Publication" {
            paper.retracted = true;
        }
    })?;
    for (paper, pmid) in out.iter_mut().zip(pmids) {
        paper.url = format!("https://pubmed.ncbi.nlm.nih.gov/{pmid}/");
    }
    Ok(out)
}

fn text_of(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_owned()
}

fn year_of(value: &Value) -> Option<i32> {
    value.as_i64().and_then(|y| y.try_into().ok())
}

fn semantic_scholar_paper(p: &Value) -> Paper {
    let ids = &p["externalIds"];
    let doi = ids["DOI"].as_str().map(str::to_lowercase);
    let arxiv = ids["ArXiv"].as_str().map(str::to_owned);
    let mut pdf: Vec<String> = arxiv.iter().map(|id| format!("https://arxiv.org/pdf/{id}")).collect();
    pdf.extend(p["openAccessPdf"]["url"].as_str().filter(|u| !u.is_empty()).map(str::to_owned));
    Paper {
        title: text_of(&p["title"]),
        authors: p["authors"].as_array().into_iter().flatten().map(|a| text_of(&a["name"])).collect(),
        year: year_of(&p["year"]),
        venue: text_of(&p["venue"]),
        summary: text_of(&p["abstract"]),
        url: doi.as_ref().map_or_else(|| text_of(&p["url"]), |d| format!("https://doi.org/{d}")),
        doi, arxiv, pdf,
        citations: p["citationCount"].as_u64(),
        ..Default::default()
    }
}

fn openalex_paper(p: &Value) -> Paper {
    // Анотація зберігається як «слово → його місця в тексті».
    let mut words: Vec<(u64, &str)> = p["abstract_inverted_index"].as_object().into_iter().flatten()
        .flat_map(|(word, at)| at.as_array().into_iter().flatten().filter_map(Value::as_u64).map(move |n| (n, word.as_str()))).collect();
    words.sort_unstable();
    let doi = p["doi"].as_str().map(|d| d.trim_start_matches("https://doi.org/").to_lowercase());
    let landing = text_of(&p["primary_location"]["landing_page_url"]);
    let arxiv = arxiv_id(&landing).or_else(|| arxiv_id(doi.as_deref()?));
    let mut pdf: Vec<String> = arxiv.iter().map(|id| format!("https://arxiv.org/pdf/{id}")).collect();
    pdf.extend(["best_oa_location", "primary_location"].iter().filter_map(|k| p[*k]["pdf_url"].as_str()).map(str::to_owned));
    pdf.dedup();
    let url = doi.as_ref().map_or_else(|| if landing.is_empty() { text_of(&p["id"]) } else { landing.clone() }, |d| format!("https://doi.org/{d}"));
    Paper {
        title: text_of(&p["display_name"]),
        authors: p["authorships"].as_array().into_iter().flatten().map(|a| text_of(&a["author"]["display_name"])).collect(),
        year: year_of(&p["publication_year"]),
        venue: text_of(&p["primary_location"]["source"]["display_name"]),
        summary: words.into_iter().map(|w| w.1).collect::<Vec<_>>().join(" "),
        doi, arxiv, url, pdf,
        citations: p["cited_by_count"].as_u64(),
        retracted: p["is_retracted"].as_bool().unwrap_or(false),
        ..Default::default()
    }
}

/// Прибирає розмітку й зайві пробіли; запис без назви не стаття.
fn cleaned(papers: Vec<Paper>) -> Vec<Paper> {
    papers.into_iter().filter_map(|mut p| {
        static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"</?[a-zA-Z][^<>]*>").expect("вираз перевірено тестами"));
        p.title = squeeze(&TAG.replace_all(&p.title, ""));
        p.summary = squeeze(&TAG.replace_all(&p.summary, " "));
        p.venue = squeeze(&p.venue);
        p.authors = p.authors.iter().map(|a| squeeze(a)).filter(|a| !a.is_empty()).collect();
        (!p.title.is_empty()).then_some(p)
    }).collect()
}

struct Client<'a> {
    web: &'a WebClient,
    timeout: Duration,
}

impl Client<'_> {
    fn cfg(&self) -> &PapersConfig {
        &self.web.config().papers
    }

    fn get(&self, base: &str, query: &[(&str, &str)], header: Option<(&str, &str)>) -> Result<String> {
        let mut url = Url::parse(base)?;
        if !query.is_empty() {
            url.query_pairs_mut().extend_pairs(query);
        }
        let ask = || self.web.download(url.clone(), header, self.timeout, MAX_ANSWER);
        let body = ask().or_else(|error| {
            // Без ключа ліміт рахується за секунду, тож за мить база часто вже відповідає.
            if !error.to_string().contains(crate::web::BUSY) {
                return Err(error);
            }
            std::thread::sleep(Duration::from_millis(1200));
            ask()
        })?;
        Ok(String::from_utf8_lossy(&body).into_owned())
    }

    fn json(&self, base: &str, query: &[(&str, &str)], header: Option<(&str, &str)>) -> Result<Value> {
        serde_json::from_str(&self.get(base, query, header)?).context("відповідь не JSON")
    }

    fn arxiv(&self, query: &str, from: Option<i32>) -> Result<Vec<Paper>> {
        let words: Vec<String> = query.split(|c: char| !(c.is_alphanumeric() || c == '-')).filter(|w| w.len() > 1).map(|w| format!("all:{w}")).collect();
        ensure!(!words.is_empty(), "порожній запит");
        // Усі слова довгого запиту разом майже не трапляються, тож обов'язкові лише перші.
        let mut search = words[..words.len().min(3)].join(" AND ");
        if words.len() > 3 {
            search = format!("({search}) OR ({})", words.join(" AND "));
        }
        if let Some(year) = from {
            search = format!("({search}) AND submittedDate:[{year}01010000 TO 299912312359]");
        }
        let limit = PER_BASE.to_string();
        from_arxiv(&self.get(&self.cfg().arxiv, &[("search_query", &search), ("max_results", &limit), ("sortBy", "relevance")], None)?)
    }

    const S2_FIELDS: &'static str = "title,abstract,year,authors,venue,citationCount,externalIds,openAccessPdf,url";

    fn semantic_scholar(&self, query: &str, from: Option<i32>) -> Result<Vec<Paper>> {
        let (limit, years) = (PER_BASE.to_string(), from.map(|y| format!("{y}-")));
        let mut args = vec![("query", query), ("limit", &limit), ("fields", Self::S2_FIELDS)];
        args.extend(years.as_deref().map(|y| ("year", y)));
        let key = self.cfg().semantic_scholar_key.as_deref().map(|k| ("x-api-key", k));
        let found = self.json(&format!("{}/paper/search", self.cfg().semantic_scholar), &args, key)?;
        Ok(found["data"].as_array().into_iter().flatten().map(semantic_scholar_paper).collect())
    }

    fn pubmed(&self, query: &str, from: Option<i32>) -> Result<Vec<Paper>> {
        let (limit, year) = (PER_BASE.to_string(), from.map(|y| y.to_string()));
        let mut args = vec![("db", "pubmed"), ("term", query), ("retmode", "json"), ("retmax", &limit), ("sort", "relevance"), ("tool", "kerno")];
        if let Some(year) = &year {
            args.extend([("datetype", "pdat"), ("mindate", year.as_str()), ("maxdate", "3000")]);
        }
        let found = self.json(&format!("{}/esearch.fcgi", self.cfg().pubmed), &args, None)?;
        let ids: Vec<&str> = found["esearchresult"]["idlist"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        if ids.is_empty() {
            return Ok(vec![]);
        }
        from_pubmed(&self.get(&format!("{}/efetch.fcgi", self.cfg().pubmed), &[("db", "pubmed"), ("id", &ids.join(",")), ("retmode", "xml"), ("tool", "kerno")], None)?)
    }

    const OPENALEX_FIELDS: &'static str = "id,doi,display_name,publication_year,authorships,primary_location,best_oa_location,cited_by_count,abstract_inverted_index,is_retracted";

    fn openalex(&self, query: &str, from: Option<i32>) -> Result<Vec<Paper>> {
        let (limit, since) = (PER_BASE.to_string(), from.map(|y| format!("from_publication_date:{y}-01-01")));
        let mut args = vec![("search", query), ("per_page", &limit), ("select", Self::OPENALEX_FIELDS)];
        args.extend(since.as_deref().map(|s| ("filter", s)));
        args.extend(self.cfg().openalex_key.as_deref().map(|k| ("api_key", k)));
        let found = self.json(&format!("{}/works", self.cfg().openalex), &args, None)?;
        Ok(found["results"].as_array().into_iter().flatten().map(openalex_paper).collect())
    }

    fn by_doi(&self, doi: &str) -> Result<Paper> {
        let mut args = vec![("select", Self::OPENALEX_FIELDS)];
        args.extend(self.cfg().openalex_key.as_deref().map(|k| ("api_key", k)));
        let first = self.json(&format!("{}/works/doi:{doi}", self.cfg().openalex), &args, None).map(|p| openalex_paper(&p));
        // Друга база потрібна, якщо перша не знає відкритого PDF.
        if first.as_ref().is_ok_and(|p| !p.pdf.is_empty()) {
            return first;
        }
        let key = self.cfg().semantic_scholar_key.as_deref().map(|k| ("x-api-key", k));
        let second = self.json(&format!("{}/paper/DOI:{doi}", self.cfg().semantic_scholar), &[("fields", Self::S2_FIELDS)], key).map(|p| semantic_scholar_paper(&p));
        match (first, second) {
            (Ok(mut a), Ok(b)) => {
                a.merge(b);
                Ok(a)
            }
            (Ok(one), Err(_)) | (Err(_), Ok(one)) => Ok(one),
            (Err(error), Err(_)) => Err(error.context(format!("статтю з DOI {doi} не знайдено"))),
        }
    }
}

/// Зводить видачі баз в один перелік: та сама робота впізнається за DOI, номером arXiv або назвою.
fn combine(query: &str, lists: Vec<Vec<Paper>>) -> Vec<Paper> {
    let mut all: Vec<(f64, Paper)> = Vec::new();
    for list in lists {
        for (place, paper) in list.into_iter().enumerate() {
            let score = 1.0 / (10.0 + place as f64);
            let (key, doi, arxiv) = (paper.key(), paper.doi.clone(), paper.arxiv.clone());
            let same = |p: &Paper| p.key() == key || (doi.is_some() && p.doi == doi) || (arxiv.is_some() && p.arxiv == arxiv);
            match all.iter_mut().find(|(_, p)| same(p)) {
                Some((total, known)) => {
                    *total += score;
                    known.merge(paper);
                }
                None => all.push((score, paper)),
            }
        }
    }
    let texts: Vec<Vec<String>> = all.iter().map(|(_, p)| stems(&format!("{0} {0} {1}", p.title, p.summary))).collect();
    let words = bm25(&texts.iter().map(Vec::as_slice).collect::<Vec<_>>(), query);
    let top = words.iter().copied().fold(0.0, f64::max);
    let mut ranked: Vec<(f64, Paper)> = all.into_iter().zip(words).filter(|(_, own)| *own >= top * 0.25).map(|((places, paper), own)| {
        let cited = (1.0 + paper.citations.unwrap_or(0) as f64).ln() * 0.004;
        // Без анотації модель бачила б лише назву й домислювала б решту.
        let known = if paper.summary.is_empty() { 0.4 } else { 1.0 };
        ((places + cited + if top > 0.0 { own / top * 0.15 } else { 0.0 }) * known, paper)
    }).collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    ranked.into_iter().map(|(_, p)| p).collect()
}

/// Шукає статті в усіх базах одночасно. `from` — найраніший рік публікації.
pub fn search(web: &WebClient, query: &str, from: Option<i32>) -> Result<Found> {
    let query = squeeze(query);
    ensure!(!query.is_empty(), "порожній запит");
    let client = &Client { web, timeout: web.request_timeout()? };
    type Base<'a> = (&'a str, fn(&Client<'a>, &str, Option<i32>) -> Result<Vec<Paper>>);
    let bases: [Base; 4] = [("OpenAlex", Client::openalex), ("Semantic Scholar", Client::semantic_scholar), ("PubMed", Client::pubmed), (ARXIV, Client::arxiv)];
    let answers: Vec<(&str, Result<Vec<Paper>>)> = std::thread::scope(|scope| {
        let started: Vec<_> = bases.into_iter().map(|(name, ask)| {
            let query = &query;
            (name, scope.spawn(move || ask(client, query, from)))
        }).collect();
        started.into_iter().map(|(name, thread)| (name, thread.join().unwrap_or_else(|_| bail!("збій розбору відповіді")))).collect()
    });
    crate::progress::check()?;
    let (mut lists, mut errors) = (Vec::new(), Vec::new());
    for (name, answer) in answers {
        match answer {
            Ok(papers) => lists.push(cleaned(papers).into_iter().filter(|p| from.is_none_or(|from| p.year.is_none_or(|y| y >= from))).collect()),
            Err(error) => {
                tracing::warn!("{name}: {error:#}");
                errors.push(format!("{name}: {error:#}"));
            }
        }
    }
    ensure!(!lists.is_empty(), "жодна база статей не відповіла: {}", errors.join("; "));
    let mut papers = combine(&query, lists);
    papers.truncate(SHOWN);
    Ok(Found { query, papers, errors })
}

/// Речення анотації, найближчі до запиту, у порядку тексту. Перевагу мають висновки й числа.
fn key_sentences(query: &str, summary: &str) -> String {
    let sentences = crate::sources::sentences(summary);
    let texts: Vec<Vec<String>> = sentences.iter().map(|s| stems(s)).collect();
    let mut order: Vec<(f64, usize)> = bm25(&texts.iter().map(Vec::as_slice).collect::<Vec<_>>(), query).into_iter().enumerate().map(|(i, score)| {
        let lower = sentences[i].to_lowercase();
        let finding = ["we find", "we found", "we show", "results", "conclu", "significant", "outperform", "suggest", "виявл", "показа", "результат", "висновк"].iter().any(|w| lower.contains(w));
        let number = lower.contains(|c: char| c.is_ascii_digit());
        // «54, mean age 16.7)…» — обривок попереднього речення.
        let torn = !sentences[i].starts_with(char::is_uppercase);
        ((score + 0.3) * if finding { 1.6 } else { 1.0 } * if number { 1.2 } else { 1.0 } * if torn { 0.4 } else { 1.0 }, i)
    }).collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let (mut picked, mut used) = (Vec::new(), 0);
    for (_, i) in order {
        let length = sentences[i].chars().count();
        if used + length <= ABSTRACT {
            used += length;
            picked.push(i);
        }
    }
    if picked.is_empty() {
        return crate::agent::tools::clip(summary, ABSTRACT);
    }
    picked.sort_unstable();
    let mut out = String::new();
    for (n, &i) in picked.iter().enumerate() {
        if n > 0 {
            out.push_str(if picked[n - 1] + 1 == i { " " } else { " … " });
        }
        out.push_str(&sentences[i]);
    }
    out
}

/// Опис знайденого для моделі. Адрес тут немає: їх під відповіддю показує програма.
pub fn listing(query: &str, papers: &[Paper]) -> String {
    if papers.is_empty() {
        return "статей за цим запитом не знайдено. Спробуйте інші англійські терміни".into();
    }
    papers.iter().map(|p| {
        let cited = p.citations.filter(|c| *c > 0).map(|c| format!(", cited {c}")).unwrap_or_default();
        let open = if p.pdf.is_empty() { "" } else { ", open PDF" };
        let about = if p.summary.is_empty() { "(no abstract)".into() } else { key_sentences(query, &p.summary) };
        let retracted = if p.retracted { " RETRACTED" } else { "" };
        format!("[{}] {}. {}{retracted}{cited}{open}\n{about}", p.number, p.cite(), crate::agent::tools::clip(&p.title, 110))
    }).collect::<Vec<_>>().join("\n\n")
}

/// Останні знайдені статті чату: за ними «прочитай статтю 2» знаходить роботу і в наступному повідомленні.
pub fn load(path: &Path) -> Vec<Paper> {
    crate::storage::load_json(path).unwrap_or_default()
}

pub fn save(path: &Path, papers: &[Paper]) -> Result<()> {
    crate::storage::save_json(path, &papers)
}

/// На яку статтю посилається людина.
#[derive(Clone, Debug, PartialEq)]
pub enum Reference {
    /// Номер з останнього пошуку.
    Number(usize),
    Arxiv(String),
    Doi(String),
    Pdf(String),
}

/// Посилання на статті в тексті: arXiv, DOI, адреса PDF або, якщо `known` не порожній, номери з переліку.
pub fn references(text: &str, known: &[Paper]) -> Vec<Reference> {
    static NUMBERS: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:статт\p{L}*|статей|робот\p{L}*|публікаці\p{L}*|papers?|articles?)\s*(?:№|#|номер\p{L}*|під номер\p{L}*)?\s*((?:\[?\d{1,2}\]?(?:\s*(?:,|і|й|та|з|із|and|vs)\s*)?)+)(?:[\s.,!?;:)]|$)").expect("вираз перевірено тестами")
    });
    let mut out = Vec::new();
    for word in text.split_whitespace() {
        let found = arxiv_id(word).map(Reference::Arxiv).or_else(|| doi(word).map(Reference::Doi)).or_else(|| {
            let link = crate::web::find_urls(word).pop()?;
            Url::parse(&link).ok().filter(|u| u.path().to_lowercase().ends_with(".pdf"))?;
            Some(Reference::Pdf(link))
        });
        out.extend(found);
    }
    // «Стаття 2 Кримінального кодексу» — не наукова.
    let lower = text.to_lowercase();
    let law = ["кодекс", "конституц", "закон", " кк", " цк", " кпк", " цпк", " кзпп"].iter().any(|w| lower.contains(w));
    if !known.is_empty() && !law {
        for m in NUMBERS.captures_iter(text) {
            out.extend(m[1].split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse().ok())
                .filter(|n| known.iter().any(|p| p.number == *n)).map(Reference::Number));
        }
        // «Прочитай [2]» без слова «стаття».
        if out.is_empty() {
            out.extend(text.split('[').skip(1).filter_map(|t| t.split_once(']')?.0.trim().parse().ok())
                .filter(|n| known.iter().any(|p| p.number == *n)).map(Reference::Number));
        }
    }
    let mut unique: Vec<Reference> = Vec::new();
    for one in out {
        if !unique.contains(&one) {
            unique.push(one);
        }
    }
    unique
}

/// Чи людина просить саме знайти статті, а не прочитати вже знайдені.
pub fn asks_to_search(text: &str) -> bool {
    let lower = text.to_lowercase();
    ["знайди", "пошукай", "шукай", "підбери", "які є", "які дослідження", "які статті", "що каже наука", "що кажуть дослідження", "find", "search"].iter().any(|w| lower.contains(w))
}

/// Чи просять лише покласти статтю в бібліотеку, а не читати її.
pub fn only_download(text: &str) -> bool {
    let lower = text.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| lower.contains(w));
    has(&["завантаж", "скачай", "збережи", "додай", "download", "save"])
        && !has(&["перекаж", "поясни", "стисл", "конспект", "порівня", "розкаж", "прочитай", "підсум", "про що", "знайди", "?", "summar", "explain", "compare", "read"])
}

/// Прибирає узагальнення без номера джерела («Усі ці дослідження підтверджують…»): мала модель
/// часто дописує їх від себе, навіть коли статті про інше.
pub fn without_sweeping_claims(answer: &str) -> String {
    static SWEEPING: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?im)(^|[.!?\]]\s+)(?:(?:(?:усі|всі) (?:ці|наведені)|ці (?:дослідження|статті|результати)|(?:однак,? |проте,? )?(?:не всі|деякі|інші|більшість) (?:дослідже|стат)\p{L}+|отже|тому|загалом|таким чином|згідно з (?:цими |наведеними )?(?:дослідженнями|статтями)|overall|in conclusion|all (?:of )?these|these (?:studies|papers|results))\b[^.\[\n]*\.(?:[ \t]+|$))+")
            .expect("вираз перевірено тестами")
    });
    let rest = SWEEPING.replace_all(answer, "$1").trim().to_owned();
    if rest.contains('[') { rest } else { answer.to_owned() }
}

/// Найраніший рік, якщо його названо: «після 2020», «з 2019 року», «за останні 5 років».
pub fn from_year(text: &str, now: i32) -> Option<i32> {
    static SINCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)(після|since|after|from|починаючи з|від|з|за)\s+((?:19|20)\d\d)").expect("вираз перевірено тестами"));
    static LAST: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)(?:останн\p{L}+|last)\s+(\d{1,2})?\s*(?:рок|рік|year)").expect("вираз перевірено тестами"));
    if let Some(m) = LAST.captures(text) {
        return Some(now - m.get(1).map_or(1, |n| n.as_str().parse().unwrap_or(1)));
    }
    let m = SINCE.captures(text)?;
    let year: i32 = m[2].parse().ok()?;
    let later = matches!(m[1].to_lowercase().as_str(), "після" | "after");
    (year <= now).then_some(if later { year + 1 } else { year })
}

/// Стаття за посиланням: з останнього пошуку або з бази.
pub fn lookup(web: &WebClient, reference: &Reference, known: &[Paper]) -> Result<Paper> {
    let client = Client { web, timeout: web.request_timeout()? };
    let paper = match reference {
        Reference::Number(n) => known.iter().find(|p| p.number == *n).cloned().with_context(|| format!("статті {n} немає в останньому пошуку"))?,
        Reference::Arxiv(id) => {
            let found = client.get(&client.cfg().arxiv, &[("id_list", id)], None).and_then(|xml| from_arxiv(&xml));
            // PDF відкривається й тоді, коли довідка arXiv не відповідає.
            let mut paper = found.ok().and_then(|p| cleaned(p).pop())
                .unwrap_or_else(|| Paper { title: format!("arXiv {}", id.replace('/', " ")), url: format!("https://arxiv.org/abs/{id}"), ..Default::default() });
            if paper.pdf.is_empty() {
                paper.pdf.push(format!("https://arxiv.org/pdf/{id}"));
            }
            paper
        }
        Reference::Doi(doi) => cleaned(vec![client.by_doi(doi)?]).pop().with_context(|| format!("статтю з DOI {doi} не знайдено"))?,
        Reference::Pdf(link) => {
            let url = Url::parse(link)?;
            let name = url.path_segments().and_then(|mut s| s.next_back()).unwrap_or_default().trim_end_matches(".pdf").trim_end_matches(".PDF").to_owned();
            Paper { title: name, url: link.clone(), pdf: vec![link.clone()], ..Default::default() }
        }
    };
    Ok(paper)
}

/// Кладе PDF у теку й повертає назву файлу. Уже завантажена стаття вдруге не завантажується.
pub fn download(web: &WebClient, paper: &Paper, dir: &Path) -> Result<PathBuf> {
    let path = dir.join(paper.file_name());
    if path.is_file() {
        return Ok(path);
    }
    let title = crate::agent::tools::clip(&paper.title, 80);
    let mut reason = None;
    for link in paper.pdf.iter().take(3) {
        crate::progress::check()?;
        let limit = crate::progress::remaining().map_or(PDF_TIMEOUT, |left| left.min(PDF_TIMEOUT));
        let body = Url::parse(link).map_err(Into::into).and_then(|url| web.download(url, None, limit, MAX_FILE));
        match body {
            Ok(body) if body.iter().take(1024).copied().collect::<Vec<_>>().windows(4).any(|w| w == b"%PDF") => {
                std::fs::create_dir_all(dir)?;
                // Обірваний запис не має лишити в бібліотеці половину файлу.
                let mut file = tempfile::NamedTempFile::new_in(dir)?;
                std::io::Write::write_all(&mut file, &body)?;
                file.persist(&path)?;
                return Ok(path);
            }
            Ok(_) => reason = Some("сайт видавця віддав сторінку, а не PDF".to_owned()),
            Err(error) => reason = Some(format!("{error:#}")),
        }
    }
    let add = "Якщо файл у вас є, додайте його кнопкою «Файл»";
    match reason {
        None => bail!("для статті «{title}» немає PDF у відкритому доступі. {add}"),
        Some(reason) => bail!("не вдалося завантажити «{title}»: {reason}. {add}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    const ARXIV_ANSWER: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>ArXiv Query</title><id>http://arxiv.org/api/x</id>
<entry><id>http://arxiv.org/abs/2101.00001v2</id><published>2021-01-15T10:00:00Z</published><title>Sleep and memory
  consolidation: a model</title><summary>We model sleep &amp; memory. Results show recall improves by 12%.</summary>
<author><name>Jane Doe</name><arxiv:affiliation xmlns:arxiv="http://arxiv.org/schemas/atom">KNU</arxiv:affiliation></author><author><name>Ivan Franko</name></author>
<link href="http://arxiv.org/abs/2101.00001v2" rel="alternate" type="text/html"/><link title="pdf" href="http://arxiv.org/pdf/2101.00001v2" rel="related" type="application/pdf"/></entry></feed>"#;
    const PUBMED_ANSWER: &str = r#"<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article><Journal><JournalIssue><PubDate><Year>2019</Year></PubDate></JournalIssue><Title>Nature</Title></Journal>
<ArticleTitle>Sleep improves <i>memory</i> in adults.</ArticleTitle><Abstract><AbstractText Label="METHODS">We tested 40 adults.</AbstractText><AbstractText Label="RESULTS">Memory after sleep improved by 20%.</AbstractText></Abstract>
<AuthorList><Author><LastName>Walker</LastName><Initials>MP</Initials></Author><Author><LastName>Stickgold</LastName><Initials>R</Initials></Author><Author><LastName>Lee</LastName><Initials>A</Initials></Author></AuthorList></Article></MedlineCitation>
<PubmedData><ArticleIdList><ArticleId IdType="doi">10.1000/ABC</ArticleId><ArticleId IdType="pmc">PMC77</ArticleId></ArticleIdList>
<ReferenceList><Reference><ArticleIdList><ArticleId IdType="doi">10.9999/other</ArticleId></ArticleIdList></Reference></ReferenceList></PubmedData></PubmedArticle></PubmedArticleSet>"#;
    const OPENALEX_ANSWER: &str = r#"{"results":[{"id":"https://openalex.org/W1","doi":"https://doi.org/10.1000/abc","display_name":"Sleep improves memory in adults","publication_year":2019,
"authorships":[{"author":{"display_name":"Matthew P. Walker"}}],"primary_location":{"landing_page_url":"https://doi.org/10.1000/abc","source":{"display_name":"Nature"},"pdf_url":null},
"best_oa_location":{"pdf_url":"https://oa.example/abc.pdf"},"cited_by_count":300,"is_retracted":false,"abstract_inverted_index":{"Memory":[0],"improved":[1]}},
{"id":"https://openalex.org/W2","doi":null,"display_name":"Coffee prices in Brazil","publication_year":2020,"authorships":[],"primary_location":null,"best_oa_location":null,"cited_by_count":0}]}"#;

    /// Сервер, що відповідає за всі бази. Semantic Scholar відмовляє, як це часто буває без ключа.
    fn bases() -> (WebClient, String) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                let mut buf = [0u8; 8192];
                let n = s.read(&mut buf).unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..n]).to_string();
                let path = request.split(' ').nth(1).unwrap_or_default().to_owned();
                let (code, body) = match path.as_str() {
                    p if p.starts_with("/arxiv") => ("200 OK", ARXIV_ANSWER),
                    p if p.starts_with("/s2") => ("429 Too Many Requests", ""),
                    p if p.starts_with("/pubmed/esearch") => ("200 OK", r#"{"esearchresult":{"idlist":["111"]}}"#),
                    p if p.starts_with("/pubmed/efetch") => ("200 OK", PUBMED_ANSWER),
                    p if p.starts_with("/openalex") => ("200 OK", OPENALEX_ANSWER),
                    "/paper.pdf" => ("200 OK", "%PDF-1.4 text"),
                    "/wall.pdf" => ("200 OK", "<html>login</html>"),
                    _ => ("404 Not Found", ""),
                };
                let _ = write!(s, "HTTP/1.1 {code}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        let papers = PapersConfig {
            arxiv: format!("{base}/arxiv"), semantic_scholar: format!("{base}/s2"), pubmed: format!("{base}/pubmed"), openalex: format!("{base}/openalex"),
            ..Default::default()
        };
        (WebClient::new(crate::web::WebConfig { papers, allow_private: true, ..Default::default() }).unwrap(), base)
    }

    #[test]
    fn claims_without_a_source_are_dropped() {
        let text = "Згідно з дослідженнями, сон корисний. [1] Lee та ін. (2021) бачать приріст 20.5%. Отже, за [2] ефекту немає. Однак, не всі дослідження це підтверджують. Тому вплив складний.";
        assert_eq!(without_sweeping_claims(text), "[1] Lee та ін. (2021) бачать приріст 20.5%. Отже, за [2] ефекту немає.");
        assert_eq!(without_sweeping_claims("Загалом статей не знайдено."), "Загалом статей не знайдено.");
    }

    #[test]
    fn the_same_paper_from_several_bases_is_one() {
        let (web, _) = bases();
        let found = search(&web, "sleep memory", None).unwrap();
        assert_eq!(found.errors.len(), 1, "{:?}", found.errors);
        assert_eq!(found.papers.len(), 2, "стаття про каву не стосується запиту: {:?}", found.papers);
        let walker = found.papers.iter().find(|p| p.doi.as_deref() == Some("10.1000/abc")).unwrap();
        assert_eq!((walker.year, walker.citations, walker.venue.as_str()), (Some(2019), Some(300), "Nature"));
        assert_eq!(walker.summary, "We tested 40 adults. Memory after sleep improved by 20%.");
        assert_eq!(walker.url, "https://doi.org/10.1000/abc");
        assert_eq!(walker.pdf, ["https://oa.example/abc.pdf", "https://europepmc.org/articles/PMC77?pdf=render"]);
        let doe = found.papers.iter().find(|p| p.arxiv.is_some()).unwrap();
        assert_eq!((doe.title.as_str(), doe.arxiv.as_deref(), doe.authors.len()), ("Sleep and memory consolidation: a model", Some("2101.00001"), 2));
        assert!(doe.summary.starts_with("We model sleep & memory."));
        assert_eq!(doe.cite(), "Doe, Franko (2021)");
        assert_eq!(doe.file_name(), "Doe 2021 Sleep and memory consolidation a model.pdf");
        let text = listing(&found.query, &found.papers);
        assert!(text.contains("12%") && text.contains("20%") && !text.contains("http"), "{text}");
        // Рік відсіює й те, що база віддала всупереч фільтру.
        assert_eq!(search(&web, "sleep memory", Some(2020)).unwrap().papers.len(), 1);
    }

    #[test]
    fn surnames_in_both_notations() {
        let cite = |authors: &[&str]| Paper { authors: authors.iter().map(|a| (*a).into()).collect(), year: Some(2020), ..Default::default() }.cite();
        assert_eq!(cite(&["Walker MP"]), "Walker (2020)");
        assert_eq!(cite(&["van der Berg J", "Lee A"]), "van der Berg, Lee (2020)");
        assert_eq!(cite(&["Matthew P. Walker", "A", "B"]), "Walker та ін. (2020)");
        assert_eq!(cite(&[]), "(2020)");
    }

    #[test]
    fn a_reference_is_understood_in_any_form() {
        use Reference::*;
        let known: Vec<Paper> = (1..=5).map(|number| Paper { number, ..Default::default() }).collect();
        for (text, expected) in [
            ("Прочитай статтю 2", vec![Number(2)]),
            ("порівняй статті 1, 3 і 4 за методом", vec![Number(1), Number(3), Number(4)]),
            ("Відкрий [5]", vec![Number(5)]),
            ("Завантаж статтю №3.", vec![Number(3)]),
            ("Прочитай статтю 9", vec![]),
            ("Поясни статтю 2 Кримінального кодексу", vec![]),
            ("статті за 2020 рік", vec![]),
            ("Дай 3 статті про сон", vec![]),
            ("https://arxiv.org/abs/1706.03762v5 про що це?", vec![Arxiv("1706.03762".into())]),
            ("arXiv:hep-th/9901001", vec![Arxiv("hep-th/9901001".into())]),
            ("Перекажи https://doi.org/10.1038/Nature14539.", vec![Doi("10.1038/nature14539".into())]),
            ("(10.1016/S0140-6736(20)30183-5)", vec![Doi("10.1016/s0140-6736(20)30183-5".into())]),
            ("https://site.example/a/paper.pdf", vec![Pdf("https://site.example/a/paper.pdf".into())]),
        ] {
            assert_eq!(references(text, &known), expected, "{text}");
        }
        assert!(references("Прочитай статтю 2", &[]).is_empty());
    }

    #[test]
    fn years_and_wishes() {
        for (text, year) in [
            ("статті про сон після 2020", Some(2021)), ("з 2019 року", Some(2019)), ("за останні 5 років", Some(2021)), ("за останній рік", Some(2025)),
            ("події 1932 року", None), ("статті про сон", None),
        ] {
            assert_eq!(from_year(text, 2026), year, "{text}");
        }
        assert!(only_download("Завантаж статтю 2") && !only_download("Завантаж статтю 2 і перекажи"));
    }

    #[test]
    fn only_real_pdfs_get_into_the_library() {
        let (web, base) = bases();
        let dir = tempfile::tempdir().unwrap();
        let paper = |pdf: &[&str]| Paper { title: "Sleep/../memory".into(), pdf: pdf.iter().map(|p| format!("{base}{p}")).collect(), ..Default::default() };
        let error = download(&web, &paper(&["/wall.pdf"]), dir.path()).unwrap_err().to_string();
        assert!(error.contains("а не PDF"), "{error}");
        assert!(download(&web, &paper(&[]), dir.path()).unwrap_err().to_string().contains("відкритому доступі"));
        // Перша адреса не працює — береться наступна.
        let path = download(&web, &paper(&["/wall.pdf", "/paper.pdf"]), dir.path()).unwrap();
        assert_eq!(path, dir.path().join("Sleep memory.pdf"));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
