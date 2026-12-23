//! Вихід в інтернет: пошук через SearXNG і завантаження сторінок як retrieval.
//!
//! SearXNG — мета-пошуковик, який можна підняти у себе (див. README): він опитує Google,
//! Bing, DuckDuckGo, Вікіпедію тощо й віддає результати в JSON, без ключів і лімітів.
//!
//! Як це працює в діалозі:
//! 1. роутер ([`crate::router`]) помічає, що запиту потрібні свіжі дані або в ньому є посилання;
//! 2. робиться пошук, завантажуються кілька перших сторінок (і посилання з повідомлення);
//! 3. `sources` вибирає з тексту речення, що відповідають на запит, і прибирає повтори; модель
//!    читає лише їх, а перелік джерел під відповіддю показує програма.
//!
//! Безпека: завантажуються лише http(s); адреси в локальній мережі й localhost заборонені
//! (захист від SSRF), якщо не задано `allow_private`; розмір і час відповіді обмежені.

use std::io::Read;
use std::net::{IpAddr, ToSocketAddrs};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use reqwest::redirect::Policy;
use scraper::{Html, Selector};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::sources::{self, Kind, Text};

#[derive(Clone, Debug)]
pub struct WebConfig {
    /// Адреса SearXNG, наприклад http://127.0.0.1:8888
    pub searxng_url: String,
    /// Скільки результатів пошуку брати.
    pub max_results: usize,
    /// Скільки перших сторінок завантажувати повністю.
    pub fetch_pages: usize,
    pub timeout: Duration,
    /// Дозволити завантаження з локальної мережі (лише для тестів і довірених середовищ).
    pub allow_private: bool,
    /// Мова пошуку для SearXNG (uk, en, all…).
    pub language: String,
    /// Двигуни SearXNG через кому (порожньо — як налаштовано в інстансі).
    pub engines: String,
    /// Бази наукових статей.
    pub papers: crate::papers::PapersConfig,
}

impl Default for WebConfig {
    fn default() -> Self {
        WebConfig {
            searxng_url: "http://127.0.0.1:8888".into(),
            max_results: 5,
            fetch_pages: 2,
            timeout: Duration::from_secs(10),
            allow_private: false,
            language: "uk".into(),
            engines: String::new(),
            papers: Default::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchHit {
    pub title: String,
    pub url: String,
    #[serde(default, alias = "content")]
    pub snippet: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Passage {
    pub text: String,
    pub url: String,
    pub score: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WebResult {
    pub query: String,
    pub hits: Vec<SearchHit>,
    /// Що читає модель: уривок n узято з `hits[n]`, і на нього вказує номер `[n + 1]` у відповіді.
    pub passages: Vec<Passage>,
    pub errors: Vec<String>,
    /// Скільки тривали пошук і завантаження сторінок.
    #[serde(default)]
    pub millis: u64,
}

#[derive(Deserialize)]
struct SearxResponse {
    #[serde(default)]
    results: Vec<SearchHit>,
}

/// Скільки різних сторінок потрапляє у відповідь.
const MAX_SOURCES: usize = 4;
const MAX_PAGE_BYTES: u64 = 2 * 1024 * 1024;
pub(crate) const BUSY: &str = "забагато запитів";
const MAX_REDIRECTS: usize = 5;

pub struct WebClient {
    cfg: WebConfig,
    // Option лише для того, щоб у Drop забрати клієнти і знищити їх поза async-контекстом.
    http: Option<Http>,
}

struct Http {
    /// SearXNG: адресу задав власник сервера, тож вона може бути й локальною.
    search: reqwest::blocking::Client,
    /// Сторінки з інтернету: кожне перенаправлення перевіряється, як і перша адреса.
    pages: reqwest::blocking::Client,
}

/// Блокуючий клієнт reqwest має власний рантайм tokio і панікує, якщо його створити чи знищити
/// всередині async-коду (наприклад, у main сервера). Тому в такому разі робимо це в окремому потоці.
fn off_runtime<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| s.spawn(f).join().expect("web client thread"))
    } else {
        f()
    }
}

impl Drop for WebClient {
    fn drop(&mut self) {
        if let Some(c) = self.http.take() {
            off_runtime(move || drop(c));
        }
    }
}

/// Адреса, недоступна з інтернету: локальна мережа, цей комп'ютер або NAT провайдера (100.64.0.0/10).
/// IPv4, записаний як IPv6 (`::ffff:10.0.0.1`), розпізнається теж.
pub fn is_private(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(v) => {
            v.is_private()
                || v.is_loopback()
                || v.is_link_local()
                || v.is_unspecified()
                || v.is_broadcast()
                || v.octets()[0] == 100 && (v.octets()[1] & 0xC0) == 64
        }
        IpAddr::V6(v) => v.is_loopback() || v.is_unspecified() || v.is_unique_local() || v.is_unicast_link_local(),
    }
}

/// Дозволяє лише http(s) і, якщо не задано `allow_private`, лише адреси поза локальною мережею.
fn check_url(url: &Url, allow_private: bool) -> Result<()> {
    if !matches!(url.scheme(), "http" | "https") {
        bail!("дозволені лише http і https");
    }
    if !allow_private {
        let host = url.host_str().context("немає хоста")?;
        let port = url.port_or_known_default().unwrap_or(80);
        for addr in (host, port).to_socket_addrs()? {
            if is_private(addr.ip()) {
                bail!("{host}: адреса в локальній мережі заборонена");
            }
        }
    }
    Ok(())
}

/// Публічна сторінка може перенаправити на локальну адресу, тож перевіряється кожен крок.
fn page_redirects(allow_private: bool) -> Policy {
    Policy::custom(move |attempt| {
        if attempt.previous().len() > MAX_REDIRECTS {
            return attempt.error("забагато перенаправлень");
        }
        match check_url(attempt.url(), allow_private) {
            Ok(()) => attempt.follow(),
            Err(error) => attempt.error(format!("{error:#}")),
        }
    })
}

/// Видимий текст HTML-сторінки без скриптів, стилів і навігації, по рядку на абзац.
pub fn html_to_text(html: &str) -> (String, String) {
    let doc = Html::parse_document(html);
    let title = Selector::parse("title")
        .ok()
        .and_then(|s| doc.select(&s).next())
        .map(|t| t.text().collect::<String>().trim().to_string())
        .unwrap_or_default();
    let body_sel = Selector::parse("article, main, body").unwrap();
    let skip = [
        "script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg",
    ];
    let blocks = [
        "p", "div", "li", "tr", "br", "section", "article", "table", "ul", "ol", "dl", "dt", "dd", "blockquote", "pre",
        "h1", "h2", "h3", "h4", "h5", "h6", "figure", "figcaption", "main", "body",
    ];
    let mut out = String::new();
    let mut block = None;
    if let Some(root) = doc.select(&body_sel).next() {
        for node in root.descendants() {
            if let Some(t) = node.value().as_text() {
                let hidden = node.ancestors().any(|a| {
                    a.value()
                        .as_element()
                        .is_some_and(|e| skip.contains(&e.name()))
                });
                if !hidden {
                    let t = t.trim();
                    if !t.is_empty() {
                        // Заголовок і абзац без крапки між ними не мають злитися в одне речення.
                        let own = node.ancestors()
                            .find(|a| a.value().as_element().is_some_and(|e| blocks.contains(&e.name())))
                            .map(|a| a.id());
                        if own != block && !out.is_empty() {
                            out.push('\n');
                        }
                        block = own;
                        out.extend(t.split_whitespace().flat_map(|w| [w, " "]));
                    }
                }
            }
        }
    }
    (title, out.lines().map(str::trim).collect::<Vec<_>>().join("\n"))
}

/// Ріже текст на уривки ~`size` символів по межах речень.
pub fn chunk_text(text: &str, size: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut start = 0;
    let ends = text.char_indices().filter(|&(i, c)| {
        // Крапка всередині «20.5%» чи адреси речення не закінчує.
        c == '\n' || matches!(c, '.' | '!' | '?') && text[i + 1..].chars().next().is_none_or(char::is_whitespace)
    }).map(|(i, _)| i + 1).chain([text.len()]);
    for end in ends {
        let sentence = &text[start..end];
        start = end;
        if cur.chars().count() + sentence.chars().count() > size && !cur.is_empty() {
            chunks.push(cur.trim().to_string());
            cur.clear();
        }
        cur.push_str(sentence);
        if cur.chars().count() > size * 2 {
            chunks.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        chunks.push(cur.trim().to_string());
    }
    chunks
}

/// Посилання http(s) у тексті повідомлення.
pub fn find_urls(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| w.trim_matches(|c: char| "()[]<>\"'.,;!?«»".contains(c)))
        .filter(|w| w.starts_with("http://") || w.starts_with("https://"))
        .filter(|w| Url::parse(w).is_ok())
        .map(String::from)
        .collect()
}

impl WebClient {
    pub fn new(cfg: WebConfig) -> Result<Self> {
        let (timeout, allow_private) = (cfg.timeout, cfg.allow_private);
        let http = off_runtime(move || {
            let client = |redirect| {
                reqwest::blocking::Client::builder()
                    .timeout(timeout)
                    .user_agent("Mozilla/5.0 (compatible; KernoBot/0.1)")
                    .redirect(redirect)
                    .build()
            };
            anyhow::Ok(Http { search: client(Policy::limited(MAX_REDIRECTS))?, pages: client(page_redirects(allow_private))? })
        })?;
        Ok(WebClient { cfg, http: Some(http) })
    }

    fn http(&self) -> &Http {
        self.http.as_ref().expect("web client")
    }

    pub fn config(&self) -> &WebConfig {
        &self.cfg
    }

    pub(crate) fn request_timeout(&self) -> Result<Duration> {
        crate::progress::check()?;
        Ok(crate::progress::remaining().map_or(self.cfg.timeout, |remaining| self.cfg.timeout.min(remaining)))
    }

    pub fn search(&self, query: &str) -> Result<Vec<SearchHit>> {
        let mut url = Url::parse(&self.cfg.searxng_url)
            .context("неправильна адреса SearXNG")?
            .join("search")?;
        url.query_pairs_mut()
            .append_pair("q", query)
            .append_pair("format", "json")
            .append_pair("language", &self.cfg.language);
        if !self.cfg.engines.is_empty() {
            url.query_pairs_mut()
                .append_pair("engines", &self.cfg.engines);
        }
        let resp = match self.http().search.get(url).timeout(self.request_timeout()?).send() {
            Ok(r) => r,
            Err(e) => match crate::searxng::status() {
                Some(st) => bail!("SearXNG недоступний: {st}"),
                None => return Err(e).context("SearXNG недоступний"),
            },
        };
        if resp.status() == reqwest::StatusCode::FORBIDDEN {
            bail!("SearXNG відповів 403: увімкніть формат json у settings.yml (search.formats: [html, json])");
        }
        let r: SearxResponse = resp
            .error_for_status()?
            .json()
            .context("SearXNG повернув не JSON")?;
        let mut hits: Vec<SearchHit> = r
            .results
            .into_iter()
            .filter(|h| h.url.starts_with("http"))
            .collect();
        hits.truncate(self.cfg.max_results);
        Ok(hits)
    }

    /// Файл або відповідь API цілком, якщо вона не більша за `limit` байтів. Адреса перевіряється, як і для сторінок.
    pub(crate) fn download(&self, url: Url, header: Option<(&str, &str)>, timeout: Duration, limit: u64) -> Result<Vec<u8>> {
        check_url(&url, self.cfg.allow_private)?;
        let mut request = self.http().pages.get(url).timeout(timeout);
        if let Some((name, value)) = header {
            request = request.header(name, value);
        }
        // Адреса в тексті помилки могла б показати ключ доступу до бази.
        let response = request.send().map_err(reqwest::Error::without_url)?;
        match response.status().as_u16() {
            200..=299 => {}
            429 => bail!("{BUSY}, спробуйте пізніше"),
            404 => bail!("не знайдено"),
            code => bail!("сайт відповів {code}"),
        }
        let mut body = Vec::new();
        response.take(limit + 1).read_to_end(&mut body).context("завантаження обірвалося")?;
        anyhow::ensure!(body.len() as u64 <= limit, "файл більший за {} МБ", limit / 1024 / 1024);
        Ok(body)
    }

    /// Завантажує сторінку й повертає (заголовок, текст).
    pub fn fetch(&self, raw: &str) -> Result<(String, String)> {
        crate::progress::check()?;
        let url = Url::parse(raw)?;
        check_url(&url, self.cfg.allow_private)?;
        let resp = self.http().pages.get(url).timeout(self.request_timeout()?).send()?.error_for_status()?;
        let ctype = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_lowercase();
        if !(ctype.is_empty()
            || ctype.contains("html")
            || ctype.contains("text")
            || ctype.contains("json")
            || ctype.contains("xml"))
        {
            bail!("непідтримуваний тип вмісту {ctype}");
        }
        let mut body = String::new();
        // Обірване завантаження не помилка: вистачить тексту, який уже прийшов.
        let _ = resp.take(MAX_PAGE_BYTES).read_to_string(&mut body);
        Ok(
            if ctype.contains("html") || body.trim_start().starts_with('<') {
                html_to_text(&body)
            } else {
                (String::new(), body)
            },
        )
    }

    /// Пошук + завантаження сторінок + відбір речень, не більше `budget` символів.
    pub fn research(&self, query: &str, extra_urls: &[String], budget: usize) -> WebResult {
        self.research_with_search(query, extra_urls, budget, false)
    }

    pub(crate) fn research_with_search(
        &self, query: &str, extra_urls: &[String], budget: usize, force_search: bool,
    ) -> WebResult {
        let mut res = WebResult {
            query: query.to_string(),
            ..Default::default()
        };
        let started = Instant::now();
        let mut texts: Vec<Text> = Vec::new();
        for u in extra_urls {
            match self.fetch(u) {
                Ok((title, text)) => {
                    res.hits.push(SearchHit {
                        title: if title.is_empty() { u.clone() } else { title },
                        url: u.clone(),
                        snippet: text.chars().take(200).collect(),
                    });
                    texts.push(Text { url: u.clone(), text, kind: Kind::Link });
                }
                Err(e) => res.errors.push(format!("{u}: {e:#}")),
            }
        }
        if extra_urls.is_empty() || (force_search && !query.is_empty()) {
            match self.search(query) {
                Ok(hits) => {
                    for h in &hits {
                        if !h.snippet.is_empty() {
                            texts.push(Text { url: h.url.clone(), text: h.snippet.clone(), kind: Kind::Snippet });
                        }
                    }
                    for h in hits.iter().take(self.cfg.fetch_pages) {
                        match self.fetch(&h.url) {
                            Ok((_, text)) => texts.push(Text { url: h.url.clone(), text, kind: Kind::Page }),
                            Err(e) => res.errors.push(format!("{}: {e:#}", h.url)),
                        }
                    }
                    res.hits.extend(hits);
                }
                Err(e) => res.errors.push(format!("пошук: {e:#}")),
            }
        }
        res.passages = sources::select(query, &mut res.hits, &texts, budget, MAX_SOURCES);
        res.millis = started.elapsed().as_millis() as u64;
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    #[test]
    fn local_addresses_are_private_in_any_notation() {
        for ip in ["127.0.0.1", "10.0.0.1", "100.64.3.4", "::1", "fd00::1", "fe80::1", "::ffff:10.0.0.1", "::ffff:127.0.0.1"] {
            assert!(is_private(ip.parse().unwrap()), "{ip}");
        }
        for ip in ["203.0.113.5", "100.128.0.1", "::ffff:203.0.113.5", "2001:db8::1"] {
            assert!(!is_private(ip.parse().unwrap()), "{ip}");
        }
    }

    /// Крихітний HTTP-сервер: /search → JSON як у SearXNG, /page → HTML.
    fn mock_server() -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in l.incoming().flatten().take(8) {
                let mut s = stream;
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let (ctype, body) = if req.starts_with("GET /search") {
                    let page = format!("http://{addr}/page");
                    (
                        "application/json",
                        format!(
                            r#"{{"results":[{{"title":"Київ — столиця","url":"{page}","content":"Київ є столицею України."}}]}}"#
                        ),
                    )
                } else {
                    ("text/html; charset=utf-8", "<html><head><title>Про Київ</title><script>var x=1;</script></head><body><nav>меню</nav><main><p>Київ — столиця й найбільше місто України, розташоване на річці Дніпро. Населення міста близько трьох мільйонів людей.</p></main></body></html>".to_string())
                };
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        format!("http://{addr}")
    }

    #[test]
    fn search_fetch_and_rank() {
        let base = mock_server();
        let mut cfg = WebConfig {
            searxng_url: base.clone(),
            allow_private: true,
            ..Default::default()
        };
        let c = WebClient::new(cfg.clone()).unwrap();
        let r = c.research("столиця України Київ", &[], 900);
        assert!(r.errors.is_empty(), "{:?}", r.errors);
        assert_eq!(r.hits.len(), 1);
        assert!(
            r.passages.iter().any(|p| p.text.contains("Дніпро")),
            "{:?}",
            r.passages
        );
        assert!(r
            .passages
            .iter()
            .all(|p| !p.text.contains("var x") && !p.text.contains("меню")));

        let with_link = c.research_with_search(
            "столиця України Київ", &[format!("{base}/other")], 900, true,
        );
        assert!(with_link.errors.is_empty(), "{:?}", with_link.errors);
        assert!(with_link.hits.iter().any(|h| h.url == format!("{base}/page")));
        assert!(with_link.hits.iter().any(|h| h.url == format!("{base}/other")));

        // Без allow_private локальні адреси не завантажуються (захист від SSRF).
        cfg.allow_private = false;
        let c = WebClient::new(cfg).unwrap();
        assert!(c.fetch(&format!("{base}/page")).is_err());
    }

    #[test]
    fn a_page_cannot_redirect_into_the_local_network() {
        let target = mock_server();
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let site = format!("http://{}", l.local_addr().unwrap());
        let location = format!("{target}/page");
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                let _ = s.read(&mut [0u8; 4096]);
                let _ = write!(s, "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        });
        let client = |allow_private| WebClient::new(WebConfig { allow_private, ..Default::default() }).unwrap();
        assert!(client(true).fetch(&site).unwrap().1.contains("Дніпро"));
        // Сайт із тесту сам локальний, тож запит іде повз перевірку першої адреси.
        let error = client(false).http().pages.get(&site).send().unwrap_err();
        assert!(error.is_redirect() && format!("{:#}", anyhow::Error::from(error)).contains("локальній мережі"));
    }

    #[test]
    fn urls_and_chunks() {
        assert_eq!(
            find_urls("глянь (https://uk.wikipedia.org/wiki/Київ), будь ласка"),
            vec!["https://uk.wikipedia.org/wiki/Київ"]
        );
        assert_eq!(chunk_text("Recall rose by 20.5% (p < 0.01). Next one.", 34), ["Recall rose by 20.5% (p < 0.01).", "Next one."]);
        let text = "Речення один. ".repeat(100);
        assert!(chunk_text(&text, 200)
            .iter()
            .all(|c| c.chars().count() <= 420));
    }
}
