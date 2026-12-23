//! Щоденні ціни з відкритих джерел без ключів: Binance (криптовалюта), Yahoo Finance (акції, індекси,
//! сировина, валютні пари) і НБУ (курс гривні), а також із таблиці, яку додав користувач.
//!
//! Запитуються лише публічні котирування. Ключів чи доступу до біржового рахунку тут немає.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use chrono::{DateTime, Datelike, Duration, Local, NaiveDate, TimeZone, Utc, Weekday};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use crate::agent::docs;
use crate::web::WebClient;

/// Скільки років історії брати.
const YEARS: i64 = 10;
/// Скільки хвилин збережені ціни вважаються свіжими.
const FRESH_MINUTES: i64 = 10;
const BINANCE_PAGE: usize = 1000;
const DAY_MS: i64 = 86_400_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    Binance,
    Yahoo,
    Nbu,
    File,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Asset {
    pub source: Source,
    /// Позначення в джерелі: BTCUSDT, AAPL, usd, prices.csv.
    pub symbol: String,
    /// Назва для людини.
    pub name: String,
}

/// Слова, за якими впізнається актив, його позначення й назва. Зірочка означає будь-яке закінчення.
const KNOWN: &[(&[&str], Source, &str, &str)] = &[
    (&["біткоїн*", "біткойн*", "bitcoin*", "btc"], Source::Binance, "BTCUSDT", "Біткоїн"),
    (&["ефір", "ефіру", "ефіріум*", "етеріум*", "ethereum*", "eth"], Source::Binance, "ETHUSDT", "Ефір"),
    (&["солан*", "solana", "sol"], Source::Binance, "SOLUSDT", "Solana"),
    (&["ріпл*", "ripple", "xrp"], Source::Binance, "XRPUSDT", "XRP"),
    (&["догікоїн*", "dogecoin", "doge"], Source::Binance, "DOGEUSDT", "Dogecoin"),
    (&["cardano", "ada"], Source::Binance, "ADAUSDT", "Cardano"),
    (&["toncoin", "ton"], Source::Binance, "TONUSDT", "Toncoin"),
    (&["лайткоїн*", "litecoin", "ltc"], Source::Binance, "LTCUSDT", "Litecoin"),
    (&["bnb"], Source::Binance, "BNBUSDT", "BNB"),
    (&["eurusd", "eur/usd"], Source::Yahoo, "EURUSD=X", "Євро до долара"),
    (&["долар*", "dollar*", "usd"], Source::Nbu, "usd", "Долар до гривні"),
    (&["євро", "euro", "eur"], Source::Nbu, "eur", "Євро до гривні"),
    (&["злот*", "pln"], Source::Nbu, "pln", "Злотий до гривні"),
    (&["фунт*", "gbp"], Source::Nbu, "gbp", "Фунт до гривні"),
    (&["золото", "золота", "золоту", "золотом", "gold"], Source::Yahoo, "GC=F", "Золото"),
    (&["срібл*", "silver"], Source::Yahoo, "SI=F", "Срібло"),
    (&["нафт*", "brent"], Source::Yahoo, "BZ=F", "Нафта Brent"),
    (&["s&p", "sp500", "s&p500"], Source::Yahoo, "^GSPC", "Індекс S&P 500"),
    (&["nasdaq", "насдак*"], Source::Yahoo, "^IXIC", "Індекс Nasdaq"),
    (&["apple", "aapl"], Source::Yahoo, "AAPL", "Apple"),
    (&["tesla", "тесла", "тесли", "теслу", "tsla"], Source::Yahoo, "TSLA", "Tesla"),
    (&["nvidia", "нвідіа*", "nvda"], Source::Yahoo, "NVDA", "Nvidia"),
    (&["microsoft", "майкрософт*", "msft"], Source::Yahoo, "MSFT", "Microsoft"),
    (&["google", "гугл*", "alphabet", "googl"], Source::Yahoo, "GOOGL", "Alphabet (Google)"),
    (&["amazon", "амазон*", "amzn"], Source::Yahoo, "AMZN", "Amazon"),
];

impl Asset {
    fn new(source: Source, symbol: &str, name: &str) -> Self {
        Asset { source, symbol: symbol.into(), name: name.into() }
    }

    /// Актив за словом із розмови: «біткоїна», «AAPL».
    pub fn known(word: &str) -> Option<Self> {
        let word = word.to_lowercase();
        KNOWN.iter()
            .find(|(starts, ..)| starts.iter().any(|s| s.strip_suffix('*').map_or(word == *s, |start| word.starts_with(start))))
            .map(|(_, source, symbol, name)| Asset::new(*source, symbol, name))
    }

    /// Актив з аргументу інструмента: назва, біржове позначення або файл із цінами.
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.trim().trim_start_matches('$');
        if docs::is_table(text) {
            return Ok(Asset::new(Source::File, text, text));
        }
        if let Some(asset) = KNOWN.iter().find(|k| k.2.eq_ignore_ascii_case(text)).map(|k| Asset::new(k.1, k.2, k.3)).or_else(|| Asset::known(text)) {
            return Ok(asset);
        }
        if let Some(asset) = text.split_whitespace().find_map(Asset::known) {
            return Ok(asset);
        }
        let symbol = text.to_uppercase();
        ensure!(
            (1..=15).contains(&symbol.len()) && symbol.chars().all(|c| c.is_ascii_alphanumeric() || "=^.-".contains(c)),
            "не знаю активу «{text}». Потрібна назва (біткоїн, золото, долар), біржове позначення (AAPL, BTCUSDT) або файл CSV з цінами"
        );
        let source = if symbol.len() > 5 && symbol.ends_with("USDT") { Source::Binance } else { Source::Yahoo };
        Ok(Asset::new(source, &symbol, &symbol))
    }

    /// Комісія разом зі спредом за одну угоду, частка від суми. Навмисно не найменша можлива.
    pub fn cost(&self) -> f64 {
        match self.source {
            Source::Binance => 0.0015,
            Source::Yahoo | Source::File => 0.001,
            // Готівковий чи картковий курс відрізняється від офіційного.
            Source::Nbu => 0.005,
        }
    }

    pub fn origin(&self) -> &'static str {
        match self.source {
            Source::Binance => "Binance",
            Source::Yahoo => "Yahoo Finance",
            Source::Nbu => "НБУ",
            Source::File => "ваш файл",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Series {
    /// Ціни закриття завершених днів за зростанням дати.
    pub days: Vec<(NaiveDate, f64)>,
    /// Остання відома ціна; день може ще тривати.
    pub price: f64,
    pub currency: String,
    /// Дроблення акцій: дата й у скільки разів побільшало акцій.
    #[serde(default)]
    pub splits: Vec<(NaiveDate, f64)>,
    /// Коли ціни отримано, Unix-час у секундах.
    pub fetched: i64,
    /// Джерело не відповіло, тож це давніші збережені ціни.
    #[serde(skip)]
    pub stale: bool,
}

impl Series {
    /// Торгується й у вихідні.
    pub fn around_clock(&self) -> bool {
        self.days.iter().rev().take(14).any(|(d, _)| d.weekday() == Weekday::Sun)
    }

    /// Скільки торгових днів у стількох календарних.
    pub fn bars(&self, days: usize) -> usize {
        if self.around_clock() { days } else { ((days * 5) as f64 / 7.0).round().max(1.0) as usize }
    }

    fn check(mut self) -> Result<Self> {
        self.days.retain(|(_, price)| price.is_finite() && *price > 0.0);
        self.days.sort_by_key(|d| d.0);
        self.days.dedup_by_key(|d| d.0);
        ensure!(!self.days.is_empty() && self.price.is_finite() && self.price > 0.0, "джерело не повернуло цін");
        Ok(self)
    }
}

/// Ціни активу. `cache` — тека збережених цін: повторні запитання не навантажують джерело,
/// а без зв'язку лишається останнє відоме.
pub fn load(asset: &Asset, web: Option<&WebClient>, library: docs::Library, cache: &Path) -> Result<Series> {
    if asset.source == Source::File {
        let days = docs::prices(library, &asset.symbol)?;
        let price = days.last().context("у файлі немає цін")?.1;
        let series = Series { days, price, fetched: Utc::now().timestamp(), ..Default::default() }.check()?;
        let span = (series.days[series.days.len() - 1].0 - series.days[0].0).num_days();
        ensure!(span <= 3 * series.days.len() as i64, "у файлі не щоденні ціни: {} рядків за {span} днів", series.days.len());
        return Ok(series);
    }
    let name: String = asset.symbol.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    let path = cache.join(format!("{}-{name}.json", asset.origin().split(' ').next().unwrap_or_default()));
    let saved = crate::storage::load_json::<Series>(&path);
    let now = Utc::now();
    if let Some(series) = saved.as_ref().filter(|s| (0..FRESH_MINUTES * 60).contains(&(now.timestamp() - s.fetched))) {
        return Ok(series.clone());
    }
    let web = web.context("для котирувань потрібен інтернет, а він вимкнений (запустіть сервер з --web). Без нього можна додати файл CSV зі стовпцями дати й ціни");
    let fetched = web.and_then(|web| match asset.source {
        Source::Binance => binance(web, &asset.symbol, now),
        Source::Yahoo => yahoo(web, &asset.symbol, now),
        _ => nbu(web, &asset.symbol),
    }).and_then(Series::check);
    match (fetched, saved) {
        (Ok(mut series), _) => {
            series.fetched = now.timestamp();
            crate::storage::save_json(&path, &series)?;
            Ok(series)
        }
        // «Стоп» і ліміт часу — не проблема джерела.
        (Err(error), Some(saved)) => {
            crate::progress::check()?;
            tracing::warn!("{}: {error:#}", asset.origin());
            Ok(Series { stale: true, ..saved })
        }
        // Чат показує лише верхній рядок помилки, тож причина має бути в ньому.
        (Err(error), None) => bail!("{}: не вдалося отримати ціни «{}». Причина: {error:#}", asset.origin(), asset.name),
    }
}

fn number(value: &Value) -> Option<f64> {
    value.as_f64().or_else(|| value.as_str()?.parse().ok())
}

fn binance(web: &WebClient, symbol: &str, now: DateTime<Utc>) -> Result<Series> {
    let mut start = (now - Duration::days(365 * YEARS)).timestamp_millis();
    let mut series = Series { currency: "USDT".into(), ..Default::default() };
    loop {
        let url = Url::parse_with_params(
            "https://data-api.binance.vision/api/v3/klines",
            [("symbol", symbol), ("interval", "1d"), ("limit", &BINANCE_PAGE.to_string()), ("startTime", &start.to_string())],
        )?;
        let page = web.json(&url)?;
        let (count, last) = klines(&page, now.timestamp_millis(), &mut series)?;
        if count < BINANCE_PAGE || last < start {
            return Ok(series);
        }
        start = last + DAY_MS;
    }
}

/// Додає сторінку свічок. Повертає їхню кількість і час відкриття останньої.
fn klines(page: &Value, now: i64, series: &mut Series) -> Result<(usize, i64)> {
    let rows = page.as_array().context("Binance: неочікувана відповідь")?;
    let mut last = 0;
    for row in rows {
        let (Some(open), Some(close), Some(end)) = (row[0].as_i64(), number(&row[4]), row[6].as_i64()) else { bail!("Binance: неочікувана свічка") };
        last = open;
        series.price = close;
        // Сьогоднішня свічка ще змінюється, тож у навчання й перевірку не входить.
        if end < now {
            series.days.push((Utc.timestamp_millis_opt(open).single().context("Binance: неправильна дата")?.date_naive(), close));
        }
    }
    Ok((rows.len(), last))
}

fn yahoo(web: &WebClient, symbol: &str, now: DateTime<Utc>) -> Result<Series> {
    let mut url = Url::parse("https://query1.finance.yahoo.com/v8/finance/chart/")?;
    url.path_segments_mut().map_err(|()| anyhow::anyhow!("адреса"))?.pop_if_empty().push(symbol);
    url.query_pairs_mut().append_pair("range", &format!("{YEARS}y")).append_pair("interval", "1d").append_pair("events", "split");
    chart(&web.json(&url)?, now.timestamp())
}

fn chart(page: &Value, now: i64) -> Result<Series> {
    let result = &page["chart"]["result"][0];
    let meta = &result["meta"];
    let offset = meta["gmtoffset"].as_i64().unwrap_or(0);
    let date = |time: i64| Utc.timestamp_opt(time + offset, 0).single().map(|t| t.date_naive());
    let times = result["timestamp"].as_array().context("Yahoo Finance: цін немає, перевірте позначення")?;
    let closes = &result["indicators"]["quote"][0]["close"];
    // Ціни з поправкою на дивіденди: інакше день виплати схожий на падіння.
    let adjusted = &result["indicators"]["adjclose"][0]["adjclose"];
    let open = meta["currentTradingPeriod"]["regular"]["end"].as_i64().is_some_and(|end| now < end);
    let today = date(now);
    let mut series = Series {
        price: number(&meta["regularMarketPrice"]).context("Yahoo Finance: немає поточної ціни")?,
        currency: meta["currency"].as_str().unwrap_or_default().into(),
        ..Default::default()
    };
    for (i, time) in times.iter().enumerate() {
        let day = time.as_i64().and_then(date);
        let price = number(&adjusted[i]).or_else(|| number(&closes[i]));
        if let (Some(day), Some(price)) = (day, price) {
            if !(open && Some(day) == today) {
                series.days.push((day, price));
            }
        }
    }
    for split in result["events"]["splits"].as_object().into_iter().flat_map(|s| s.values()) {
        if let (Some(day), Some(n), Some(d)) = (split["date"].as_i64().and_then(date), number(&split["numerator"]), number(&split["denominator"])) {
            if n > 0.0 && d > 0.0 {
                series.splits.push((day, n / d));
            }
        }
    }
    Ok(series)
}

fn nbu(web: &WebClient, currency: &str) -> Result<Series> {
    let today = Local::now().date_naive();
    let day = |d: NaiveDate| d.format("%Y%m%d").to_string();
    let url = Url::parse_with_params(
        "https://bank.gov.ua/NBU_Exchange/exchange_site?json",
        [("start", day(today - Duration::days(365 * YEARS))), ("end", day(today)), ("valcode", currency.into()), ("sort", "exchangedate".into()), ("order", "asc".into())],
    )?;
    rates(&web.json(&url)?)
}

fn rates(page: &Value) -> Result<Series> {
    let mut series = Series { currency: "грн".into(), ..Default::default() };
    for row in page.as_array().context("НБУ: неочікувана відповідь")? {
        let day = row["exchangedate"].as_str().and_then(|d| NaiveDate::parse_from_str(d, "%d.%m.%Y").ok());
        let (Some(day), Some(rate)) = (day, number(&row["rate_per_unit"]).or_else(|| number(&row["rate"]))) else { bail!("НБУ: неочікуваний запис") };
        // На вихідні НБУ повторює курс п'ятниці.
        if !matches!(day.weekday(), Weekday::Sat | Weekday::Sun) {
            series.days.push((day, rate));
        }
    }
    series.days.sort_by_key(|d| d.0);
    series.price = series.days.last().map_or(0.0, |d| d.1);
    Ok(series)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn day(text: &str) -> NaiveDate {
        text.parse().unwrap()
    }

    #[test]
    fn assets_are_recognized() {
        for (text, symbol, source) in [
            ("біткоїна", "BTCUSDT", Source::Binance), ("BTC", "BTCUSDT", Source::Binance), ("btcusdt", "BTCUSDT", Source::Binance),
            ("PEPEUSDT", "PEPEUSDT", Source::Binance), ("долара", "usd", Source::Nbu), ("курс євро", "eur", Source::Nbu),
            ("акції Tesla", "TSLA", Source::Yahoo), ("$ibm", "IBM", Source::Yahoo), ("^GSPC", "^GSPC", Source::Yahoo),
            ("EUR/USD", "EURUSD=X", Source::Yahoo), ("ціни.csv", "ціни.csv", Source::File),
        ] {
            let asset = Asset::parse(text).unwrap();
            assert_eq!((asset.symbol.as_str(), asset.source), (symbol, source), "{text}");
        }
        assert!(Asset::parse("погода в Києві").is_err());
        assert!(Asset::parse("../../etc").is_err());
        // «Solution» — не Solana.
        assert_eq!(Asset::known("solution"), None);
    }

    #[test]
    fn todays_candle_is_a_price_but_not_history() {
        let d = DAY_MS;
        let page = json!([[0, "1", "1", "1", "10.5", "0", d - 1], [d, "1", "1", "1", "11.5", "0", 2 * d - 1]]);
        let mut series = Series::default();
        assert_eq!(klines(&page, d + 5, &mut series).unwrap(), (2, d));
        assert_eq!((series.days.len(), series.price), (1, 11.5));
        assert!(klines(&json!({"code": -1121}), 0, &mut series).is_err());
    }

    #[test]
    fn stock_chart_uses_adjusted_prices_and_skips_gaps() {
        let base = day("2026-12-21").and_hms_opt(14, 30, 0).unwrap().and_utc().timestamp();
        let page = |end: i64| json!({"chart": {"result": [{
            "meta": {"currency": "USD", "gmtoffset": -18000, "regularMarketPrice": 103.0, "currentTradingPeriod": {"regular": {"end": end}}},
            "timestamp": [base, base + 86400, base + 2 * 86400],
            "events": {"splits": {"1": {"date": base, "numerator": 10.0, "denominator": 1.0}}},
            "indicators": {"quote": [{"close": [100.0, null, 103.0]}], "adjclose": [{"adjclose": [99.0, null, 103.0]}]}
        }], "error": null}});
        let now = base + 2 * 86400 + 60;
        let trading = chart(&page(now + 3600), now).unwrap();
        assert_eq!(trading.days, [(day("2026-12-21"), 99.0)]);
        assert_eq!((trading.price, trading.splits[0].1), (103.0, 10.0));
        assert_eq!(chart(&page(now - 1), now).unwrap().days.len(), 2);
        assert!(chart(&json!({"chart": {"result": null}}), now).is_err());
    }

    #[test]
    fn national_bank_rates_skip_weekends() {
        let row = |d: &str, rate: f64| json!({"exchangedate": d, "rate": rate, "units": 1, "rate_per_unit": rate});
        let series = rates(&json!([row("21.12.2026", 42.2), row("20.12.2026", 42.0), row("18.12.2026", 42.0)])).unwrap();
        assert_eq!(series.days, [(day("2026-12-18"), 42.0), (day("2026-12-21"), 42.2)]);
        assert_eq!((series.price, series.around_clock(), series.bars(7)), (42.2, false, 5));
    }
}
