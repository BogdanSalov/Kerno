//! Прогнози цін і навчальна торгівля для агента.
//!
//! Числа рахує сервер ([`forecast`]) за відкритими котируваннями ([`quotes`]); мовна модель лише
//! пояснює їх і шукає новини. Кожен прогноз іде разом із перевіркою на історії та простим орієнтиром,
//! записується й згодом звіряється з тим, що сталося. Торгівля лише навчальна ([`paper`]).

pub mod forecast;
pub mod paper;
pub mod quotes;

use std::path::Path;
use std::sync::LazyLock;

use anyhow::{bail, ensure, Context, Result};
use chrono::{DateTime, Duration, Local, NaiveDate};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::agent::{docs, when};
use crate::web::WebClient;
use forecast::Forecast;
use paper::Portfolio;
use quotes::{Asset, Series, Source};

pub const TOOLS: &[&str] = &["market_forecast", "paper_trade", "paper_portfolio"];

const DEFAULT_DAYS: usize = 7;
const MAX_DAYS: usize = 60;
const MAX_RECORDS: usize = 1000;

/// Де агент користувача бере й зберігає ринкові дані.
pub struct Desk<'a> {
    pub web: Option<&'a WebClient>,
    pub library: docs::Library<'a>,
    /// Тека користувача: збережені ціни, прогнози й навчальний портфель.
    pub dir: &'a Path,
    pub now: DateTime<Local>,
}

/// Зроблений прогноз. Ціни записані відносно дня прогнозу, бо джерело згодом перераховує історію
/// через дивіденди й дроблення.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Record {
    asset: Asset,
    /// Останній завершений день, відомий на час прогнозу.
    day: NaiveDate,
    bars: usize,
    low: f64,
    high: f64,
    up: bool,
}

struct Outcome {
    inside: bool,
    guessed: bool,
}

impl Record {
    fn outcome(&self, series: &Series) -> Option<Outcome> {
        let start = series.days.iter().position(|d| d.0 == self.day)?;
        let change = series.days.get(start + self.bars)?.1 / series.days[start].1;
        Some(Outcome { inside: (self.low..=self.high).contains(&change), guessed: (change > 1.0) == self.up })
    }
}

pub fn run(desk: &Desk, tool: &str, args: &Value) -> Result<String> {
    match tool {
        "market_forecast" => desk.forecast(asset_arg(args)?, amount_arg(args, "days")?),
        "paper_trade" => desk.trade(asset_arg(args)?, args["side"].as_str().unwrap_or_default(), amount_arg(args, "usd")?),
        "paper_portfolio" => desk.portfolio(),
        _ => bail!("невідомий інструмент {tool}"),
    }
}

fn asset_arg(args: &Value) -> Result<Asset> {
    Asset::parse(args["asset"].as_str().context("потрібен рядковий аргумент \"asset\"")?)
}

fn amount_arg(args: &Value, name: &str) -> Result<Option<f64>> {
    match &args[name] {
        Value::Null => Ok(None),
        value => value.as_f64().or_else(|| value.as_str()?.trim().parse().ok()).map(Some).with_context(|| format!("\"{name}\" має бути числом")),
    }
}

impl Desk<'_> {
    fn load(&self, asset: &Asset) -> Result<Series> {
        quotes::load(asset, self.web, self.library, &self.dir.join("quotes"))
    }

    fn forecast(&self, asset: Asset, days: Option<f64>) -> Result<String> {
        let days = days.map_or(DEFAULT_DAYS, |d| d.round().max(0.0) as usize);
        ensure!((1..=MAX_DAYS).contains(&days), "прогноз можливий на 1–{MAX_DAYS} днів");
        let series = self.load(&asset)?;
        let bars = series.bars(days);
        let closes: Vec<f64> = series.days.iter().map(|d| d.1).collect();
        let result = forecast::forecast(&closes, bars, asset.cost())?;
        let day = series.days[series.days.len() - 1].0;

        let path = self.dir.join("forecasts.json");
        let mut records: Vec<Record> = crate::storage::load_json(&path).unwrap_or_default();
        let past = tally(records.iter().filter(|r| r.asset == asset).filter_map(|r| r.outcome(&series)));
        if !records.iter().any(|r| r.asset == asset && r.day == day && r.bars == bars) {
            records.push(Record { asset: asset.clone(), day, bars, low: result.low, high: result.high, up: result.expected > 0.0 });
            let extra = records.len().saturating_sub(MAX_RECORDS);
            records.drain(..extra);
            crate::storage::save_json(&path, &records)?;
        }
        Ok(report(&asset, &series, days, &result, past))
    }

    fn trade(&self, asset: Asset, side: &str, usd: Option<f64>) -> Result<String> {
        ensure!(asset.source != Source::File, "для навчальної угоди потрібен актив із поточною ціною, а не файл");
        let series = self.load(&asset)?;
        ensure!(!series.stale, "{} не відповідає, тож поточна ціна невідома. Угоду не записано", asset.origin());
        ensure!(
            matches!(series.currency.as_str(), "USD" | "USDT"),
            "навчальний портфель ведеться в доларах, а ціна цього активу в іншій валюті ({})", series.currency
        );
        let path = self.dir.join("portfolio.json");
        let mut portfolio = Portfolio::load(&path);
        let trade = match side {
            "buy" => portfolio.buy(&asset, &series, usd.context("скажіть, на скільки доларів купити")?, self.now)?,
            "sell" => portfolio.sell(&asset, &series, usd, self.now)?,
            _ => bail!("\"side\" має бути \"buy\" або \"sell\""),
        };
        portfolio.save(&path)?;
        Ok(format!(
            "Навчальна угода, без справжніх грошей. {}: {} на {} $ за ціною {} $, комісія {} $. Вільних віртуальних грошей: {} $.",
            if trade.amount > 0.0 { "Куплено" } else { "Продано" },
            asset.name, money(trade.amount.abs() * trade.price), price(trade.price), money(trade.fee), money(portfolio.cash()),
        ))
    }

    fn portfolio(&self) -> Result<String> {
        let portfolio = Portfolio::load(&self.dir.join("portfolio.json"));
        let mut out = String::from("Навчальний портфель, без справжніх грошей.\n");
        match portfolio.trades.first() {
            None => out.push_str(&format!("Угод ще не було. На рахунку {} віртуальних доларів.\n", money(paper::START))),
            Some(first) => {
                let mut total = portfolio.cash();
                out.push_str(&format!("- Вільні гроші: {} $\n", money(total)));
                for asset in portfolio.assets() {
                    let series = self.load(&asset)?;
                    let value = portfolio.held(&asset, &series.splits) * series.price;
                    total += value;
                    out.push_str(&format!("- {}: {} $ за ціною {} ${}\n", asset.name, money(value), price(series.price), if series.stale { " (давня ціна, джерело не відповідає)" } else { "" }));
                }
                out.push_str(&format!("Разом {} $, результат {} після {} угод.\n", money(total), percent(total / paper::START - 1.0), portfolio.trades.len()));
                out.push_str(&self.benchmark(first.at.date_naive()));
            }
        }
        let records: Vec<Record> = crate::storage::load_json(&self.dir.join("forecasts.json")).unwrap_or_default();
        let mut loaded: Vec<(Asset, Option<Series>)> = Vec::new();
        let mut outcomes = Vec::new();
        for record in &records {
            if !loaded.iter().any(|(asset, _)| *asset == record.asset) {
                loaded.push((record.asset.clone(), self.load(&record.asset).ok()));
            }
            let series = loaded.iter().find(|(asset, _)| *asset == record.asset).and_then(|(_, series)| series.as_ref());
            outcomes.extend(series.and_then(|s| record.outcome(s)));
        }
        let past = tally(outcomes.into_iter());
        out.push_str(&match past {
            _ if records.is_empty() => "Прогнозів ще не було.".into(),
            Tally { total: 0, .. } => format!("Зроблено прогнозів: {}. Термін жодного з них ще не настав.", records.len()),
            past => format!("Прогнози, термін яких настав: {}", past.line()),
        });
        Ok(out)
    }

    /// Що дало б просте рішення: у день першої угоди вкласти все в індекс S&P 500.
    fn benchmark(&self, since: NaiveDate) -> String {
        let index = Asset::known("s&p").and_then(|asset| self.load(&asset).ok());
        // Ціна на кінець попереднього дня: ціна дня купівлі могла бути ще невідома.
        let start = index.as_ref().and_then(|s| s.days.iter().rev().find(|d| d.0 < since));
        match (&index, start) {
            (Some(series), Some((_, start))) => format!("Для порівняння: індекс S&P 500 за цей час змінився на {}.\n", percent(series.price / start - 1.0)),
            _ => "Порівняти з індексом S&P 500 не вдалося: немає його ціни.\n".into(),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Tally {
    total: usize,
    inside: usize,
    guessed: usize,
}

impl Tally {
    fn line(self) -> String {
        format!("{}, ціна була в діапазоні в {}, напрям вгадано в {}.", self.total, self.inside, self.guessed)
    }
}

fn tally(outcomes: impl Iterator<Item = Outcome>) -> Tally {
    outcomes.fold(Tally::default(), |t, o| Tally {
        total: t.total + 1, inside: t.inside + usize::from(o.inside), guessed: t.guessed + usize::from(o.guessed),
    })
}

fn report(asset: &Asset, series: &Series, days: usize, result: &Forecast, past: Tally) -> String {
    let check = &result.check;
    let (day, last) = series.days[series.days.len() - 1];
    let date = |d: NaiveDate| d.format("%d.%m.%Y").to_string();
    let unit = if series.currency.is_empty() { String::new() } else { format!(" {}", series.currency) };
    let mut out = format!("{} ({}): {}{unit} на кінець дня {}.", asset.name, asset.origin(), price(last), date(day));
    if series.price != last && !series.stale {
        out.push_str(&format!(" Зараз {}{unit}.", price(series.price)));
    }
    if series.stale {
        out.push_str(" Джерело зараз не відповідає, тож це давніші збережені ціни.");
    }
    out.push_str(&format!(
        "\n\nПрогноз приблизно до {} ({}):\n- Діапазон: від {} до {}{unit}. На історії такий діапазон справджувався у {} випадків.\n",
        date(day + Duration::days(days as i64)), day_count(days), price(last * result.low), price(last * result.high),
        share(check.inside, check.ranged),
    ));
    let lean = if result.expected > 0.0 { "зростання" } else { "падіння" };
    out.push_str(&if check.edge {
        format!("- Напрям: модель очікує {lean} ({}). На історії вона вгадувала напрям частіше за простий орієнтир, але це не гарантує того самого надалі.\n", percent(result.expected))
    } else {
        format!("- Напрям: надійного прогнозу немає. Модель схиляється до «{lean}», але на історії її перевагу над простим орієнтиром не доведено, тож спиратися на це не варто.\n")
    });
    out.push_str(&format!(
        "\nПеревірка на історії з {} (модель щоразу бачила лише попередні дні):\n\
         - Напрям вгадано у {} з {} випадків. Якби завжди називати той самий напрям: {}.\n\
         - Торгівля за моделлю: {}, найбільша просадка {}, угод {}.\n\
         - Просто купити й тримати: {}, найбільша просадка {}.\n\
         Комісію враховано: {}% за угоду.\n",
        date(series.days[check.from].0), share(check.hits, check.cases), check.cases, percent_plain(check.constant_rate()),
        percent(check.model.profit), percent_plain(check.model.drawdown), check.model.trades,
        percent(check.hold.profit), percent_plain(check.hold.drawdown), decimal(asset.cost() * 100.0, 2),
    ));
    if past.total > 0 {
        out.push_str(&format!("\nПопередні прогнози цього активу, термін яких настав: {}\n", past.line()));
    }
    out.push_str("\nЦе розрахунок за минулими цінами, а не фінансова порада. Новин він не враховує.");
    out
}

fn day_count(n: usize) -> String {
    let word = match (n % 10, n % 100) {
        (_, 11..=14) => "днів",
        (1, _) => "день",
        (2..=4, _) => "дні",
        _ => "днів",
    };
    format!("{n} {word}")
}

/// Число українською: «87 500,25».
fn decimal(value: f64, digits: usize) -> String {
    let text = format!("{:.digits$}", value.abs());
    let (whole, rest) = text.split_once('.').unwrap_or((&text, ""));
    let mut out = String::new();
    if value < 0.0 && text.contains(|c: char| c.is_ascii_digit() && c != '0') {
        out.push('−');
    }
    for (i, c) in whole.chars().enumerate() {
        if i > 0 && (whole.len() - i) % 3 == 0 {
            out.push('\u{a0}');
        }
        out.push(c);
    }
    if !rest.is_empty() {
        out.push(',');
        out.push_str(rest);
    }
    out
}

fn money(value: f64) -> String {
    decimal(value, 2)
}

fn price(value: f64) -> String {
    decimal(value, if value >= 100.0 { 2 } else if value >= 1.0 { 4 } else { 8 })
}

fn percent_plain(part: f64) -> String {
    format!("{}%", decimal(part * 100.0, if part.abs() < 0.1 { 1 } else { 0 }))
}

fn percent(part: f64) -> String {
    format!("{}{}", if part > 0.0 { "+" } else { "" }, percent_plain(part))
}

fn share(part: usize, all: usize) -> String {
    if all == 0 { "0%".into() } else { format!("{:.0}%", 100.0 * part as f64 / all as f64) }
}

// ---------------------------------------------------------------- прохання людини

static SUM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:на\s+)?(?:\$\s*(\d[\d \u{a0}]*(?:[.,]\d+)?)|(\d[\d \u{a0}]*(?:[.,]\d+)?)\s*(?:\$|долар\p{L}*|usdt?\b))").expect("вираз перевірено тестами")
});
static DAYS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)(\d{1,3})\s*(день|дні|днів|доб\p{L}*|тиж\p{L}*|місяц\p{L}*|days?|weeks?)").expect("вираз перевірено тестами"));

const FORECAST: &[&str] = &["прогноз", "спрогноз", "передбач", "зросте", "виросте", "впаде", "подорожчає", "подешевшає", "forecast", "predict"];
/// Рішення про гроші: без перевіреного прогнозу модель тут відповідала б навмання.
const ADVICE: &[&str] = &["купити", "купувати", "продати", "продавати", "інвестувати", "вкласти", "торгувати"];
/// Для пояснень і новин потрібна мовна модель.
const EXPLAIN: &[&str] = &[
    "чому", "поясни", "новин", "причин", "порівняй", "варто", "що", "як", "стратег", "напиши", "файл", "збережи", "why", "news", "explain", "compare",
];

struct Request {
    words: Vec<String>,
    assets: Vec<Asset>,
}

impl Request {
    fn new(task: &str, documents: &[String]) -> Self {
        // Сума в доларах — це не актив «долар».
        let text = SUM.replace_all(task, " ");
        let words: Vec<String> = text.split_whitespace().map(when::normalize).filter(|w| !w.is_empty()).collect();
        let mut assets: Vec<Asset> = docs::mentioned(documents, task).iter().filter(|d| docs::is_table(d)).filter_map(|d| Asset::parse(d).ok()).collect();
        if assets.is_empty() {
            assets = words.iter().filter_map(|w| Asset::known(w)).collect();
        }
        // Незнайоме позначення береться лише поруч зі словом «акції»: інакше це може бути будь-яка абревіатура.
        if assets.is_empty() && words.iter().any(|w| w.starts_with("акці")) {
            assets = text.split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| (1..=5).contains(&w.len()) && w.chars().all(|c| c.is_ascii_uppercase()))
                .filter_map(|w| Asset::parse(w).ok()).collect();
        }
        assets.dedup();
        Request { words, assets }
    }

    fn has(&self, starts: &[&str]) -> bool {
        self.words.iter().any(|w| starts.iter().any(|s| w.starts_with(s)))
    }
}

fn days(task: &str) -> usize {
    if let Some(found) = DAYS.captures(task) {
        let unit = found[2].to_lowercase();
        let count: usize = found[1].parse().unwrap_or(DEFAULT_DAYS);
        return count * if unit.starts_with("тиж") || unit.starts_with("week") { 7 } else if unit.starts_with("міс") { 30 } else { 1 };
    }
    let words: Vec<String> = task.split_whitespace().map(when::normalize).collect();
    let has = |start: &str| words.iter().any(|w| w.starts_with(start));
    if has("завтра") || has("tomorrow") { 1 } else if has("післязавтра") { 2 } else if has("місяц") || has("month") { 30 } else { DEFAULT_DAYS }
}

/// Чи стосується завдання прогнозу ціни або навчального портфеля.
pub fn concerns(task: &str, documents: &[String]) -> bool {
    let request = Request::new(task, documents);
    portfolio(&request) || (!request.assets.is_empty() && request.has(FORECAST))
        || (request.assets.iter().any(|a| a.source != Source::File) && request.has(ADVICE))
        || trade(task, &request).is_some()
}

fn portfolio(request: &Request) -> bool {
    let own = request.has(&["мій", "мого", "моєму", "навчальн", "віртуальн"]);
    let results = request.has(&["збул", "справд"]) && request.has(&["прогноз"]);
    request.words.len() <= 8 && ((request.has(&["портфел"]) && own) || results)
}

/// «Купи біткоїн на 500 доларів», «продай усі акції Apple».
fn trade(task: &str, request: &Request) -> Option<Value> {
    let side = match request.words.first()?.as_str() {
        "купи" => "buy",
        "продай" => "sell",
        _ => return None,
    };
    let [asset] = &request.assets[..] else { return None };
    if asset.source == Source::File {
        return None;
    }
    let mut args = json!({"asset": asset.symbol, "side": side});
    match SUM.captures(task) {
        Some(sum) => {
            let digits: String = sum.get(1).or(sum.get(2))?.as_str().chars().filter(|c| !c.is_whitespace()).collect();
            args["usd"] = json!(digits.replace(',', ".").parse::<f64>().ok()?);
        }
        // Без суми зрозумілий лише продаж усього; «продай 2 акції» уточнить модель.
        None if side == "sell" && !task.contains(|c: char| c.is_ascii_digit()) => {}
        None => return None,
    }
    Some(args)
}

/// Інструмент, якого вистачає для відповіді без мовної моделі. `continued` — розмова вже про прогнози,
/// тож у короткому «А ефір?» слово «прогноз» не потрібне.
pub fn direct(task: &str, documents: &[String], continued: bool) -> Option<(&'static str, Value)> {
    let request = Request::new(task, documents);
    if task.contains('\n') || request.words.len() > 15 {
        return None;
    }
    if portfolio(&request) {
        return Some(("paper_portfolio", json!({})));
    }
    if let Some(args) = trade(task, &request) {
        return Some(("paper_trade", args));
    }
    let explain = request.words.iter().any(|w| EXPLAIN.iter().any(|e| if e.chars().count() <= 3 { w == e } else { w.starts_with(e) }));
    let named = request.has(FORECAST) || (continued && request.words.len() <= 4);
    if !named || request.has(ADVICE) || explain {
        return None;
    }
    first_step(task, documents)
}

/// Прогноз, з якого варто почати роботу над завданням, якщо в ньому названо рівно один актив.
pub fn first_step(task: &str, documents: &[String]) -> Option<(&'static str, Value)> {
    let request = Request::new(task, documents);
    let [asset] = &request.assets[..] else { return None };
    Some(("market_forecast", json!({"asset": asset.symbol, "days": days(task).clamp(1, MAX_DAYS)})))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_requests_need_no_model() {
        let documents = ["ціни.csv".to_owned(), "договір.pdf".to_owned()];
        for (task, tool, args) in [
            ("Прогноз біткоїна на тиждень", "market_forecast", json!({"asset": "BTCUSDT", "days": 7})),
            ("Зроби прогноз курсу долара на місяць", "market_forecast", json!({"asset": "usd", "days": 30})),
            ("Чи виросте золото завтра?", "market_forecast", json!({"asset": "GC=F", "days": 1})),
            ("Спрогнозуй S&P 500 на 10 днів", "market_forecast", json!({"asset": "^GSPC", "days": 10})),
            ("прогноз акцій IBM на 2 тижні", "market_forecast", json!({"asset": "IBM", "days": 14})),
            ("Зроби прогноз за ціни.csv", "market_forecast", json!({"asset": "ціни.csv", "days": 7})),
            ("Купи біткоїн на 500 доларів", "paper_trade", json!({"asset": "BTCUSDT", "side": "buy", "usd": 500.0})),
            ("купи Apple на $1 500,50", "paper_trade", json!({"asset": "AAPL", "side": "buy", "usd": 1500.5})),
            ("Продай усі акції Apple", "paper_trade", json!({"asset": "AAPL", "side": "sell"})),
            ("Покажи мій портфель", "paper_portfolio", json!({})),
            ("Чи справдилися твої прогнози?", "paper_portfolio", json!({})),
        ] {
            assert_eq!(direct(task, &documents, false), Some((tool, args)), "{task}");
            assert!(concerns(task, &documents), "{task}");
        }
    }

    #[test]
    fn explanations_and_advice_go_to_the_model_with_a_forecast() {
        for task in ["Чому падає біткоїн і який прогноз?", "Чи варто зараз купувати ефір?", "Порівняй прогноз золота й срібла"] {
            assert_eq!(direct(task, &[], false), None, "{task}");
            assert!(concerns(task, &[]), "{task}");
        }
        assert_eq!(direct("А ефір?", &[], false), None);
        assert_eq!(direct("А ефір?", &[], true), Some(("market_forecast", json!({"asset": "ETHUSDT", "days": 7}))));
        assert_eq!(first_step("Чи варто зараз купувати ефір?", &[]).unwrap().1["asset"], "ETHUSDT");
        assert_eq!(first_step("Порівняй прогноз золота й срібла", &[]), None);
    }

    #[test]
    fn other_talk_is_left_alone() {
        for task in [
            "Прогноз погоди на завтра", "Купи хліб", "Що таке біткоїн?", "Який сьогодні курс долара?", "Напиши вірш про золото", "Як скласти портфоліо?",
            "Я заплатив 500 доларів, чи зросте ціна оренди?", "Нагадай купити хліб",
        ] {
            assert!(!concerns(task, &[]), "{task}");
            assert_eq!(direct(task, &[], false), None, "{task}");
        }
    }

    #[test]
    fn numbers_are_written_in_ukrainian() {
        assert_eq!(decimal(1234567.891, 2), "1\u{a0}234\u{a0}567,89");
        assert_eq!((percent(-0.123), percent(0.05), percent(0.0)), ("−12%".into(), "+5,0%".into(), "0,0%".into()));
        assert_eq!((day_count(1), day_count(3), day_count(12), day_count(21)), ("1 день".into(), "3 дні".into(), "12 днів".into(), "21 день".into()));
    }

    /// Файл із цінами проходить увесь шлях без інтернету, а прогноз згодом звіряється з новими цінами.
    #[test]
    fn a_forecast_from_a_file_is_scored_later() {
        let dir = tempfile::tempdir().unwrap();
        let uploads = dir.path().join("docs");
        std::fs::create_dir_all(&uploads).unwrap();
        let start: NaiveDate = "2020-01-01".parse().unwrap();
        let write = |days: usize| {
            let rows: String = (0..days).map(|i| format!("{},{:.4}\n", start + Duration::days(i as i64), 100.0 + 10.0 * (i as f64 * 0.7).sin() + (i % 7) as f64)).collect();
            std::fs::write(uploads.join("ціни.csv"), format!("Date,Close\n{rows}")).unwrap();
        };
        let state = dir.path().join("market");
        let desk = Desk { web: None, library: docs::Library { uploads: &uploads, project: None }, dir: &state, now: Local::now() };
        write(1000);
        let text = run(&desk, "market_forecast", &json!({"asset": "ціни.csv", "days": 7})).unwrap();
        assert!(text.contains("Діапазон: від") && text.contains("купити й тримати") && !text.contains("Попередні прогнози"), "{text}");
        assert!(text.chars().count() < crate::agent::tools::MAX_OBSERVATION, "{text}");
        assert!(run(&desk, "paper_portfolio", &json!({})).unwrap().contains("ще не настав"));
        write(1010);
        let text = run(&desk, "market_forecast", &json!({"asset": "ціни.csv", "days": "7"})).unwrap();
        assert!(text.contains("термін яких настав: 1, "), "{text}");
        assert!(run(&desk, "paper_trade", &json!({"asset": "ціни.csv", "side": "buy", "usd": 5})).is_err());
        // Без інтернету й збережених цін прогнозу немає, а не вигаданий.
        let error = run(&desk, "market_forecast", &json!({"asset": "BTC"})).unwrap_err();
        assert!(format!("{error:#}").contains("потрібен інтернет"), "{error:#}");
    }

    #[test]
    fn practice_trades_use_cached_prices() {
        let dir = tempfile::tempdir().unwrap();
        let desk = Desk { web: None, library: docs::Library { uploads: dir.path(), project: None }, dir: dir.path(), now: Local::now() };
        let save = |file: &str, price: f64, fetched: i64| {
            let days = vec![(Local::now().date_naive() - Duration::days(1), price)];
            crate::storage::save_json(&dir.path().join("quotes").join(file), &Series { days, price, currency: "USD".into(), fetched, ..Default::default() }).unwrap();
        };
        let now = Local::now().timestamp();
        save("Yahoo-AAPL.json", 200.0, now);
        save("Yahoo-_GSPC.json", 7000.0, now);
        let bought = run(&desk, "paper_trade", &json!({"asset": "AAPL", "side": "buy", "usd": 1001})).unwrap();
        assert!(bought.contains("без справжніх грошей") && bought.contains("8\u{a0}999,00 $"), "{bought}");
        save("Yahoo-AAPL.json", 300.0, now);
        let text = run(&desk, "paper_portfolio", &json!({})).unwrap();
        assert!(text.contains("Apple: 1\u{a0}500,00 $") && text.contains("+5,0%") && text.contains("S&P 500 за цей час змінився на 0,0%"), "{text}");
        // За давньою ціною угод немає.
        save("Yahoo-AAPL.json", 300.0, now - 86400);
        assert!(run(&desk, "paper_trade", &json!({"asset": "AAPL", "side": "sell"})).is_err());
    }
}
