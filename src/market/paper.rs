//! Навчальний портфель: віртуальні 10 000 доларів і угоди за справжніми цінами. До біржі чи брокера
//! цей код не звертається, тож жодна угода не може стати справжньою.

use std::path::Path;

use anyhow::{ensure, Result};
use chrono::{DateTime, Local, NaiveDate};
use serde::{Deserialize, Serialize};

use super::quotes::{Asset, Series};

pub const START: f64 = 10_000.0;
const MAX_TRADES: usize = 5000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trade {
    pub asset: Asset,
    pub at: DateTime<Local>,
    /// Скільки одиниць куплено; у продажу від'ємне.
    pub amount: f64,
    pub price: f64,
    pub fee: f64,
}

/// Зберігаються лише угоди: гроші й залишки щоразу рахуються з них.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Portfolio {
    pub trades: Vec<Trade>,
}

impl Portfolio {
    pub fn load(path: &Path) -> Self {
        crate::storage::load_json(path).unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        crate::storage::save_json(path, self)
    }

    pub fn cash(&self) -> f64 {
        START - self.trades.iter().map(|t| t.amount * t.price + t.fee).sum::<f64>()
    }

    /// Активи, які досі є в портфелі, у порядку першої купівлі.
    pub fn assets(&self) -> Vec<Asset> {
        let mut out: Vec<Asset> = Vec::new();
        for trade in &self.trades {
            if !out.contains(&trade.asset) {
                out.push(trade.asset.clone());
            }
        }
        out.retain(|asset| self.held(asset, &[]) > 0.0);
        out
    }

    /// Залишок активу. Після дроблення акцій їх стає більше в стільки ж разів, у скільки впала ціна.
    pub fn held(&self, asset: &Asset, splits: &[(NaiveDate, f64)]) -> f64 {
        let (mut amount, mut bought) = (0.0, 0.0f64);
        for trade in self.trades.iter().filter(|t| t.asset == *asset) {
            let day = trade.at.date_naive();
            let factor: f64 = splits.iter().filter(|(date, _)| *date > day).map(|(_, times)| times).product();
            amount += trade.amount * factor;
            bought = bought.max(trade.amount.abs() * factor);
        }
        // Залишок від заокруглення — це нуль.
        if amount.abs() < bought * 1e-9 { 0.0 } else { amount }
    }

    /// Купівля на `usd` доларів разом із комісією.
    pub fn buy(&mut self, asset: &Asset, series: &Series, usd: f64, now: DateTime<Local>) -> Result<Trade> {
        ensure!(usd.is_finite() && usd >= 1.0, "сума має бути від 1 долара");
        ensure!(usd <= self.cash() + 1e-6, "у навчальному портфелі лише {:.2} віртуальних доларів", self.cash());
        let spent = usd / (1.0 + asset.cost());
        self.add(Trade { asset: asset.clone(), at: now, amount: spent / series.price, price: series.price, fee: usd - spent })
    }

    /// Продаж на `usd` доларів, а без суми — усього залишку.
    pub fn sell(&mut self, asset: &Asset, series: &Series, usd: Option<f64>, now: DateTime<Local>) -> Result<Trade> {
        let held = self.held(asset, &series.splits);
        ensure!(held > 0.0, "у навчальному портфелі немає активу «{}»", asset.name);
        let amount = match usd {
            Some(usd) => {
                ensure!(usd.is_finite() && usd > 0.0, "сума має бути додатною");
                let amount = usd / series.price;
                ensure!(amount <= held * (1.0 + 1e-6), "активу «{}» є лише на {:.2} долара", asset.name, held * series.price);
                amount.min(held)
            }
            None => held,
        };
        self.add(Trade { asset: asset.clone(), at: now, amount: -amount, price: series.price, fee: amount * series.price * asset.cost() })
    }

    fn add(&mut self, trade: Trade) -> Result<Trade> {
        ensure!(self.trades.len() < MAX_TRADES, "забагато навчальних угод ({MAX_TRADES})");
        self.trades.push(trade.clone());
        Ok(trade)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(price: f64, splits: Vec<(NaiveDate, f64)>) -> Series {
        Series { price, splits, ..Default::default() }
    }

    #[test]
    fn trades_cost_a_fee_and_cannot_exceed_the_money() {
        let asset = Asset::parse("AAPL").unwrap();
        let mut portfolio = Portfolio::default();
        assert!(portfolio.sell(&asset, &series(100.0, vec![]), None, Local::now()).is_err());
        assert!(portfolio.buy(&asset, &series(100.0, vec![]), START + 1.0, Local::now()).is_err());
        assert!(portfolio.buy(&asset, &series(100.0, vec![]), f64::NAN, Local::now()).is_err());
        portfolio.buy(&asset, &series(100.0, vec![]), 1001.0, Local::now()).unwrap();
        assert!((portfolio.held(&asset, &[]) - 10.0).abs() < 1e-9);
        assert!((portfolio.cash() - (START - 1001.0)).abs() < 1e-9);
        assert!(portfolio.sell(&asset, &series(100.0, vec![]), Some(1500.0), Local::now()).is_err());
        portfolio.sell(&asset, &series(110.0, vec![]), Some(550.0), Local::now()).unwrap();
        portfolio.sell(&asset, &series(110.0, vec![]), None, Local::now()).unwrap();
        assert!(portfolio.assets().is_empty());
        assert!((portfolio.cash() - (START - 1001.0 + 1100.0 * 0.999)).abs() < 1e-6);
    }

    #[test]
    fn a_stock_split_keeps_the_value() {
        let asset = Asset::parse("NVDA").unwrap();
        let mut portfolio = Portfolio::default();
        portfolio.buy(&asset, &series(1000.0, vec![]), 1001.0, Local::now()).unwrap();
        let after = series(100.0, vec![(Local::now().date_naive() + chrono::Duration::days(3), 10.0)]);
        assert!((portfolio.held(&asset, &after.splits) * after.price - 1000.0).abs() < 1e-6);
        // Дроблення до купівлі залишку не змінює.
        let before = [(Local::now().date_naive() - chrono::Duration::days(3), 10.0)];
        assert!((portfolio.held(&asset, &before) - 1.0).abs() < 1e-9);
    }
}
