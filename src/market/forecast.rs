//! Прогноз і його перевірка на історії. Рахує сервер: мовна модель чисел не вигадує.
//!
//! Модель — гребенева регресія на кількох ознаках імпульсу й мінливості. Вона навчається за частки
//! секунди на історії самого активу. Налаштувань, які добиралися б за результатом перевірки, немає:
//! інакше перевірка хвалила б випадковий збіг.
//!
//! Перевірка йде вперед у часі: у кожен день модель знає лише приклади, результат яких до цього дня
//! вже відомий. Угода виконується на день пізніше за рішення, з комісією.

use anyhow::{ensure, Result};

/// Скільки днів історії потрібно першому набору ознак.
const LOOKBACK: usize = 60;
/// Прикладів до першого прогнозу.
const MIN_TRAIN: usize = 250;
/// Прогнозів, без яких перевірка нічого не доводить.
const MIN_CHECKED: usize = 100;
/// Сила регуляризації 1/τ²: заздалегідь вважаємо, що ознака пояснює щонайбільше близько 5% руху.
const PENALTY: f64 = 400.0;
/// Частка випадків, яку має накривати діапазон.
const BAND: f64 = 0.8;
/// За скількома останніми помилками рахується ширина діапазону.
const BAND_WINDOW: usize = 500;
/// Поріг z для висновку «краще за орієнтир» (однобічна ймовірність випадкового збігу близько 1%).
const SURE: f64 = 2.33;
/// Найменша денна мінливість: курс, який певний час тримали незмінним, дає нуль.
const MIN_VOL: f64 = 1e-4;
const FEATURES: usize = 6;

type Row = [f64; FEATURES];

#[derive(Clone, Debug)]
pub struct Forecast {
    /// Межі діапазону відносно останньої ціни: 0.95 — на 5% нижче.
    pub low: f64,
    pub high: f64,
    /// Очікувана моделлю зміна, частка від ціни.
    pub expected: f64,
    pub check: Check,
}

/// Результат перевірки на історії.
#[derive(Clone, Debug)]
pub struct Check {
    /// Номер дня, з якого почалася перевірка.
    pub from: usize,
    /// Прогнози, що не перекриваються в часі: лише їх можна вважати окремими випадками.
    pub cases: usize,
    pub hits: usize,
    /// Скільки разів ціна зросла.
    pub ups: usize,
    /// Випадки, коли ціна опинилась у діапазоні, з усіх `ranged`.
    pub inside: usize,
    pub ranged: usize,
    /// Модель вгадувала напрям краще за сталу відповідь, і це навряд чи випадковість.
    pub edge: bool,
    pub model: Run,
    pub hold: Run,
}

/// Гроші за час перевірки, частки від початкової суми.
#[derive(Clone, Copy, Debug, Default)]
pub struct Run {
    pub profit: f64,
    pub drawdown: f64,
    pub trades: usize,
}

impl Check {
    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / self.cases.max(1) as f64
    }

    /// Частка вгадувань, якби щоразу називати той самий, частіший напрям.
    pub fn constant_rate(&self) -> f64 {
        self.ups.max(self.cases - self.ups) as f64 / self.cases.max(1) as f64
    }
}

struct History {
    logs: Vec<f64>,
    /// Денна мінливість (EWMA) за даними до цього дня включно.
    vol: Vec<f64>,
}

impl History {
    fn new(closes: &[f64]) -> Self {
        let logs: Vec<f64> = closes.iter().map(|c| c.ln()).collect();
        let mut vol = vec![MIN_VOL; logs.len()];
        let mut var = 0.0;
        for i in 1..logs.len() {
            let r = logs[i] - logs[i - 1];
            // Спершу звичайне середнє, далі експоненційне: перші дні не тягнуть оцінку до нуля.
            let weight = (1.0 / i as f64).max(0.06);
            var += weight * (r * r - var);
            vol[i] = var.sqrt().max(MIN_VOL);
        }
        History { logs, vol }
    }

    /// Чого варто очікувати від руху за `days` днів, починаючи з дня `i`.
    fn scale(&self, i: usize, days: usize) -> f64 {
        self.vol[i] * (days as f64).sqrt()
    }

    fn change(&self, i: usize, days: usize) -> f64 {
        self.logs[i + days] - self.logs[i]
    }

    fn features(&self, i: usize) -> Row {
        let momentum = |days: usize| (self.change(i - days, days) / self.scale(i, days)).clamp(-4.0, 4.0);
        let calm = self.vol[i + 1 - LOOKBACK..=i].iter().sum::<f64>() / LOOKBACK as f64;
        [1.0, momentum(1), momentum(5), momentum(20), momentum(LOOKBACK), (self.vol[i] / calm).ln().clamp(-2.0, 2.0)]
    }
}

/// Регресія, яка поповнюється по одному прикладу.
struct Ridge {
    xx: [[f64; FEATURES]; FEATURES],
    xy: Row,
}

impl Ridge {
    /// Рухи за `horizon` днів перекриваються, тож сусідні приклади повторюють одне одного:
    /// регуляризація зростає в стільки ж разів.
    fn new(horizon: usize) -> Self {
        let mut xx = [[0.0; FEATURES]; FEATURES];
        for k in 0..FEATURES {
            xx[k][k] = PENALTY * horizon as f64;
        }
        Ridge { xx, xy: [0.0; FEATURES] }
    }

    fn add(&mut self, x: &Row, y: f64) {
        for a in 0..FEATURES {
            for b in 0..FEATURES {
                self.xx[a][b] += x[a] * x[b];
            }
            self.xy[a] += x[a] * y;
        }
    }

    /// Розв'язок методом Гауса. Матриця додатно визначена, тож вибір головного елемента не потрібен.
    fn weights(&self) -> Row {
        let (mut a, mut b) = (self.xx, self.xy);
        for k in 0..FEATURES {
            for row in k + 1..FEATURES {
                let f = a[row][k] / a[k][k];
                for col in k..FEATURES {
                    a[row][col] -= f * a[k][col];
                }
                b[row] -= f * b[k];
            }
        }
        for k in (0..FEATURES).rev() {
            for col in k + 1..FEATURES {
                b[k] -= a[k][col] * b[col];
            }
            b[k] /= a[k][k];
        }
        b
    }

    fn predict(&self, x: &Row) -> f64 {
        self.weights().iter().zip(x).map(|(w, x)| w * x).sum()
    }
}

/// Прогнози на кожен день від `from` до останнього, в одиницях мінливості. Прогноз дня `i` не залежить
/// від цін після `i`.
fn walk_forward(history: &History, horizon: usize) -> (usize, Vec<f64>) {
    let from = LOOKBACK + MIN_TRAIN + horizon;
    let mut ridge = Ridge::new(horizon);
    let mut out = Vec::new();
    for i in LOOKBACK + horizon..history.logs.len() {
        let known = i - horizon;
        let y = history.change(known, horizon) / history.scale(known, horizon);
        ridge.add(&history.features(known), y.clamp(-4.0, 4.0));
        if i >= from {
            out.push(ridge.predict(&history.features(i)));
        }
    }
    (from, out)
}

/// Ширина діапазону за помилками, які вже відомі в день `i`.
fn width(errors: &[f64], from: usize, i: usize, horizon: usize) -> Option<f64> {
    let known = (i + 1).checked_sub(from + horizon)?.min(errors.len());
    let mut recent = errors[known.saturating_sub(BAND_WINDOW)..known].to_vec();
    if recent.len() < MIN_CHECKED / 2 {
        return None;
    }
    recent.sort_by(f64::total_cmp);
    Some(recent[((recent.len() as f64 * BAND).ceil() as usize).min(recent.len()) - 1])
}

/// Прогноз на `horizon` торгових днів після останнього. `cost` — комісія й спред за одну угоду, частка.
pub fn forecast(closes: &[f64], horizon: usize, cost: f64) -> Result<Forecast> {
    ensure!((1..=60).contains(&horizon), "прогноз можливий на 1–60 торгових днів");
    ensure!(closes.iter().all(|c| c.is_finite() && *c > 0.0), "у цінах є нульові або від'ємні значення");
    let need = LOOKBACK + MIN_TRAIN + MIN_CHECKED + 2 * horizon;
    ensure!(closes.len() >= need, "замало історії: є {} днів, а для навчання й перевірки треба щонайменше {need}", closes.len());

    let history = History::new(closes);
    let last = closes.len() - 1;
    let (from, predictions) = walk_forward(&history, horizon);
    let actual: Vec<f64> = (from..=last - horizon).map(|i| history.change(i, horizon) / history.scale(i, horizon)).collect();

    let (mut cases, mut hits, mut ups) = (0, 0, 0);
    let (mut error, mut baseline) = (0.0, 0.0);
    for (y, p) in actual.iter().zip(&predictions).step_by(horizon) {
        error += (y - p).powi(2);
        baseline += y * y;
        if *y != 0.0 {
            cases += 1;
            ups += usize::from(*y > 0.0);
            hits += usize::from((*y > 0.0) == (*p > 0.0));
        }
    }
    let mut check = Check { from, cases, hits, ups, inside: 0, ranged: 0, edge: false, model: Run::default(), hold: Run::default() };
    let constant = check.constant_rate();
    let spread = (cases as f64 * constant * (1.0 - constant)).sqrt();
    check.edge = spread > 0.0 && (hits as f64 - cases as f64 * constant) / spread >= SURE && error < baseline;

    // Без доведеної переваги найкраща середина діапазону — сьогоднішня ціна.
    let center = |k: usize| if check.edge { predictions[k] } else { 0.0 };
    let errors: Vec<f64> = actual.iter().enumerate().map(|(k, y)| (y - center(k)).abs()).collect();
    let (mut inside, mut ranged) = (0, 0);
    for k in (0..errors.len()).step_by(horizon) {
        if let Some(w) = width(&errors, from, from + k, horizon) {
            ranged += 1;
            inside += usize::from(errors[k] <= w);
        }
    }
    let scale = history.scale(last, horizon);
    let middle = center(predictions.len() - 1);
    let half = width(&errors, from, last, horizon).unwrap_or(1.3);
    (check.inside, check.ranged) = (inside, ranged);

    let expected = |k: usize| (predictions[k] * history.scale(from + k, horizon)).exp_m1();
    check.model = trade(closes, from, cost, |k, held| {
        let e = expected(k);
        // Купівля має окупити обидві комісії; позиція тримається, доки модель не чекає падіння.
        if held { e >= 0.0 } else { e > 2.0 * cost }
    });
    check.hold = trade(closes, from, cost, |_, _| true);
    Ok(Forecast {
        low: ((middle - half) * scale).exp(),
        high: ((middle + half) * scale).exp(),
        expected: expected(predictions.len() - 1),
        check,
    })
}

/// Купівля й продаж без боргу й без гри на зниження. Рішення дня виконується за ціною наступного.
fn trade(closes: &[f64], from: usize, cost: f64, mut decide: impl FnMut(usize, bool) -> bool) -> Run {
    let (mut money, mut peak, mut held) = (1.0f64, 1.0f64, false);
    let mut run = Run::default();
    for t in from + 1..closes.len() - 1 {
        let wanted = decide(t - 1 - from, held);
        if wanted != held {
            money *= 1.0 - cost;
            run.trades += 1;
            held = wanted;
        }
        if held {
            money *= closes[t + 1] / closes[t];
        }
        peak = peak.max(money);
        run.drawdown = run.drawdown.max(1.0 - money / peak);
    }
    run.profit = money - 1.0;
    run
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};
    use rand_distr::{Distribution, StandardNormal};

    /// Ціни, де сьогоднішній рух повторює частку `memory` вчорашнього.
    fn prices(seed: u64, days: usize, memory: f64) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        let (mut price, mut last) = (100.0f64, 0.0);
        (0..days).map(|_| {
            let noise: f64 = StandardNormal.sample(&mut rng);
            last = memory * last + 0.01 * noise;
            price *= f64::exp(last);
            price
        }).collect()
    }

    #[test]
    fn random_prices_give_no_edge() {
        let found = (0..60).filter(|seed| forecast(&prices(*seed, 2000, 0.0), 5, 0.001).unwrap().check.edge).count();
        assert!(found <= 3, "хибних переваг: {found} із 60");
    }

    #[test]
    fn a_real_pattern_is_found() {
        for seed in 0..5 {
            let result = forecast(&prices(seed, 2500, 0.3), 1, 0.0).unwrap();
            assert!(result.check.edge && result.check.hit_rate() > 0.55, "{:?}", result.check);
            assert!(result.check.model.profit > result.check.hold.profit);
        }
    }

    #[test]
    fn the_range_holds_as_often_as_promised() {
        for horizon in [1, 5, 20] {
            let (mut inside, mut ranged) = (0, 0);
            for seed in 0..20 {
                let check = forecast(&prices(seed, 2500, 0.0), horizon, 0.001).unwrap().check;
                inside += check.inside;
                ranged += check.ranged;
            }
            let share = inside as f64 / ranged as f64;
            assert!((0.76..0.84).contains(&share), "{horizon}: {share}");
        }
    }

    #[test]
    fn the_future_does_not_leak_into_earlier_forecasts() {
        let base = prices(7, 1200, 0.1);
        let mut changed = base.clone();
        for price in &mut changed[900..] {
            *price *= 3.0;
        }
        for horizon in [1, 5, 20] {
            let (from, a) = walk_forward(&History::new(&base), horizon);
            let (_, b) = walk_forward(&History::new(&changed), horizon);
            assert_eq!(a[..900 - from], b[..900 - from]);
            assert_ne!(a[900 - from], b[900 - from]);
        }
    }

    #[test]
    fn a_trade_starts_the_next_day_and_costs_money() {
        let mut closes = vec![100.0; 10];
        // Стрибок у день 3: рішення дня 2 виконується за ціною дня 3, тож стрибок уже не спіймати.
        closes[3..].fill(200.0);
        let run = trade(&closes, 2, 0.01, |_, _| true);
        assert!((run.profit + 0.01).abs() < 1e-9 && run.trades == 1, "{run:?}");
    }

    #[test]
    fn a_frozen_rate_and_short_history_are_handled() {
        let mut fixed = prices(1, 1200, 0.0);
        let rate = fixed[499];
        fixed[500..800].fill(rate);
        let result = forecast(&fixed, 5, 0.005).unwrap();
        assert!(result.low < 1.0 && result.high > 1.0 && result.high.is_finite());
        assert!(forecast(&vec![5.0; 1000], 5, 0.001).unwrap().check.cases == 0);
        assert!(forecast(&fixed[..300], 5, 0.001).is_err());
        assert!(forecast(&[vec![0.0], fixed].concat(), 5, 0.001).is_err());
    }
}
