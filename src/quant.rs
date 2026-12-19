//! Лінійний шар із вибором точності ваг:
//! f64 (double), f32 (float), f16 і bf16 (половинна точність), int8 і int4.
//!
//! Активації між шарами лишаються f32. Для f64 і множення, і накопичення суми
//! йдуть у f64; для f16/bf16/int8/int4 ваги розпаковуються «на льоту» в f32,
//! тож у пам'яті лежать лише 16-, 8- або 4-бітні значення (плюс масштаби для int).

use half::slice::HalfFloatSliceExt;
use half::{bf16, f16};
use ndarray::{Array1, Array2, ArrayView1};

use crate::tensor::Rng;

pub const GROUP: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// 64 біти (double): 11 біт експоненти, 52 біти мантиси.
    F64,
    /// 32 біти (float): 8 біт експоненти, 23 біти мантиси.
    F32,
    /// 16 біт bfloat16: діапазон як у f32 (8 біт експоненти), але лише 7 біт мантиси.
    Bf16,
    /// 16 біт IEEE half: точніша мантиса (10 біт), але вузький діапазон (до ~65504).
    F16,
    Int8,
    Int4,
}

#[derive(Clone)]
enum Store {
    F64(Array2<f64>),
    Bf16(Vec<bf16>),
    F16(Vec<f16>),
    /// Повна точність: щільна матриця ndarray, множення через `Array2::dot`.
    F32(Array2<f32>),
    /// Симетрична int8, один масштаб на рядок.
    Int8 { q: Vec<i8>, scale: Vec<f32> },
    /// Симетрична int4 у діапазоні [-8, 7], по два значення в байті, масштаб на групу з 32 ваг.
    Int4 { q: Vec<u8>, scale: Vec<f32> },
}

/// y = W x, де W має форму [out_dim, in_dim] (row-major).
#[derive(Clone)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    store: Store,
}

impl Linear {
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        let std = 1.0 / (in_dim as f32).sqrt();
        Self::from_weights(in_dim, out_dim, rng.normal_vec(in_dim * out_dim, std))
    }

    pub fn from_weights(in_dim: usize, out_dim: usize, w: Vec<f32>) -> Self {
        assert_eq!(w.len(), in_dim * out_dim);
        Linear { in_dim, out_dim, store: Store::F32(Array2::from_shape_vec((out_dim, in_dim), w).unwrap()) }
    }

    pub fn precision(&self) -> Precision {
        match self.store {
            Store::F64(_) => Precision::F64,
            Store::F32(_) => Precision::F32,
            Store::Bf16(_) => Precision::Bf16,
            Store::F16(_) => Precision::F16,
            Store::Int8 { .. } => Precision::Int8,
            Store::Int4 { .. } => Precision::Int4,
        }
    }

    pub fn params(&self) -> usize {
        self.in_dim * self.out_dim
    }

    /// Скільки байтів займають ваги в пам'яті.
    pub fn bytes(&self) -> usize {
        match &self.store {
            Store::F64(w) => w.len() * 8,
            Store::F32(w) => w.len() * 4,
            Store::Bf16(w) => w.len() * 2,
            Store::F16(w) => w.len() * 2,
            Store::Int8 { q, scale } => q.len() + scale.len() * 4,
            Store::Int4 { q, scale } => q.len() + scale.len() * 4,
        }
    }

    /// Ваги у вигляді f32 (для деквантизації й тестів).
    pub fn weights_f32(&self) -> Vec<f32> {
        let n = self.params();
        (0..n).map(|i| self.weight(i)).collect()
    }

    /// Ваги у f64 без втрат, якщо шар уже зберігається у f64.
    pub fn weights_f64(&self) -> Vec<f64> {
        match &self.store {
            Store::F64(w) => w.iter().copied().collect(),
            _ => self.weights_f32().into_iter().map(|v| v as f64).collect(),
        }
    }

    #[inline]
    fn weight(&self, idx: usize) -> f32 {
        match &self.store {
            Store::F64(w) => w[(idx / self.in_dim, idx % self.in_dim)] as f32,
            Store::F32(w) => w[(idx / self.in_dim, idx % self.in_dim)],
            Store::Bf16(w) => w[idx].to_f32(),
            Store::F16(w) => w[idx].to_f32(),
            Store::Int8 { q, scale } => q[idx] as f32 * scale[idx / self.in_dim],
            Store::Int4 { q, scale } => {
                let byte = q[idx / 2];
                let nib = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                (nib as i32 - 8) as f32 * scale[idx / GROUP]
            }
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        let mut y = vec![0.0; self.out_dim];
        match &self.store {
            Store::F64(w) => {
                let x64: Array1<f64> = x.iter().map(|&v| v as f64).collect();
                return w.dot(&x64).iter().map(|&v| v as f32).collect();
            }
            Store::F32(w) => {
                return w.dot(&ArrayView1::from(x)).to_vec();
            }
            Store::Bf16(w) => {
                // Пакетна розпаковка рядка (half використовує SIMD, де він доступний).
                let mut buf = vec![0f32; self.in_dim];
                for (r, out) in y.iter_mut().enumerate() {
                    w[r * self.in_dim..(r + 1) * self.in_dim].convert_to_f32_slice(&mut buf);
                    *out = buf.iter().zip(x).map(|(a, b)| a * b).sum();
                }
            }
            Store::F16(w) => {
                // Пакетна розпаковка рядка (half використовує SIMD, де він доступний).
                let mut buf = vec![0f32; self.in_dim];
                for (r, out) in y.iter_mut().enumerate() {
                    w[r * self.in_dim..(r + 1) * self.in_dim].convert_to_f32_slice(&mut buf);
                    *out = buf.iter().zip(x).map(|(a, b)| a * b).sum();
                }
            }
            Store::Int8 { q, scale } => {
                for (r, out) in y.iter_mut().enumerate() {
                    let row = &q[r * self.in_dim..(r + 1) * self.in_dim];
                    let s: f32 = row.iter().zip(x).map(|(a, b)| *a as f32 * b).sum();
                    *out = s * scale[r];
                }
            }
            Store::Int4 { .. } => {
                for (r, out) in y.iter_mut().enumerate() {
                    let base = r * self.in_dim;
                    *out = (0..self.in_dim).map(|c| self.weight(base + c) * x[c]).sum();
                }
            }
        }
        y
    }

    /// Додає до ваг поправку (наприклад, LoRA: scale · B·A). Лише для f32/f64 —
    /// адаптер вливається до квантизації.
    pub fn add_delta(&mut self, delta: &[f32]) -> anyhow::Result<()> {
        anyhow::ensure!(delta.len() == self.params(), "розмір поправки не збігається з шаром");
        match &mut self.store {
            Store::F32(w) => w.iter_mut().zip(delta).for_each(|(a, d)| *a += d),
            Store::F64(w) => w.iter_mut().zip(delta).for_each(|(a, d)| *a += *d as f64),
            _ => anyhow::bail!("адаптер можна влити лише в f32/f64-ваги (до квантизації)"),
        }
        Ok(())
    }

    /// Повертає квантизовану копію шару.
    pub fn quantized(&self, p: Precision) -> Linear {
        let w = self.weights_f32();
        let store = match p {
            Precision::F64 => Store::F64(
                Array2::from_shape_vec((self.out_dim, self.in_dim), self.weights_f64()).unwrap(),
            ),
            Precision::Bf16 => Store::Bf16(w.iter().map(|&v| bf16::from_f32(v)).collect()),
            Precision::F16 => Store::F16(w.iter().map(|&v| f16::from_f32(v)).collect()),
            Precision::F32 => Store::F32(Array2::from_shape_vec((self.out_dim, self.in_dim), w).unwrap()),
            Precision::Int8 => {
                let mut q = Vec::with_capacity(w.len());
                let mut scale = Vec::with_capacity(self.out_dim);
                for row in w.chunks(self.in_dim) {
                    let max = row.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let s = if max == 0.0 { 1.0 } else { max / 127.0 };
                    scale.push(s);
                    q.extend(row.iter().map(|v| (v / s).round().clamp(-127.0, 127.0) as i8));
                }
                Store::Int8 { q, scale }
            }
            Precision::Int4 => {
                let mut scale = Vec::new();
                let mut vals = Vec::with_capacity(w.len());
                for g in w.chunks(GROUP) {
                    let s = best_int4_scale(g);
                    scale.push(s);
                    vals.extend(g.iter().map(|v| ((v / s).round().clamp(-8.0, 7.0) as i32 + 8) as u8));
                }
                let q = vals
                    .chunks(2)
                    .map(|p| p[0] | (p.get(1).copied().unwrap_or(8) << 4))
                    .collect();
                Store::Int4 { q, scale }
            }
        };
        Linear { in_dim: self.in_dim, out_dim: self.out_dim, store }
    }
}

/// Підбір масштабу групи з відсіканням викидів (clip search, як у AWQ/OmniQuant):
/// пробуємо кілька порогів і беремо той, що дає найменшу квадратичну помилку.
fn best_int4_scale(g: &[f32]) -> f32 {
    let max = g.iter().fold(0f32, |m, v| m.max(v.abs()));
    if max == 0.0 {
        return 1.0;
    }
    let mut best = (f32::INFINITY, max / 7.0);
    for step in 0..=10 {
        let s = max * (1.0 - 0.05 * step as f32) / 7.0;
        let err: f32 = g
            .iter()
            .map(|v| {
                let q = (v / s).round().clamp(-8.0, 7.0);
                (q * s - v).powi(2)
            })
            .sum();
        if err < best.0 {
            best = (err, s);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        let den: f32 = a.iter().map(|x| x * x).sum();
        (num / den).sqrt()
    }

    #[test]
    fn quantization_shrinks_and_stays_close() {
        let mut rng = Rng::new(1);
        let l = Linear::new(64, 48, &mut rng);
        let x = rng.normal_vec(64, 1.0);
        let y = l.forward(&x);
        let q8 = l.quantized(Precision::Int8);
        let q4 = l.quantized(Precision::Int4);
        assert!(rel_err(&y, &q8.forward(&x)) < 0.02);
        assert!(rel_err(&y, &q4.forward(&x)) < 0.15);
        assert!(q8.bytes() * 3 < l.bytes());
        let f64l = l.quantized(Precision::F64);
        let bf = l.quantized(Precision::Bf16);
        let h = l.quantized(Precision::F16);
        assert!(rel_err(&y, &f64l.forward(&x)) < 1e-6);
        assert!(rel_err(&y, &h.forward(&x)) < 2e-3);
        assert!(rel_err(&y, &bf.forward(&x)) < 1e-2);
        assert_eq!(f64l.bytes(), 2 * l.bytes());
        assert_eq!(h.bytes() * 2, l.bytes());
        assert_eq!(bf.bytes() * 2, l.bytes());
        assert!(q4.bytes() * 5 < l.bytes());
    }
}
