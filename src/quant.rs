//! Лінійний шар із вибором точності ваг:
//! f64 (double), f32 (float), f16 і bf16 (половинна точність), int8 і int4.
//!
//! Активації між шарами лишаються f32. Ваги можуть лежати у власній пам'яті або
//! у файлі, відображеному через mmap ([`Buf`]).
//!
//! Швидкість: ядра множення написані так, щоб LLVM векторизував їх у SIMD
//! (AVX2/AVX-512/NEON — див. `.cargo/config.toml` з `target-cpu=native`), а великі
//! матриці рахуються паралельно по рядках через rayon.
//!
//! Тернарний формат (BitNet b1.58): кожна вага ∈ {-1, 0, +1} × масштаб рядка, 2 біти на вагу.
//! Множення в ядрі немає: для +1 значення входу додається, для -1 віднімається (через бітові маски).
//!
//! Формат int4 (як Q4_0 у llama.cpp): групи по 32 ваги, на групу 16 байтів і масштаб f32;
//! байт j групи містить вагу j у молодшому півбайті й вагу j+16 у старшому.

use half::f16;
use rayon::prelude::*;

use crate::buf::Buf;
use crate::tensor::Rng;

pub const GROUP: usize = 32;
/// Від скількох множень-додавань рахувати рядки паралельно.
const PAR_MIN_WORK: usize = 1 << 18;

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
    /// BitNet b1.58: {-1, 0, +1} × масштаб рядка, ~1.58 біта інформації (2 біти в пам'яті).
    Ternary,
}

impl std::str::FromStr for Precision {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "f64" | "double" => Precision::F64,
            "f32" | "float" => Precision::F32,
            "bf16" => Precision::Bf16,
            "f16" | "half" => Precision::F16,
            "int8" | "q8" => Precision::Int8,
            "int4" | "q4" => Precision::Int4,
            "ternary" | "t2" | "bitnet" | "1.58" => Precision::Ternary,
            _ => anyhow::bail!("невідома точність {s}"),
        })
    }
}

/// Тернарний блок: 64 ваги = 16 байтів; байт j містить ваги j, j+16, j+32, j+48 (по 2 біти).
pub const TERNARY_BLOCK: usize = 64;

thread_local! {
    static PLACEHOLDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Чи діє зараз режим заглушок.
pub fn placeholder_active() -> bool {
    PLACEHOLDER.with(|p| p.get())
}

/// Поки діє, `Linear::new` створює порожні заглушки без випадкових ваг.
/// Так завантажувач будує «скелет» великої моделі, не виділяючи пам'ять під ваги.
pub struct PlaceholderGuard(bool);

impl PlaceholderGuard {
    pub fn new() -> Self {
        PlaceholderGuard(PLACEHOLDER.with(|p| p.replace(true)))
    }
}

impl Default for PlaceholderGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PlaceholderGuard {
    fn drop(&mut self) {
        PLACEHOLDER.with(|p| p.set(self.0));
    }
}

/// Сховище ваг шару.
#[derive(Clone)]
pub enum Weights {
    F64(Buf<f64>),
    F32(Buf<f32>),
    /// Сирі біти bfloat16.
    Bf16(Buf<u16>),
    /// Сирі біти IEEE f16.
    F16(Buf<u16>),
    /// Симетрична int8, один масштаб на рядок.
    Int8 {
        q: Buf<i8>,
        scale: Buf<f32>,
    },
    /// Симетрична int4 у [-8, 7], 16 байтів і масштаб на групу з 32 ваг.
    Int4 {
        q: Buf<u8>,
        scale: Buf<f32>,
    },
    /// Тернарні ваги: 2 біти (00 = 0, 01 = +1, 10 = -1), масштаб на рядок.
    Ternary {
        q: Buf<u8>,
        scale: Buf<f32>,
    },
}

/// y = W x, де W має форму [out_dim, in_dim] (row-major).
#[derive(Clone)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Weights,
}

// ---------- ядра (LLVM векторизує 16 незалежних акумуляторів у SIMD) ----------

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 16];
    let mut ca = a.chunks_exact(16);
    let mut cb = b.chunks_exact(16);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

#[inline(always)]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0f64; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f64 = acc.iter().sum();
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

#[inline(always)]
fn dot_i8(q: &[i8], x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let mut cq = q.chunks_exact(16);
    let mut cx = x.chunks_exact(16);
    for (a, b) in (&mut cq).zip(&mut cx) {
        for i in 0..16 {
            acc[i] += a[i] as f32 * b[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (a, b) in cq.remainder().iter().zip(cx.remainder()) {
        s += *a as f32 * b;
    }
    s
}

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let mut cw = w.chunks_exact(16);
    let mut cx = x.chunks_exact(16);
    for (a, b) in (&mut cw).zip(&mut cx) {
        for i in 0..16 {
            acc[i] += bf16_to_f32(a[i]) * b[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (a, b) in cw.remainder().iter().zip(cx.remainder()) {
        s += bf16_to_f32(*a) * b;
    }
    s
}

#[inline(always)]
fn dot_f16(w: &[u16], x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let mut cw = w.chunks_exact(16);
    let mut cx = x.chunks_exact(16);
    for (a, b) in (&mut cw).zip(&mut cx) {
        for i in 0..16 {
            acc[i] += f16::from_bits(a[i]).to_f32() * b[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (a, b) in cw.remainder().iter().zip(cx.remainder()) {
        s += f16::from_bits(*a).to_f32() * b;
    }
    s
}

/// Один рядок int4: Σ_g scale_g · Σ_j (q_gj - 8) · x_gj
#[inline(always)]
fn dot_q4(q: &[u8], scale: &[f32], x: &[f32]) -> f32 {
    let mut total = 0f32;
    for (g, s) in scale.iter().enumerate() {
        let bytes = &q[g * 16..g * 16 + 16];
        let xs = &x[g * GROUP..];
        if xs.len() >= GROUP {
            let (lo_x, hi_x) = (&xs[..16], &xs[16..32]);
            let mut acc = [0f32; 16];
            for j in 0..16 {
                let b = bytes[j];
                acc[j] += ((b & 0x0F) as f32 - 8.0) * lo_x[j] + ((b >> 4) as f32 - 8.0) * hi_x[j];
            }
            total += s * acc.iter().sum::<f32>();
        } else {
            // Неповна остання група.
            let mut acc = 0f32;
            for (k, xv) in xs.iter().enumerate() {
                let b = bytes[k % 16];
                let nib = if k < 16 { b & 0x0F } else { b >> 4 };
                acc += (nib as f32 - 8.0) * xv;
            }
            total += s * acc;
        }
    }
    total
}

/// Тернарний рядок без множень: Σ x_j для w=+1 мінус Σ x_j для w=-1.
/// Бітова маска (усі одиниці або нулі) обирає x_j без розгалужень, тож цикл векторизується.
#[inline(always)]
fn dot_ternary(q: &[u8], x: &[f32]) -> f32 {
    let mut pos = [0f32; 16];
    let mut neg = [0f32; 16];
    for (bytes, xs) in q.chunks_exact(16).zip(x.chunks_exact(TERNARY_BLOCK)) {
        for k in 0..4 {
            let xk = &xs[k * 16..k * 16 + 16];
            for j in 0..16 {
                let code = (bytes[j] >> (2 * k)) as u32;
                let xb = xk[j].to_bits();
                pos[j] += f32::from_bits(xb & 0u32.wrapping_sub(code & 1));
                neg[j] += f32::from_bits(xb & 0u32.wrapping_sub((code >> 1) & 1));
            }
        }
    }
    pos.iter().sum::<f32>() - neg.iter().sum::<f32>()
}

impl Linear {
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        if PLACEHOLDER.with(|p| p.get()) {
            return Self::placeholder(in_dim, out_dim);
        }
        let std = 1.0 / (in_dim as f32).sqrt();
        Self::from_weights(in_dim, out_dim, rng.normal_vec(in_dim * out_dim, std))
    }

    pub fn from_weights(in_dim: usize, out_dim: usize, w: Vec<f32>) -> Self {
        assert_eq!(w.len(), in_dim * out_dim);
        Linear {
            in_dim,
            out_dim,
            weights: Weights::F32(w.into()),
        }
    }

    /// Шар із готового сховища (наприклад, з mmap). Перевіряє розміри.
    pub fn from_raw(in_dim: usize, out_dim: usize, weights: Weights) -> anyhow::Result<Self> {
        let n = in_dim * out_dim;
        let groups = n.div_ceil(GROUP);
        let ok = match &weights {
            Weights::F64(w) => w.len() == n,
            Weights::F32(w) => w.len() == n,
            Weights::Bf16(w) | Weights::F16(w) => w.len() == n,
            Weights::Int8 { q, scale } => q.len() == n && scale.len() == out_dim,
            Weights::Int4 { q, scale } => {
                q.len() == groups * 16 && scale.len() == groups && in_dim % GROUP == 0
            }
            Weights::Ternary { q, scale } => {
                in_dim % TERNARY_BLOCK == 0 && q.len() == n / 4 && scale.len() == out_dim
            }
        };
        anyhow::ensure!(ok, "розміри ваг не відповідають шару {out_dim}×{in_dim}");
        Ok(Linear {
            in_dim,
            out_dim,
            weights,
        })
    }

    /// Порожній шар-заглушка (заповнюється завантажувачем).
    pub fn placeholder(in_dim: usize, out_dim: usize) -> Self {
        Linear {
            in_dim,
            out_dim,
            weights: Weights::F32(Vec::new().into()),
        }
    }

    pub fn precision(&self) -> Precision {
        match self.weights {
            Weights::F64(_) => Precision::F64,
            Weights::F32(_) => Precision::F32,
            Weights::Bf16(_) => Precision::Bf16,
            Weights::F16(_) => Precision::F16,
            Weights::Int8 { .. } => Precision::Int8,
            Weights::Int4 { .. } => Precision::Int4,
            Weights::Ternary { .. } => Precision::Ternary,
        }
    }

    pub fn params(&self) -> usize {
        self.in_dim * self.out_dim
    }

    /// Скільки байтів займають ваги (у RAM або у файлі mmap).
    pub fn bytes(&self) -> usize {
        match &self.weights {
            Weights::F64(w) => w.len() * 8,
            Weights::F32(w) => w.len() * 4,
            Weights::Bf16(w) | Weights::F16(w) => w.len() * 2,
            Weights::Int8 { q, scale } => q.len() + scale.len() * 4,
            Weights::Int4 { q, scale } => q.len() + scale.len() * 4,
            Weights::Ternary { q, scale } => q.len() + scale.len() * 4,
        }
    }

    pub fn is_mapped(&self) -> bool {
        match &self.weights {
            Weights::F64(w) => w.is_mapped(),
            Weights::F32(w) => w.is_mapped(),
            Weights::Bf16(w) | Weights::F16(w) => w.is_mapped(),
            Weights::Int8 { q, .. } => q.is_mapped(),
            Weights::Int4 { q, .. } => q.is_mapped(),
            Weights::Ternary { q, .. } => q.is_mapped(),
        }
    }

    /// Ваги у вигляді f32 (для деквантизації й тестів).
    pub fn weights_f32(&self) -> Vec<f32> {
        let n = self.params();
        match &self.weights {
            Weights::F32(w) => w.to_vec(),
            _ => (0..n).map(|i| self.weight(i)).collect(),
        }
    }

    /// Ваги у f64 без втрат, якщо шар уже зберігається у f64.
    pub fn weights_f64(&self) -> Vec<f64> {
        match &self.weights {
            Weights::F64(w) => w.to_vec(),
            _ => self.weights_f32().into_iter().map(|v| v as f64).collect(),
        }
    }

    #[inline]
    fn weight(&self, idx: usize) -> f32 {
        match &self.weights {
            Weights::F64(w) => w[idx] as f32,
            Weights::F32(w) => w[idx],
            Weights::Bf16(w) => bf16_to_f32(w[idx]),
            Weights::F16(w) => f16::from_bits(w[idx]).to_f32(),
            Weights::Int8 { q, scale } => q[idx] as f32 * scale[idx / self.in_dim],
            Weights::Int4 { q, scale } => {
                let (g, k) = (idx / GROUP, idx % GROUP);
                let b = q[g * 16 + k % 16];
                let nib = if k < 16 { b & 0x0F } else { b >> 4 };
                (nib as f32 - 8.0) * scale[g]
            }
            Weights::Ternary { q, scale } => {
                let (r, c) = (idx / self.in_dim, idx % self.in_dim);
                let (blk, k) = (c / TERNARY_BLOCK, c % TERNARY_BLOCK);
                let byte = q[r * self.in_dim / 4 + blk * 16 + k % 16];
                let code = (byte >> (2 * (k / 16))) & 3;
                let v = match code {
                    1 => 1.0,
                    2 => -1.0,
                    _ => 0.0,
                };
                v * scale[r]
            }
        }
    }

    /// Обчислює рядок r множення; `row` — функція одного рядка.
    #[inline(always)]
    fn rows(&self, row: impl Fn(usize) -> f32 + Sync + Send) -> Vec<f32> {
        if self.params() >= PAR_MIN_WORK {
            (0..self.out_dim)
                .into_par_iter()
                .with_min_len(8)
                .map(row)
                .collect()
        } else {
            (0..self.out_dim).map(row).collect()
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        let n = self.in_dim;
        match &self.weights {
            Weights::F64(w) => {
                let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
                self.rows(|r| dot_f64(&w[r * n..(r + 1) * n], &x64) as f32)
            }
            Weights::F32(w) => self.rows(|r| dot_f32(&w[r * n..(r + 1) * n], x)),
            Weights::Bf16(w) => self.rows(|r| dot_bf16(&w[r * n..(r + 1) * n], x)),
            Weights::F16(w) => self.rows(|r| dot_f16(&w[r * n..(r + 1) * n], x)),
            Weights::Int8 { q, scale } => {
                self.rows(|r| dot_i8(&q[r * n..(r + 1) * n], x) * scale[r])
            }
            Weights::Int4 { q, scale } => {
                let gpr = n / GROUP; // груп на рядок (in_dim кратний 32)
                self.rows(|r| {
                    dot_q4(
                        &q[r * gpr * 16..(r + 1) * gpr * 16],
                        &scale[r * gpr..(r + 1) * gpr],
                        x,
                    )
                })
            }
            Weights::Ternary { q, scale } => {
                let bpr = n / 4; // байтів на рядок
                self.rows(|r| dot_ternary(&q[r * bpr..(r + 1) * bpr], x) * scale[r])
            }
        }
    }

    /// Додає до ваг поправку (наприклад, LoRA: scale · B·A). Лише для f32/f64 —
    /// адаптер вливається до квантизації.
    pub fn add_delta(&mut self, delta: &[f32]) -> anyhow::Result<()> {
        anyhow::ensure!(
            delta.len() == self.params(),
            "розмір поправки не збігається з шаром"
        );
        match &mut self.weights {
            Weights::F32(w) => w
                .make_mut()
                .iter_mut()
                .zip(delta)
                .for_each(|(a, d)| *a += d),
            Weights::F64(w) => w
                .make_mut()
                .iter_mut()
                .zip(delta)
                .for_each(|(a, d)| *a += *d as f64),
            _ => anyhow::bail!("адаптер можна влити лише в f32/f64-ваги (до квантизації)"),
        }
        Ok(())
    }

    /// Повертає копію шару з іншою точністю.
    pub fn quantized(&self, p: Precision) -> Linear {
        if p == self.precision() {
            return self.clone();
        }
        if p == Precision::Ternary && self.in_dim % TERNARY_BLOCK != 0 {
            return self.quantized(Precision::Int8);
        }
        if p == Precision::Int4 && self.in_dim % GROUP != 0 {
            // int4 вимагає рядків, кратних групі; інакше лишаємо int8.
            return self.quantized(Precision::Int8);
        }
        let w = self.weights_f32();
        let weights = match p {
            Precision::F64 => Weights::F64(self.weights_f64().into()),
            Precision::F32 => Weights::F32(w.into()),
            Precision::Bf16 => Weights::Bf16(
                w.iter()
                    .map(|&v| half::bf16::from_f32(v).to_bits())
                    .collect::<Vec<_>>()
                    .into(),
            ),
            Precision::F16 => Weights::F16(
                w.iter()
                    .map(|&v| f16::from_f32(v).to_bits())
                    .collect::<Vec<_>>()
                    .into(),
            ),
            Precision::Int8 => {
                let mut q = Vec::with_capacity(w.len());
                let mut scale = Vec::with_capacity(self.out_dim);
                for row in w.chunks(self.in_dim) {
                    let max = row.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let s = if max == 0.0 { 1.0 } else { max / 127.0 };
                    scale.push(s);
                    q.extend(
                        row.iter()
                            .map(|v| (v / s).round().clamp(-127.0, 127.0) as i8),
                    );
                }
                Weights::Int8 {
                    q: q.into(),
                    scale: scale.into(),
                }
            }
            Precision::Int4 => {
                let groups = w.len().div_ceil(GROUP);
                let mut scale = Vec::with_capacity(groups);
                let mut q = vec![0x88u8; groups * 16];
                for (g, vals) in w.chunks(GROUP).enumerate() {
                    let s = best_int4_scale(vals);
                    scale.push(s);
                    for (k, v) in vals.iter().enumerate() {
                        let nib = ((v / s).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        let b = &mut q[g * 16 + k % 16];
                        *b = if k < 16 {
                            (*b & 0xF0) | nib
                        } else {
                            (*b & 0x0F) | (nib << 4)
                        };
                    }
                }
                Weights::Int4 {
                    q: q.into(),
                    scale: scale.into(),
                }
            }
            Precision::Ternary => {
                // BitNet b1.58: масштаб = середнє |w| рядка, w_q = round(clamp(w / масштаб, -1, 1)).
                let n = self.in_dim;
                let mut q = vec![0u8; w.len() / 4];
                let mut scale = Vec::with_capacity(self.out_dim);
                for (r, row) in w.chunks(n).enumerate() {
                    let s = (row.iter().map(|v| v.abs()).sum::<f32>() / n as f32).max(1e-8);
                    scale.push(s);
                    for (c, v) in row.iter().enumerate() {
                        let t = (v / s).round().clamp(-1.0, 1.0) as i32;
                        let code: u8 = match t {
                            1 => 1,
                            -1 => 2,
                            _ => 0,
                        };
                        let (blk, k) = (c / TERNARY_BLOCK, c % TERNARY_BLOCK);
                        q[r * n / 4 + blk * 16 + k % 16] |= code << (2 * (k / 16));
                    }
                }
                Weights::Ternary {
                    q: q.into(),
                    scale: scale.into(),
                }
            }
        };
        Linear {
            in_dim: self.in_dim,
            out_dim: self.out_dim,
            weights,
        }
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
        // Тернарні: ядро без множень має збігатися з поелементним декодуванням.
        let t = l.quantized(Precision::Ternary);
        let dense = Linear::from_weights(64, 48, t.weights_f32());
        assert!(rel_err(&dense.forward(&x), &t.forward(&x)) < 1e-5);
        assert!(t.bytes() * 10 < l.bytes());
    }
}
