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

pub use crate::gguf_quant::GgufQuant;
pub(crate) use crate::gguf_quant::ActQ256;

/// Сховище ваг шару.
#[derive(Clone)]
pub enum Weights {
    Gguf { data: Buf<u8>, format: GgufQuant },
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

/// Тернарний рядок на int8-активаціях (як у BitNet: активації квантизуються до int8 на токен).
/// Лише цілочисельні додавання; 16 лінійок i16 скидаються в i32 кожні 32 блоки (без переповнення).
#[inline(always)]
fn dot_ternary_i8(q: &[u8], x: &[i8]) -> i32 {
    let mut total = 0i32;
    let mut acc = [0i16; 16];
    for (b, (bytes, xs)) in q
        .chunks_exact(16)
        .zip(x.chunks_exact(TERNARY_BLOCK))
        .enumerate()
    {
        for k in 0..4 {
            let xk = &xs[k * 16..k * 16 + 16];
            for j in 0..16 {
                let code = (bytes[j] >> (2 * k)) as i16;
                let xv = xk[j] as i16;
                acc[j] +=
                    (xv & 0i16.wrapping_sub(code & 1)) - (xv & 0i16.wrapping_sub((code >> 1) & 1));
            }
        }
        if b % 32 == 31 {
            total += acc.iter().map(|&a| a as i32).sum::<i32>();
            acc = [0; 16];
        }
    }
    total + acc.iter().map(|&a| a as i32).sum::<i32>()
}

/// Активації, переставлені під AVX2-ядро: для кожної пари блоків (128 ваг) і k = 0..3
/// 32 байти поспіль = x[k·16 .. k·16+16] першого блоку і те саме другого.
fn permute_for_avx2(x: &[i8]) -> Vec<i8> {
    let n2 = x.len() / 128 * 128;
    let mut p = vec![0i8; n2];
    for c in 0..n2 / 128 {
        for k in 0..4 {
            let (src, dst) = (c * 128 + k * 16, c * 128 + k * 32);
            p[dst..dst + 16].copy_from_slice(&x[src..src + 16]);
            p[dst + 16..dst + 32].copy_from_slice(&x[src + 64..src + 80]);
        }
    }
    p
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVX2.get_or_init(|| std::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Таблиця для `vpshufb`: 2-бітовий код → вага + 1 (00 → 1, 01 → 2, 10 → 0).
#[cfg(target_arch = "x86_64")]
const TERN_LUT: [i8; 32] = [
    1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1,
];

/// Коди розпаковуються одним `vpshufb` за таблицею (код → вага + 1 ∈ {0, 1, 2}), тож на
/// кожні 32 ваги вистачає одного `vpmaddubsw`, а Σ(w + 1)·x − Σx = Σw·x (як I2_S у bitnet.cpp).
///
/// Σ(w + 1)·x для R рядків (одне спільне джерело активацій) і T входів одразу:
/// рядок розпаковується один раз на всі входи, активації читаються один раз на всі рядки.
/// Повертає i32 на кожну пару (рядок, вхід). Лише повні шматки по 128 ваг.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tern_block<const R: usize, const T: usize>(
    rows: [&[u8]; R],
    xps: [&[i8]; T],
    chunks: usize,
) -> [[i32; T]; R] {
    use std::arch::x86_64::*;
    let lut = unsafe { _mm256_loadu_si256(TERN_LUT.as_ptr() as *const __m256i) };
    let m3 = _mm256_set1_epi8(3);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [[_mm256_setzero_si256(); T]; R];
    let mut c = 0;
    while c < chunks {
        // i16: за шматок ≤ 4·2·2·128 = 2048 на лінійку, 8 шматків < 32767.
        let end = (c + 8).min(chunks);
        let mut a16 = [[_mm256_setzero_si256(); T]; R];
        while c < end {
            let mut bs = [_mm256_setzero_si256(); R];
            for r in 0..R {
                // Підкачка наперед: апаратний prefetcher на кількох рядках одночасно не встигає.
                _mm_prefetch::<_MM_HINT_T0>(
                    rows[r].as_ptr().wrapping_add(c * 32 + 512) as *const i8
                );
                // SAFETY: c·32 + 32 ≤ row.len().
                bs[r] =
                    unsafe { _mm256_loadu_si256(rows[r].as_ptr().add(c * 32) as *const __m256i) };
            }
            // Порядок k → рядки → входи: у регістрах лише R·T сум, R розпакованих векторів і вхід.
            for k in 0..4 {
                let mut u = [_mm256_setzero_si256(); R];
                for r in 0..R {
                    let sh = match k {
                        0 => bs[r],
                        1 => _mm256_srli_epi16(bs[r], 2),
                        2 => _mm256_srli_epi16(bs[r], 4),
                        _ => _mm256_srli_epi16(bs[r], 6),
                    };
                    u[r] = _mm256_shuffle_epi8(lut, _mm256_and_si256(sh, m3));
                }
                for t in 0..T {
                    // SAFETY: c·128 + 128 ≤ xp.len() (перевіряє викликач).
                    let x = unsafe {
                        _mm256_loadu_si256(xps[t].as_ptr().add(c * 128 + k * 32) as *const __m256i)
                    };
                    for r in 0..R {
                        a16[r][t] = _mm256_add_epi16(a16[r][t], _mm256_maddubs_epi16(u[r], x));
                    }
                }
            }
            c += 1;
        }
        for r in 0..R {
            for t in 0..T {
                acc[r][t] = _mm256_add_epi32(acc[r][t], _mm256_madd_epi16(a16[r][t], ones));
            }
        }
    }
    let mut out = [[0i32; T]; R];
    for r in 0..R {
        for t in 0..T {
            // горизонтальна сума 8 лінійок i32
            let v = acc[r][t];
            let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
            out[r][t] = _mm_cvtsi128_si32(s);
        }
    }
    out
}

/// Тернарні ваги × int8-входи на AVX2: `out[t · out_dim + r]` для рядків `r0..r0 + n`.
/// `sums[t]` — Σx входу t по повних шматках (поправка для коду «вага + 1»).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn tern_rows_avx2(
    q: &[u8],
    bpr: usize,
    r0: usize,
    n: usize,
    xs: &[(Vec<i8>, f32)],
    perms: &[Vec<i8>],
    sums: &[i32],
    out: &mut [i32],
) {
    let chunks = perms.first().map_or(0, |p| p.len() / 128);
    let row = |r: usize| &q[r * bpr..(r + 1) * bpr];
    let t_n = xs.len();
    let end = r0 + n;
    // Ціла сума з поправкою Σx і хвостом рядка (якщо in_dim не кратний 128).
    let mut put = |r: usize, t: usize, v: i32| {
        let done = chunks * 128;
        let tail = if done < xs[t].0.len() {
            dot_ternary_i8(&row(r)[done / 4..], &xs[t].0[done..])
        } else {
            0
        };
        out[(r - r0) * t_n + t] = v - sums[t] + tail;
    };
    // R рядків × T входів, починаючи з рядка r і входу t.
    macro_rules! blk {
        ($R:literal, $T:literal, $r:expr, $t:expr) => {{
            let (r, t) = ($r, $t);
            let rows: [&[u8]; $R] = std::array::from_fn(|i| row(r + i));
            let xp: [&[i8]; $T] = std::array::from_fn(|k| perms[t + k].as_slice());
            // SAFETY: AVX2 перевірено викликачем; рядки й активації мають ≥ chunks шматків.
            let o = unsafe { tern_block::<$R, $T>(rows, xp, chunks) };
            for i in 0..$R {
                for k in 0..$T {
                    put(r + i, t + k, o[i][k]);
                }
            }
        }};
    }
    let mut r = r0;
    if t_n == 1 {
        // Генерація: 4 рядки на один вхід — більше незалежних потоків читання.
        while r + 4 <= end {
            blk!(4, 1, r, 0);
            r += 4;
        }
        while r < end {
            blk!(1, 1, r, 0);
            r += 1;
        }
        return;
    }
    // Prefill і перевірка чернетки: рядок розпаковується один раз на 4 входи.
    macro_rules! rows_of {
        ($R:literal) => {{
            let mut t = 0;
            while t + 4 <= t_n {
                blk!($R, 4, r, t);
                t += 4;
            }
            match t_n - t {
                1 => blk!($R, 1, r, t),
                2 => blk!($R, 2, r, t),
                3 => blk!($R, 3, r, t),
                _ => {}
            }
        }};
    }
    while r + 2 <= end {
        rows_of!(2);
        r += 2;
    }
    if r < end {
        rows_of!(1);
    }
}

/// Квантизація активацій до int8 на токен (absmax), як `activation_quant` у BitNet.
/// Повертає (x_q, s), де x ≈ x_q / s.
pub fn quantize_act_i8(x: &[f32]) -> (Vec<i8>, f32) {
    let max = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-5);
    let s = 127.0 / max;
    (
        x.iter()
            .map(|v| (v * s).round().clamp(-128.0, 127.0) as i8)
            .collect(),
        s,
    )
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
            Weights::Gguf { data, format } => {
                let (block, bytes) = format.layout();
                in_dim % block == 0 && n / block * bytes == data.len()
            }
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
            Weights::Gguf { format, .. } => match format {
                GgufQuant::Q4_0 | GgufQuant::Q4K => Precision::Int4,
                _ => Precision::Int8,
            },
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
            Weights::Gguf { data, .. } => data.len(),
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
            Weights::Gguf { data, .. } => data.is_mapped(),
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
            Weights::Gguf { .. } => (0..self.out_dim).flat_map(|r| self.row_f32(r)).collect(),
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
            Weights::Gguf { data, format } => {
                let (block, bytes) = format.layout();
                let offset = idx / block * bytes;
                let mut decoded = [0.0; 256];
                format.decode(&data[offset..offset + bytes], &mut decoded[..block]);
                decoded[idx % block]
            }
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
            Weights::Gguf { data, format } => self.rows(|r| {
                let (block, bytes) = format.layout();
                let row_bytes = n / block * bytes;
                let mut decoded = [0.0; 256];
                data[r * row_bytes..(r + 1) * row_bytes].chunks_exact(bytes).zip(x.chunks_exact(block))
                    .map(|(weights, input)| {
                        format.decode(weights, &mut decoded[..block]);
                        dot_f32(&decoded[..block], input)
                    }).sum()
            }),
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

    /// Тернарний шар з готових значень {-1, 0, +1}: `get(r, c)` дає вагу, `scale` — масштаб рядка.
    pub fn ternary_from_fn(
        in_dim: usize,
        out_dim: usize,
        scale: Vec<f32>,
        get: impl Fn(usize, usize) -> i8 + Sync,
    ) -> anyhow::Result<Linear> {
        anyhow::ensure!(
            in_dim % TERNARY_BLOCK == 0,
            "in_dim {in_dim} не кратний {TERNARY_BLOCK}"
        );
        anyhow::ensure!(
            scale.len() == out_dim,
            "масштабів {} замість {out_dim}",
            scale.len()
        );
        let bpr = in_dim / 4;
        let mut q: Vec<u8> = crate::cpu::zeroed_vec(out_dim * bpr);
        q.par_chunks_mut(bpr).enumerate().for_each(|(r, row)| {
            for c in 0..in_dim {
                let code: u8 = match get(r, c) {
                    1 => 1,
                    -1 => 2,
                    _ => 0,
                };
                let (blk, k) = (c / TERNARY_BLOCK, c % TERNARY_BLOCK);
                row[blk * 16 + k % 16] |= code << (2 * (k / 16));
            }
        });
        Linear::from_raw(
            in_dim,
            out_dim,
            Weights::Ternary {
                q: q.into(),
                scale: scale.into(),
            },
        )
    }

    /// y = W x для кількох входів одразу (prefill): рядок ваг розпаковується один раз
    /// і лишається в кеші L1, поки множиться на всі входи.
    pub fn forward_batch(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if xs.len() == 1 {
            return vec![self.forward(&xs[0])];
        }
        let n = self.in_dim;
        let cols: Vec<Vec<f32>> = match &self.weights {
            Weights::Gguf { data, format } => self.rows_multi(xs.len(), |r, out| {
                let (block, bytes) = format.layout();
                let row_bytes = n / block * bytes;
                let mut decoded = [0.0; 256];
                for (i, weights) in data[r * row_bytes..(r + 1) * row_bytes].chunks_exact(bytes).enumerate() {
                    format.decode(weights, &mut decoded[..block]);
                    for (acc, x) in out.iter_mut().zip(xs) {
                        *acc += dot_f32(&decoded[..block], &x[i * block..(i + 1) * block]);
                    }
                }
            }),
            Weights::Ternary { q, scale } => {
                let bpr = n / 4;
                self.rows_multi(xs.len(), |r, out| {
                    let row = &q[r * bpr..(r + 1) * bpr];
                    for (o, x) in out.iter_mut().zip(xs) {
                        *o = dot_ternary(row, x) * scale[r];
                    }
                })
            }
            Weights::Bf16(w) => self.rows_multi(xs.len(), |r, out| {
                let row = &w[r * n..(r + 1) * n];
                for (o, x) in out.iter_mut().zip(xs) {
                    *o = dot_bf16(row, x);
                }
            }),
            _ => return xs.iter().map(|x| self.forward(x)).collect(),
        };
        transpose(cols, xs.len(), self.out_dim)
    }

    /// Як `forward_batch`, але входи вже квантизовані до int8 (BitLinear). Для тернарних ваг
    /// множення цілочисельне; результат для входу t ділиться на його масштаб `s[t]`.
    pub fn forward_batch_i8(&self, xs: &[(Vec<i8>, f32)]) -> Vec<Vec<f32>> {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() && matches!(self.weights, Weights::Ternary { .. }) {
            return Self::forward_many_i8(&[self], xs).pop().unwrap();
        }
        self.forward_batch_i8_scalar(xs)
    }

    fn forward_batch_i8_scalar(&self, xs: &[(Vec<i8>, f32)]) -> Vec<Vec<f32>> {
        match &self.weights {
            Weights::Ternary { q, scale } => {
                let bpr = self.in_dim / 4;
                let cols = self.rows_multi(xs.len(), |r, out| {
                    let row = &q[r * bpr..(r + 1) * bpr];
                    for (o, (x, s)) in out.iter_mut().zip(xs) {
                        *o = dot_ternary_i8(row, x) as f32 * (scale[r] / s);
                    }
                });
                transpose(cols, xs.len(), self.out_dim)
            }
            _ => {
                let deq: Vec<Vec<f32>> = xs
                    .iter()
                    .map(|(x, s)| x.iter().map(|&v| v as f32 / s).collect())
                    .collect();
                self.forward_batch(&deq)
            }
        }
    }

    /// Кілька тернарних шарів з тим самим входом (q/k/v, gate/up) за один паралельний прохід:
    /// активації готуються один раз, а потоки ділять між собою рядки всіх шарів разом —
    /// менше синхронізацій на токен і рівномірніше навантаження. Шари не тернарні або
    /// без AVX2 рахуються по одному.
    pub fn forward_many_i8(lins: &[&Linear], xs: &[(Vec<i8>, f32)]) -> Vec<Vec<Vec<f32>>> {
        #[cfg(target_arch = "x86_64")]
        if has_avx2()
            && lins
                .iter()
                .all(|l| matches!(l.weights, Weights::Ternary { .. }) && l.in_dim == lins[0].in_dim)
        {
            let perms: Vec<Vec<i8>> = xs.iter().map(|(x, _)| permute_for_avx2(x)).collect();
            let sums: Vec<i32> = perms
                .iter()
                .map(|p| p.iter().map(|&v| v as i32).sum())
                .collect();
            let t_n = xs.len();
            // Блоки по RB рядків пишуться прямо в спільні буфери (без Vec на рядок).
            const RB: usize = 16;
            let mut accs: Vec<Vec<i32>> =
                lins.iter().map(|l| vec![0i32; l.out_dim * t_n]).collect();
            let work: usize = lins.iter().map(|l| l.params()).sum::<usize>() * t_n;
            {
                let mut tasks: Vec<(&Linear, usize, &mut [i32])> = Vec::new();
                for (l, acc) in lins.iter().zip(accs.iter_mut()) {
                    for (b, ch) in acc.chunks_mut(RB * t_n).enumerate() {
                        tasks.push((l, b * RB, ch));
                    }
                }
                let run = |(l, r0, ch): (&Linear, usize, &mut [i32])| {
                    if let Weights::Ternary { q, .. } = &l.weights {
                        tern_rows_avx2(q, l.in_dim / 4, r0, ch.len() / t_n, xs, &perms, &sums, ch);
                    }
                };
                if work >= PAR_MIN_WORK {
                    tasks.into_par_iter().for_each(run);
                } else {
                    tasks.into_iter().for_each(run);
                }
            }
            return lins
                .iter()
                .zip(&accs)
                .map(|(l, acc)| {
                    let Weights::Ternary { scale, .. } = &l.weights else {
                        unreachable!()
                    };
                    xs.iter()
                        .enumerate()
                        .map(|(t, (_, s))| {
                            (0..l.out_dim)
                                .map(|r| acc[r * t_n + t] as f32 * (scale[r] / s))
                                .collect()
                        })
                        .collect()
                })
                .collect();
        }
        lins.iter().map(|l| l.forward_batch_i8_scalar(xs)).collect()
    }

    /// Для кожного рядка r заповнює out[t] (t — номер входу). Повертає [out_dim][t].
    fn rows_multi(&self, t: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) -> Vec<Vec<f32>> {
        let one = |r: usize| {
            let mut v = vec![0f32; t];
            f(r, &mut v);
            v
        };
        if self.params() * t >= PAR_MIN_WORK {
            (0..self.out_dim)
                .into_par_iter()
                .with_min_len(4)
                .map(one)
                .collect()
        } else {
            (0..self.out_dim).map(one).collect()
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
        if p == self.precision() && !matches!(self.weights, Weights::Gguf { .. }) {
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


// ---------- int4/int8-ваги × int8-активації (як Q4_0 × Q8_0 у llama.cpp) ----------

/// Активації, квантизовані до int8 блоками по 32 (свій масштаб на блок): x ≈ q · d.
pub struct ActQ8 {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
}

/// Квантизує вектор (довжина кратна 32) блоками по 32 до int8 у [-127, 127].
pub fn quantize_act_q8(x: &[f32]) -> ActQ8 {
    debug_assert_eq!(x.len() % GROUP, 0);
    let mut q = vec![0i8; x.len()];
    let mut d = Vec::with_capacity(x.len() / GROUP);
    for (xs, qs) in x.chunks(GROUP).zip(q.chunks_mut(GROUP)) {
        let max = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = max / 127.0;
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        for (o, v) in qs.iter_mut().zip(xs) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
        d.push(s);
    }
    ActQ8 { q, d }
}

/// Скалярний int4 × int8 (для CPU без AVX2 і для перевірки).
fn dot_q4_q8_scalar(q: &[u8], scale: &[f32], a: &ActQ8, g0: usize) -> f32 {
    let mut total = 0f32;
    for (g, s) in scale.iter().enumerate() {
        let bytes = &q[g * 16..g * 16 + 16];
        let xs = &a.q[(g0 + g) * GROUP..(g0 + g + 1) * GROUP];
        let mut acc = 0i32;
        for j in 0..16 {
            acc += ((bytes[j] & 0x0F) as i32 - 8) * xs[j] as i32
                + ((bytes[j] >> 4) as i32 - 8) * xs[j + 16] as i32;
        }
        total += s * a.d[g0 + g] * acc as f32;
    }
    total
}

fn dot_i8_q8_scalar(w: &[i8], a: &ActQ8) -> f32 {
    let mut total = 0f32;
    for (g, (ws, xs)) in w.chunks(GROUP).zip(a.q.chunks(GROUP)).enumerate() {
        let acc: i32 = ws.iter().zip(xs).map(|(&p, &q)| p as i32 * q as i32).sum();
        total += a.d[g] * acc as f32;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_sum_i8_pairs(
    w: std::arch::x86_64::__m256i,
    x: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // |w| (u8) × (x зі знаком w) (i8) → пари i16 → i32 → f32. Добутки ≤ 127·127, сума пари < 32767.
    let ax = _mm256_sign_epi8(w, w);
    let sy = _mm256_sign_epi8(x, w);
    let dot = _mm256_maddubs_epi16(ax, sy);
    _mm256_cvtepi32_ps(_mm256_madd_epi16(dot, _mm256_set1_epi16(1)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let mut out = [0f32; 8];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) };
    out.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_q8_avx2(q: &[u8], scale: &[f32], xq: &[i8], xd: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let m4 = _mm_set1_epi8(0x0F);
    let off = _mm256_set1_epi8(8);
    let mut acc = _mm256_setzero_ps();
    for g in 0..scale.len() {
        // SAFETY: q має 16 байтів на групу, xq — 32 значення на групу (перевірено викликачем).
        let b = unsafe { _mm_loadu_si128(q.as_ptr().add(g * 16) as *const __m128i) };
        let lo = _mm_and_si128(b, m4);
        let hi = _mm_and_si128(_mm_srli_epi16(b, 4), m4);
        let w = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), off);
        let x = unsafe { _mm256_loadu_si256(xq.as_ptr().add(g * 32) as *const __m256i) };
        let p = unsafe { mul_sum_i8_pairs(w, x) };
        acc = _mm256_add_ps(acc, _mm256_mul_ps(p, _mm256_set1_ps(scale[g] * xd[g])));
    }
    unsafe { hsum_ps(acc) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_q8_avx2(w: &[i8], xq: &[i8], xd: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    for g in 0..xd.len() {
        // SAFETY: w і xq мають по 32 значення на групу.
        let wv = unsafe { _mm256_loadu_si256(w.as_ptr().add(g * 32) as *const __m256i) };
        let x = unsafe { _mm256_loadu_si256(xq.as_ptr().add(g * 32) as *const __m256i) };
        let p = unsafe { mul_sum_i8_pairs(wv, x) };
        acc = _mm256_add_ps(acc, _mm256_mul_ps(p, _mm256_set1_ps(xd[g])));
    }
    unsafe { hsum_ps(acc) }
}

fn has_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FMA.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Рядок int4 × 4 входи одразу: група ваг розпаковується один раз (prefill і навчання).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_q8_x4(q: &[u8], scale: &[f32], a: [&ActQ8; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let m4 = _mm_set1_epi8(0x0F);
    let off = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];
    for g in 0..scale.len() {
        // SAFETY: 16 байтів ваг і 32 активації на групу (перевірено викликачем).
        let b = unsafe { _mm_loadu_si128(q.as_ptr().add(g * 16) as *const __m128i) };
        let lo = _mm_and_si128(b, m4);
        let hi = _mm_and_si128(_mm_srli_epi16(b, 4), m4);
        let w = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), off);
        let aw = _mm256_sign_epi8(w, w);
        for k in 0..4 {
            let x = unsafe { _mm256_loadu_si256(a[k].q.as_ptr().add(g * 32) as *const __m256i) };
            let sy = _mm256_sign_epi8(x, w);
            let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones));
            acc[k] = _mm256_fmadd_ps(p, _mm256_set1_ps(scale[g] * a[k].d[g]), acc[k]);
        }
    }
    let mut out = [0f32; 4];
    for k in 0..4 {
        out[k] = unsafe { hsum_ps(acc[k]) };
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_q8_x4(w: &[i8], a: [&ActQ8; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];
    for g in 0..w.len() / 32 {
        // SAFETY: по 32 значення на групу.
        let wv = unsafe { _mm256_loadu_si256(w.as_ptr().add(g * 32) as *const __m256i) };
        let aw = _mm256_sign_epi8(wv, wv);
        for k in 0..4 {
            let x = unsafe { _mm256_loadu_si256(a[k].q.as_ptr().add(g * 32) as *const __m256i) };
            let sy = _mm256_sign_epi8(x, wv);
            let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones));
            acc[k] = _mm256_fmadd_ps(p, _mm256_set1_ps(a[k].d[g]), acc[k]);
        }
    }
    let mut out = [0f32; 4];
    for k in 0..4 {
        out[k] = unsafe { hsum_ps(acc[k]) };
    }
    out
}

/// 4 рядки int4 × один вхід (генерація): вхід читається раз на 4 рядки, рядки
/// підкачуються наперед. Повертає 4 скалярні добутки (без масштабу рядка — він у групах).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_q8_r4(q: [&[u8]; 4], scale: [&[f32]; 4], a: &ActQ8) -> [f32; 4] {
    use std::arch::x86_64::*;
    let m4 = _mm_set1_epi8(0x0F);
    let off = _mm256_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];
    for g in 0..scale[0].len() {
        // SAFETY: 16 байтів ваг на групу в кожному рядку, 32 активації на групу.
        let x = unsafe { _mm256_loadu_si256(a.q.as_ptr().add(g * 32) as *const __m256i) };
        let xd = a.d[g];
        for r in 0..4 {
            _mm_prefetch::<_MM_HINT_T0>(q[r].as_ptr().wrapping_add(g * 16 + 256) as *const i8);
            let b = unsafe { _mm_loadu_si128(q[r].as_ptr().add(g * 16) as *const __m128i) };
            let lo = _mm_and_si128(b, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(b, 4), m4);
            let w = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), off);
            let p = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w)),
                ones,
            );
            acc[r] = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p),
                _mm256_set1_ps(scale[r][g] * xd),
                acc[r],
            );
        }
    }
    let mut out = [0f32; 4];
    for r in 0..4 {
        out[r] = unsafe { hsum_ps(acc[r]) };
    }
    out
}

/// 4 рядки int8 × один вхід (генерація).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_q8_r4(w: [&[i8]; 4], a: &ActQ8) -> [f32; 4] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); 4];
    for g in 0..a.d.len() {
        // SAFETY: по 32 значення на групу.
        let x = unsafe { _mm256_loadu_si256(a.q.as_ptr().add(g * 32) as *const __m256i) };
        let xd = _mm256_set1_ps(a.d[g]);
        for r in 0..4 {
            _mm_prefetch::<_MM_HINT_T0>(w[r].as_ptr().wrapping_add(g * 32 + 512) as *const i8);
            let wv = unsafe { _mm256_loadu_si256(w[r].as_ptr().add(g * 32) as *const __m256i) };
            let p = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(x, wv)),
                ones,
            );
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), xd, acc[r]);
        }
    }
    let mut out = [0f32; 4];
    for r in 0..4 {
        out[r] = unsafe { hsum_ps(acc[r]) };
    }
    out
}

/// Готує активації; багато входів — паралельно.
pub(crate) fn quantize_all<A: Send>(xs: &[Vec<f32>], f: impl Fn(&[f32]) -> A + Sync + Send) -> Vec<A> {
    if xs.len() >= 8 {
        xs.par_iter().map(|x| f(x)).collect()
    } else {
        xs.iter().map(|x| f(x)).collect()
    }
}

impl Linear {
    /// Чи підтримує шар множення на int8-активації ([`Linear::forward_batch_q8`]).
    pub fn supports_q8(&self) -> bool {
        match self.weights {
            Weights::Int4 { .. } | Weights::Int8 { .. } => self.in_dim % GROUP == 0,
            // Без AVX2 блоки GGUF розпаковуються у f32 (`forward_batch`).
            Weights::Gguf { .. } => has_fma(),
            _ => false,
        }
    }

    /// y = W x для int4/int8-ваг (зокрема з GGUF) з активаціями, квантизованими до int8 блоками по 32:
    /// цілочисельний добуток (на AVX2 — 32 множення за інструкцію). Для інших ваг — як `forward_batch`.
    pub fn forward_batch_q8(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if !self.supports_q8() {
            return self.forward_batch(xs);
        }
        if self.wants_q256() {
            return self.forward_q256(&quantize_all(xs, ActQ256::new));
        }
        self.forward_prequantized_q8(&quantize_all(xs, quantize_act_q8))
    }

    /// Чи потрібні шару активації з масштабом на 256 значень (GGUF Q4_K, Q5_K, Q6_K).
    pub(crate) fn wants_q256(&self) -> bool {
        matches!(self.weights, Weights::Gguf { format, .. } if format.is_k()) && has_fma()
    }

    /// y = W x для ваг GGUF Q4_K, Q5_K і Q6_K.
    pub(crate) fn forward_q256(&self, acts: &[ActQ256]) -> Vec<Vec<f32>> {
        #[cfg(target_arch = "x86_64")]
        if let (Weights::Gguf { data, format }, true) = (&self.weights, self.wants_q256()) {
            const RB: usize = 16;
            let (block, bytes) = format.layout();
            let row_bytes = self.in_dim / block * bytes;
            let mut res = Vec::with_capacity(acts.len());
            for acts in acts.chunks(crate::gguf_quant::MAX_INPUTS) {
                let t_n = acts.len();
                let mut acc = vec![0f32; self.out_dim * t_n];
                let run = |(c, out): (usize, &mut [f32])| {
                    let start = c * RB * row_bytes;
                    let rows = &data[start..start + out.len() / t_n * row_bytes];
                    // SAFETY: wants_q256() перевірив AVX2, FMA і F16C.
                    unsafe { crate::gguf_quant::k_rows(*format, rows, row_bytes, acts, out) }
                };
                if self.params() * t_n >= PAR_MIN_WORK {
                    acc.par_chunks_mut(RB * t_n).enumerate().for_each(run);
                } else {
                    acc.chunks_mut(RB * t_n).enumerate().for_each(run);
                }
                if t_n == 1 {
                    res.push(acc);
                } else {
                    res.par_extend((0..t_n).into_par_iter().map(|t| acc.iter().skip(t).step_by(t_n).copied().collect::<Vec<_>>()));
                }
            }
            return res;
        }
        unreachable!("wants_q256() не перевірено; входів {}", acts.len())
    }

    /// Ті самі ядра, коли кілька проєкцій мають спільні Q8-активації.
    pub(crate) fn forward_prequantized_q8(&self, acts: &[ActQ8]) -> Vec<Vec<f32>> {
        debug_assert!(self.supports_q8() && !self.wants_q256());
        let n = self.in_dim;
        let gpr = n / GROUP;
        let avx2 = has_avx2();
        let fma = has_fma();
        // Блоки: 16 рядків ваг × 4 входи, щоб і ваги, і активації лишались у кеші L1.
        let t_n = acts.len();
        if t_n == 0 {
            return Vec::new();
        }
        let row_block = |r: usize, ts: std::ops::Range<usize>, out: &mut [f32]| match &self.weights {
            #[cfg(target_arch = "x86_64")]
            Weights::Gguf { data, format } => {
                let (block, bytes) = format.layout();
                let row_bytes = n / block * bytes;
                let row = &data[r * row_bytes..(r + 1) * row_bytes];
                let acts = &acts[ts.clone()];
                // SAFETY: supports_q8() перевірив AVX2 і FMA; кожен вхід має in_dim значень.
                unsafe {
                    if let [a, b, c, d] = acts {
                        out[ts].copy_from_slice(&format.dot_q8(row, [a, b, c, d]));
                    } else {
                        for (o, a) in out[ts].iter_mut().zip(acts) {
                            [*o] = format.dot_q8(row, [a]);
                        }
                    }
                }
            }
            Weights::Int4 { q, scale } => {
                let (qr, sr) = (&q[r * gpr * 16..(r + 1) * gpr * 16], &scale[r * gpr..(r + 1) * gpr]);
                let mut t = ts.start;
                #[cfg(target_arch = "x86_64")]
                if fma {
                    while t + 4 <= ts.end {
                        // SAFETY: AVX2 і FMA перевірено під час виконання, розміри — за побудовою.
                        let o = unsafe { dot_q4_q8_x4(qr, sr, [&acts[t], &acts[t + 1], &acts[t + 2], &acts[t + 3]]) };
                        out[t..t + 4].copy_from_slice(&o);
                        t += 4;
                    }
                }
                for t in t..ts.end {
                    let a = &acts[t];
                    out[t] = if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        {
                            // SAFETY: AVX2 перевірено під час виконання, розміри — за побудовою.
                            unsafe { dot_q4_q8_avx2(qr, sr, &a.q, &a.d) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        dot_q4_q8_scalar(qr, sr, a, 0)
                    } else {
                        dot_q4_q8_scalar(qr, sr, a, 0)
                    };
                }
            }
            Weights::Int8 { q, scale } => {
                let wr = &q[r * n..(r + 1) * n];
                let mut t = ts.start;
                #[cfg(target_arch = "x86_64")]
                if fma {
                    while t + 4 <= ts.end {
                        // SAFETY: як вище.
                        let o = unsafe { dot_i8_q8_x4(wr, [&acts[t], &acts[t + 1], &acts[t + 2], &acts[t + 3]]) };
                        for k in 0..4 {
                            out[t + k] = o[k] * scale[r];
                        }
                        t += 4;
                    }
                }
                for t in t..ts.end {
                    let a = &acts[t];
                    let d = if avx2 {
                        #[cfg(target_arch = "x86_64")]
                        {
                            // SAFETY: як вище.
                            unsafe { dot_i8_q8_avx2(wr, &a.q, &a.d) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        dot_i8_q8_scalar(wr, a)
                    } else {
                        dot_i8_q8_scalar(wr, a)
                    };
                    out[t] = d * scale[r];
                }
            }
            _ => unreachable!(),
        };
        const RB: usize = 16;
        const TB: usize = 4;
        // Блок RB рядків пишеться прямо у спільний буфер [рядок][вхід] (без Vec на рядок).
        let mut acc = vec![0f32; self.out_dim * t_n];
        let block = |(c, chunk): (usize, &mut [f32])| {
            let r0 = c * RB;
            #[cfg(target_arch = "x86_64")]
            if t_n == 1 && fma && chunk.len() == RB && !matches!(self.weights, Weights::Gguf { .. }) {
                // Генерація: по 4 рядки на один вхід.
                let a = &acts[0];
                for i in (0..RB).step_by(4) {
                    let r = r0 + i;
                    // SAFETY: AVX2 і FMA перевірено під час виконання, розміри — за побудовою.
                    let o = match &self.weights {
                        Weights::Int4 { q, scale } => unsafe {
                            dot_q4_q8_r4(
                                std::array::from_fn(|k| {
                                    &q[(r + k) * gpr * 16..(r + k + 1) * gpr * 16]
                                }),
                                std::array::from_fn(|k| &scale[(r + k) * gpr..(r + k + 1) * gpr]),
                                a,
                            )
                        },
                        Weights::Int8 { q, scale } => {
                            let o = unsafe {
                                dot_i8_q8_r4(
                                    std::array::from_fn(|k| &q[(r + k) * n..(r + k + 1) * n]),
                                    a,
                                )
                            };
                            std::array::from_fn(|k| o[k] * scale[r + k])
                        }
                        _ => unreachable!(),
                    };
                    chunk[i..i + 4].copy_from_slice(&o);
                }
                return;
            }
            for t0 in (0..t_n).step_by(TB) {
                let ts = t0..(t0 + TB).min(t_n);
                for (i, o) in chunk.chunks_mut(t_n).enumerate() {
                    row_block(r0 + i, ts.clone(), o);
                }
            }
        };
        if self.params() * t_n >= PAR_MIN_WORK {
            acc.par_chunks_mut(RB * t_n).enumerate().for_each(block);
        } else {
            acc.chunks_mut(RB * t_n).enumerate().for_each(block);
        }
        (0..t_n)
            .map(|t| (0..self.out_dim).map(|r| acc[r * t_n + t]).collect())
            .collect()
    }

    /// Рядок ваг r у f32 (наприклад, ембедінг із квантизованої спільної матриці `lm_head`).
    pub fn row_f32(&self, r: usize) -> Vec<f32> {
        let n = self.in_dim;
        match &self.weights {
            Weights::F32(w) => w[r * n..(r + 1) * n].to_vec(),
            _ => {
                let mut v = vec![0f32; n];
                self.decode_row_range(r, 0, &mut v);
                v
            }
        }
    }

    /// Розпаковує ваги рядка r у стовпцях c0..c0 + out.len() у f32.
    pub fn decode_row_range(&self, r: usize, c0: usize, out: &mut [f32]) {
        let n = self.in_dim;
        let base = r * n + c0;
        match &self.weights {
            Weights::Gguf { data, format } => {
                let (block, bytes) = format.layout();
                let mut decoded = [0.0; 256];
                let mut offset = base;
                let mut output = out;
                while !output.is_empty() {
                    let pos = offset / block * bytes;
                    format.decode(&data[pos..pos + bytes], &mut decoded[..block]);
                    let start = offset % block;
                    let count = output.len().min(block - start);
                    output[..count].copy_from_slice(&decoded[start..start + count]);
                    output = &mut output[count..];
                    offset += count;
                }
            }
            Weights::F32(w) => out.copy_from_slice(&w[base..base + out.len()]),
            Weights::F64(w) => out.iter_mut().zip(&w[base..]).for_each(|(o, v)| *o = *v as f32),
            Weights::Bf16(w) => out.iter_mut().zip(&w[base..]).for_each(|(o, v)| *o = bf16_to_f32(*v)),
            Weights::F16(w) => out.iter_mut().zip(&w[base..]).for_each(|(o, v)| *o = f16::from_bits(*v).to_f32()),
            Weights::Int8 { q, scale } => {
                let s = scale[r];
                out.iter_mut().zip(&q[base..]).for_each(|(o, v)| *o = *v as f32 * s);
            }
            Weights::Int4 { q, scale } if c0 % GROUP == 0 && out.len() % GROUP == 0 => {
                let g0 = base / GROUP;
                for (gi, o) in out.chunks_exact_mut(GROUP).enumerate() {
                    let g = g0 + gi;
                    let s = scale[g];
                    let bytes = &q[g * 16..g * 16 + 16];
                    for j in 0..16 {
                        o[j] = ((bytes[j] & 0x0F) as f32 - 8.0) * s;
                        o[j + 16] = ((bytes[j] >> 4) as f32 - 8.0) * s;
                    }
                }
            }
            _ => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = self.weight(base + i);
                }
            }
        }
    }

    /// dx = Wᵀ·dy для кількох векторів (зворотний прохід крізь заморожений шар).
    /// Блоками: стовпці ваг ділять потоки, рядки розпаковуються панелями по 32, а частина
    /// акумулятора кожного входу лишається в L1. Пам'ять під f32-копію ваг не потрібна.
    pub fn backward_input(&self, dys: &[Vec<f32>]) -> Vec<Vec<f32>> {
        const CB: usize = 256;
        const RP: usize = 32;
        let n = self.in_dim;
        let t_n = dys.len();
        let nb = n.div_ceil(CB);
        let blocks: Vec<Vec<f32>> = (0..nb)
            .into_par_iter()
            .map(|cb| {
                let c0 = cb * CB;
                let w = CB.min(n - c0);
                let mut acc = vec![0f32; t_n * w];
                let mut panel = vec![0f32; RP * w];
                for r0 in (0..self.out_dim).step_by(RP) {
                    let rows = RP.min(self.out_dim - r0);
                    for i in 0..rows {
                        self.decode_row_range(r0 + i, c0, &mut panel[i * w..(i + 1) * w]);
                    }
                    for (t, dy) in dys.iter().enumerate() {
                        let a = &mut acc[t * w..(t + 1) * w];
                        for i in 0..rows {
                            let g = dy[r0 + i];
                            if g != 0.0 {
                                for (x, p) in a.iter_mut().zip(&panel[i * w..(i + 1) * w]) {
                                    *x += g * p;
                                }
                            }
                        }
                    }
                }
                acc
            })
            .collect();
        let mut out = vec![vec![0f32; n]; t_n];
        for (cb, acc) in blocks.iter().enumerate() {
            let c0 = cb * CB;
            let w = CB.min(n - c0);
            for (t, o) in out.iter_mut().enumerate() {
                o[c0..c0 + w].copy_from_slice(&acc[t * w..(t + 1) * w]);
            }
        }
        out
    }

    /// Квантизований шар int8/int4 з рядків, які дає `row(r, buf)` (наприклад, читає bf16 з файлу).
    /// Будується пострічково й паралельно: повна f32-копія матриці не потрібна.
    pub fn quantize_rows(
        in_dim: usize,
        out_dim: usize,
        p: Precision,
        row: impl Fn(usize, &mut [f32]) + Sync,
    ) -> anyhow::Result<Linear> {
        anyhow::ensure!(in_dim % GROUP == 0, "in_dim {in_dim} не кратний {GROUP}");
        let weights = match p {
            Precision::Int8 => {
                let mut q: Vec<i8> = crate::cpu::zeroed_vec(in_dim * out_dim);
                let mut scale = vec![0f32; out_dim];
                q.par_chunks_mut(in_dim)
                    .zip(scale.par_iter_mut())
                    .enumerate()
                    .for_each_init(
                        || vec![0f32; in_dim],
                        |buf, (r, (qr, s))| {
                            row(r, buf);
                            let max = buf.iter().fold(0f32, |m, v| m.max(v.abs()));
                            *s = if max == 0.0 { 1.0 } else { max / 127.0 };
                            for (o, v) in qr.iter_mut().zip(buf.iter()) {
                                *o = (v / *s).round().clamp(-127.0, 127.0) as i8;
                            }
                        },
                    );
                Weights::Int8 { q: q.into(), scale: scale.into() }
            }
            Precision::Int4 => {
                let gpr = in_dim / GROUP;
                // Кожен байт групи записується нижче (обидві половини), тож початкові нулі не важливі.
                let mut q: Vec<u8> = crate::cpu::zeroed_vec(out_dim * gpr * 16);
                let mut scale = vec![0f32; out_dim * gpr];
                q.par_chunks_mut(gpr * 16)
                    .zip(scale.par_chunks_mut(gpr))
                    .enumerate()
                    .for_each_init(
                        || vec![0f32; in_dim],
                        |buf, (r, (qr, sr))| {
                            row(r, buf);
                            for (g, vals) in buf.chunks(GROUP).enumerate() {
                                let s = best_int4_scale(vals);
                                sr[g] = s;
                                for (k, v) in vals.iter().enumerate() {
                                    let nib = ((v / s).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                                    let b = &mut qr[g * 16 + k % 16];
                                    *b = if k < 16 { (*b & 0xF0) | nib } else { (*b & 0x0F) | (nib << 4) };
                                }
                            }
                        },
                    );
                Weights::Int4 { q: q.into(), scale: scale.into() }
            }
            _ => anyhow::bail!("quantize_rows: лише int8 або int4"),
        };
        Linear::from_raw(in_dim, out_dim, weights)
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

    /// Генерація (один вхід, ядра на 4 рядки) дає те саме, що й пакетний шлях.
    #[test]
    fn q8_single_input_matches_batch() {
        let (rows, cols) = (52, 256);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * 0.1)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 31 % 97) as f32 - 48.0) / 50.0)
            .collect();
        for p in [Precision::Int8, Precision::Int4] {
            let l = Linear::from_weights(cols, rows, w.clone()).quantized(p);
            assert!(l.supports_q8());
            let one = l.forward_batch_q8(&[x.clone()]).pop().unwrap();
            let two = l.forward_batch_q8(&[x.clone(), x.clone()]);
            let d = one
                .iter()
                .zip(&two[0])
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(d < 1e-4, "{p:?}: {d}");
        }
    }

    /// AVX2-ядро (усі варіанти: 4 рядки × 1 вхід, 2 × 4, 1 × 4, 1 × 1, хвіст рядка)
    /// і спільний прохід кількох шарів дають точно ті самі цілі суми, що й скалярне.
    #[test]
    fn ternary_avx2_kernel_matches_scalar() {
        for (rows, cols) in [(37, 384), (16, 448), (5, 64)] {
            let mk = |seed: usize| {
                Linear::ternary_from_fn(
                    cols,
                    rows,
                    (0..rows).map(|r| 0.01 * (r + 1) as f32).collect(),
                    move |r, c| {
                        let h =
                            ((r * 7919 + c * 31 + seed) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        ((h >> 33) % 3) as i8 - 1
                    },
                )
                .unwrap()
            };
            let (a, b) = (mk(1), mk(2));
            for t_n in [1, 2, 3, 4, 5, 7, 9] {
                let xs: Vec<(Vec<i8>, f32)> = (0..t_n)
                    .map(|t| {
                        (
                            (0..cols)
                                .map(|c| (((c * 37 + t * 101) % 256) as i32 - 128) as i8)
                                .collect(),
                            3.0,
                        )
                    })
                    .collect();
                let many = Linear::forward_many_i8(&[&a, &b], &xs);
                for (l, got) in [&a, &b].iter().zip(&many) {
                    let want = l.forward_batch_i8_scalar(&xs);
                    assert_eq!(got, &want, "{rows}×{cols}, входів {t_n}");
                    assert_eq!(&l.forward_batch_i8(&xs), &want);
                }
            }
        }
    }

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

    /// Цілочисельні ядра GGUF дають те саме, що й розпакування блоків у f32.
    #[test]
    fn gguf_q8_kernels_match_decoded_blocks() {
        let (cols, rows) = (512, 19);
        let mut rng = Rng::new(7);
        // Цілі входи в межах int8 з найбільшим 127 у кожному блоці з 32: квантизація їх не змінює,
        // тож лишається тільки похибка самих ядер. Крайні значення перевіряють і переповнення i16.
        let xs: Vec<Vec<f32>> = (0..40).map(|t| {
            rng.normal_vec(cols, 60.0).iter().enumerate()
                .map(|(i, v)| if t == 0 || i % GROUP == 0 { 127.0 } else { v.round().clamp(-127.0, 127.0) })
                .collect()
        }).collect();
        for format in [GgufQuant::Q4_0, GgufQuant::Q8_0, GgufQuant::Q4K, GgufQuant::Q5K, GgufQuant::Q6K] {
            let (block, bytes) = format.layout();
            let mut data: Vec<u8> = (0..rows * cols / block * bytes).map(|i| (i * i * 31 + i * 131 + 101) as u8).collect();
            for (i, b) in data.chunks_exact_mut(bytes).enumerate() {
                let scale = half::f16::from_f32(0.01 + i as f32 * 1e-3).to_le_bytes();
                match format {
                    GgufQuant::Q4_0 | GgufQuant::Q8_0 => b[..2].copy_from_slice(&scale),
                    GgufQuant::Q4K | GgufQuant::Q5K => {
                        b[..2].copy_from_slice(&scale);
                        b[2..4].copy_from_slice(&scale);
                    }
                    GgufQuant::Q6K => b[208..].copy_from_slice(&scale),
                }
            }
            let l = Linear::from_raw(cols, rows, Weights::Gguf { data: data.into(), format }).unwrap();
            let want = l.forward_batch(&xs);
            // 40 входів: кілька викликів ядра; 5: ядро на 4 входи й хвіст (або панель рядків);
            // 2 і 1: рядок за рядком, як під час генерації.
            for n in [40, 5, 2, 1] {
                for (g, w) in l.forward_batch_q8(&xs[..n]).iter().zip(&want) {
                    assert!(rel_err(w, g) < 1e-5, "{format:?}, входів {n}: {}", rel_err(w, g));
                }
            }
        }
    }

    #[test]
    fn q8_kernels_match_dequantized() {
        let mut rng = Rng::new(5);
        let l = Linear::new(128, 40, &mut rng);
        let xs: Vec<Vec<f32>> = (0..7).map(|_| rng.normal_vec(128, 1.0)).collect();
        for p in [Precision::Int8, Precision::Int4] {
            let q = l.quantized(p);
            let want = q.forward_batch(&xs);
            let got = q.forward_batch_q8(&xs);
            for (a, b) in got.iter().zip(&want) {
                assert!(rel_err(b, a) < 0.02, "{p:?}: {}", rel_err(b, a));
            }
            // Пострічкова квантизація дає ті самі ваги, що й quantized().
            let w = l.weights_f32();
            let r = Linear::quantize_rows(128, 40, p, |r, buf| buf.copy_from_slice(&w[r * 128..(r + 1) * 128])).unwrap();
            assert_eq!(r.weights_f32(), q.weights_f32());
            assert_eq!(r.row_f32(3), q.weights_f32()[3 * 128..4 * 128].to_vec());
            // dx = Wᵀ dy
            let dy = rng.normal_vec(40, 1.0);
            let dx = q.backward_input(std::slice::from_ref(&dy));
            let wf = q.weights_f32();
            for c in [0usize, 17, 127] {
                let e: f32 = (0..40).map(|r| wf[r * 128 + c] * dy[r]).sum();
                assert!((dx[0][c] - e).abs() < 1e-3);
            }
        }
    }
}

fn transpose(cols: Vec<Vec<f32>>, t: usize, out_dim: usize) -> Vec<Vec<f32>> {
    let mut res = vec![vec![0f32; out_dim]; t];
    for (r, col) in cols.iter().enumerate() {
        for (i, v) in col.iter().enumerate() {
            res[i][r] = *v;
        }
    }
    res
}
