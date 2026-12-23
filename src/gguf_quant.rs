//! Block layouts for the GGML types stored in GGUF.
use half::f16;

#[cfg(target_arch = "x86_64")]
use crate::quant::ActQ8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufQuant {
    Q4_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

/// 6-бітні масштаби й зсуви восьми груп блоку Q4_K або Q5_K.
#[inline(always)]
fn k_scales(packed: &[u8]) -> ([u8; 8], [u8; 8]) {
    let word = |at: usize| u32::from_le_bytes([packed[at], packed[at + 1], packed[at + 2], packed[at + 3]]);
    let (s, m, both) = (word(0), word(4), word(8));
    const LOW6: u32 = 0x3f3f_3f3f;
    const LOW4: u32 = 0x0f0f_0f0f;
    const TOP2: u32 = 0x3030_3030;
    let join = |a: u32, b: u32| (a as u64 | (b as u64) << 32).to_le_bytes();
    (
        join(s & LOW6, (both & LOW4) | ((s >> 2) & TOP2)),
        join(m & LOW6, ((both >> 4) & LOW4) | ((m >> 2) & TOP2)),
    )
}

impl GgufQuant {
    pub(crate) fn layout(self) -> (usize, usize) {
        match self {
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
        }
    }

    pub(crate) fn decode(self, block: &[u8], output: &mut [f32]) {
        let half = |offset| f16::from_bits(u16::from_le_bytes([block[offset], block[offset + 1]])).to_f32();
        match self {
            Self::Q4_0 => {
                let scale = half(0);
                for (i, &q) in block[2..].iter().enumerate() {
                    output[i] = scale * ((q & 15) as f32 - 8.0);
                    output[i + 16] = scale * ((q >> 4) as f32 - 8.0);
                }
            }
            Self::Q8_0 => {
                let scale = half(0);
                for (dst, &q) in output.iter_mut().zip(&block[2..]) {
                    *dst = scale * (q as i8) as f32;
                }
            }
            Self::Q4K | Self::Q5K => {
                let d = half(0);
                let dmin = half(2);
                let (scales, mins) = k_scales(&block[4..16]);
                let high_bits = self == Self::Q5K;
                let low = &block[if high_bits { 48 } else { 16 }..];
                for (group, dst) in output.chunks_exact_mut(32).enumerate() {
                    let factor = d * scales[group] as f32;
                    let offset = dmin * mins[group] as f32;
                    for (i, entry) in dst.iter_mut().enumerate() {
                        let packed = low[group / 2 * 32 + i];
                        let nibble = (packed >> (group % 2 * 4)) & 15;
                        let high = if high_bits { ((block[16 + i] >> group) & 1) << 4 } else { 0 };
                        *entry = factor * (nibble | high) as f32 - offset;
                    }
                }
            }
            Self::Q6K => {
                let d = half(208);
                for (group, dst) in output.chunks_exact_mut(32).enumerate() {
                    let part = group % 4;
                    let chunk = group / 4;
                    for (i, entry) in dst.iter_mut().enumerate() {
                        let low = (block[chunk * 64 + part % 2 * 32 + i] >> (part / 2 * 4)) & 15;
                        let high = (block[128 + chunk * 32 + i] >> (part * 2)) & 3;
                        let scale = block[192 + group * 2 + i / 16] as i8;
                        *entry = d * scale as f32 * ((low | (high << 4)) as f32 - 32.0);
                    }
                }
            }
        }
    }
}

impl GgufQuant {
    /// Формати із суперблоками по 256 ваг.
    pub(crate) fn is_k(self) -> bool {
        matches!(self, Self::Q4K | Self::Q5K | Self::Q6K)
    }
}

/// Активації для форматів Q4_K, Q5_K і Q6_K: int8 з одним масштабом на суперблок (256 значень),
/// як Q8_K у llama.cpp. Тоді весь суперблок множиться в цілих числах.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct ActQ256 {
    q: Vec<i8>,
    d: Vec<f32>,
    /// Σq кожних 16 і кожних 32 значень: внесок зсуву ваг.
    sum16: Vec<i16>,
    sum32: Vec<i16>,
}

impl ActQ256 {
    pub(crate) fn new(x: &[f32]) -> Self {
        assert_eq!(x.len() % 256, 0);
        let mut q = vec![0i8; x.len()];
        let mut d = Vec::with_capacity(x.len() / 256);
        for (xs, qs) in x.chunks_exact(256).zip(q.chunks_exact_mut(256)) {
            let mut peak = [0f32; 16];
            for v in xs.chunks_exact(16) {
                for i in 0..16 {
                    peak[i] = peak[i].max(v[i].abs());
                }
            }
            let max = peak.iter().fold(0f32, |m, &v| m.max(v));
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            for (o, v) in qs.iter_mut().zip(xs) {
                *o = (v * inv).round_ties_even() as i32 as i8;
            }
            d.push(max / 127.0);
        }
        let sums = |n: usize| q.chunks_exact(n).map(|c| c.iter().map(|&v| v as i16).sum()).collect();
        let (sum16, sum32) = (sums(16), sums(32));
        ActQ256 { q, d, sum16, sum32 }
    }
}

/// Скільки рядків ваг розпаковується й множиться разом, коли входів кілька.
#[cfg(target_arch = "x86_64")]
pub(crate) const PANEL: usize = 8;
/// Від скількох входів розпакування панелі окуповується.
#[cfg(target_arch = "x86_64")]
const PANEL_MIN_INPUTS: usize = 3;

/// Суперблок восьми рядків: по 4 сусідні ваги кожного рядка в кожному 32-байтовому кроці.
#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct Panel {
    w: [[u8; 32]; 64],
    /// Множники кожних 16 ваг (4 кроків), двічі поспіль для кожного рядка.
    scale: [[i16; 16]; 16],
    /// Зсуви: пари сусідніх груп для кожного рядка (Q4_K і Q5_K — 4 пари, Q6_K — 8).
    min: [[i16; 16]; 8],
    d: [f32; 8],
    dmin: [f32; 8],
}

/// Рядки ваг `rows` × входи `acts`: `out[r · acts.len() + t]`. Кілька входів рахуються панелями
/// по 8 рядків, розпакованими в кеш L1 на місці, без другої копії ваг у пам'яті; один вхід
/// (генерація) — рядок за рядком прямо з файлу.
///
/// # Safety
/// Потрібні AVX2, FMA і F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn k_rows(format: GgufQuant, rows: &[u8], row_bytes: usize, acts: &[ActQ256], out: &mut [f32]) {
    let t_n = acts.len();
    let blocks = row_bytes / format.layout().1;
    assert!(rows.len() == row_bytes * (out.len() / t_n) && row_bytes.is_multiple_of(format.layout().1));
    assert!(acts.iter().all(|a| a.d.len() == blocks));
    // SAFETY: можливості процесора гарантує викликач, розміри перевірено вище.
    unsafe {
        if t_n < PANEL_MIN_INPUTS {
            for (row, out) in rows.chunks_exact(row_bytes).zip(out.chunks_exact_mut(t_n)) {
                for (o, a) in out.iter_mut().zip(acts) {
                    *o = match format {
                        GgufQuant::Q4K => k_dot::<4>(row, a),
                        GgufQuant::Q5K => k_dot::<5>(row, a),
                        _ => k_dot::<6>(row, a),
                    };
                }
            }
            return;
        }
        for (rows, out) in rows.chunks(PANEL * row_bytes).zip(out.chunks_mut(PANEL * t_n)) {
            match format {
                GgufQuant::Q4K => k_panel::<4, 8>(rows, row_bytes, acts, out),
                GgufQuant::Q5K => k_panel::<5, 4>(rows, row_bytes, acts, out),
                _ => k_panel::<6, 2>(rows, row_bytes, acts, out),
            }
        }
    }
}

/// Зсуви частин блоку: молодші півбайти, старші біти.
#[cfg(target_arch = "x86_64")]
const fn k_parts(bits: usize) -> (usize, usize) {
    match bits {
        4 => (16, 0),
        5 => (48, 16),
        _ => (0, 128),
    }
}

/// Ваги групи `g` (32 значення) без знаку: 0..=15, 0..=31 або 0..=63.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn k_group<const BITS: usize>(block: *const u8, g: usize) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let (low_at, high_at) = k_parts(BITS);
    // SAFETY: зсуви лежать у блоці за його розміткою.
    let load = |at: usize| unsafe { _mm256_loadu_si256(block.add(at) as *const __m256i) };
    let m4 = _mm256_set1_epi8(15);
    let nibble = |v, high: bool| _mm256_and_si256(if high { _mm256_srli_epi16::<4>(v) } else { v }, m4);
    match BITS {
        4 | 5 => {
            let w = nibble(load(low_at + g / 2 * 32), g % 2 == 1);
            if BITS == 4 {
                return w;
            }
            let bit = _mm256_set1_epi8((1u8 << g) as i8);
            let set = _mm256_cmpeq_epi8(_mm256_and_si256(load(high_at), bit), bit);
            _mm256_or_si256(w, _mm256_and_si256(set, _mm256_set1_epi8(16)))
        }
        _ => {
            let (chunk, part) = (g / 4, g % 4);
            let w = nibble(load(low_at + chunk * 64 + part % 2 * 32), part >= 2);
            let high = _mm256_srl_epi16(load(high_at + chunk * 32), _mm_cvtsi32_si128(part as i32 * 2));
            _mm256_or_si256(w, _mm256_slli_epi16::<4>(_mm256_and_si256(high, _mm256_set1_epi8(3))))
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "f16c")]
unsafe fn half_at(p: *const u8) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: викликач дає адресу двох байтів у блоці.
    let bits = unsafe { (p as *const u16).read_unaligned() };
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// Рядок × один вхід. Переходить до дробових чисел раз на суперблок.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn k_dot<const BITS: usize>(row: &[u8], a: &ActQ256) -> f32 {
    use std::arch::x86_64::*;
    let bytes = row.len() / a.d.len();
    let mut acc = _mm256_setzero_ps();
    let mut offset = _mm_setzero_ps();
    for (b, block) in row.chunks_exact(bytes).enumerate() {
        let block = block.as_ptr();
        // SAFETY: усі читання в межах блоку та 256 активацій суперблоку b; підкачка за кінець безпечна.
        unsafe {
            for line in 0..bytes.div_ceil(64) {
                _mm_prefetch::<_MM_HINT_T0>(block.wrapping_add(PREFETCH + line * 64) as *const i8);
            }
            let x = a.q.as_ptr().add(b * 256);
            let mut sum = _mm256_setzero_si256();
            if BITS == 6 {
                let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(block.add(192) as *const __m128i));
                let sums = _mm256_loadu_si256(a.sum16.as_ptr().add(b * 16) as *const __m256i);
                // Ваги зберігаються зі зсувом 32.
                sum = _mm256_sub_epi32(sum, _mm256_slli_epi32::<5>(_mm256_madd_epi16(scales, sums)));
                for g in 0..8 {
                    let p = _mm256_maddubs_epi16(k_group::<BITS>(block, g), _mm256_loadu_si256(x.add(g * 32) as *const __m256i));
                    let at = block.add(192 + g * 2) as *const i8;
                    let scale = _mm256_set_m128i(_mm_set1_epi16(*at.add(1) as i16), _mm_set1_epi16(*at as i16));
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(p, scale));
                }
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(half_at(block.add(208)) * a.d[b]), acc);
            } else {
                let (scales, mins) = k_scales(std::slice::from_raw_parts(block.add(4), 12));
                let widen = |v: [u8; 8]| _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(v)));
                let sums = _mm_loadu_si128(a.sum32.as_ptr().add(b * 8) as *const __m128i);
                offset = _mm_fmadd_ps(
                    _mm_cvtepi32_ps(_mm_madd_epi16(widen(mins), sums)),
                    _mm_set1_ps(half_at(block.add(2)) * a.d[b]),
                    offset,
                );
                let scales = _mm256_broadcastsi128_si256(widen(scales));
                for g in 0..8 {
                    let p = _mm256_maddubs_epi16(k_group::<BITS>(block, g), _mm256_loadu_si256(x.add(g * 32) as *const __m256i));
                    // Обидва байти множника групи g в усіх 16 лінійках.
                    let scale = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((g * 0x0202 + 0x0100) as i16));
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(p, scale));
                }
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(half_at(block) * a.d[b]), acc);
            }
        }
    }
    // SAFETY: AVX2 увімкнено.
    unsafe { hsum_ps(_mm256_sub_ps(acc, _mm256_zextps128_ps256(offset))) }
}

/// Наскільки наперед підкачувати ваги, байтів. На MamayLM 12B (4 ядра) 2048 дає ~270–310 мс
/// на токен, 512 — ~340 мс, без підкачки — ~410 мс.
#[cfg(target_arch = "x86_64")]
const PREFETCH: usize = 2048;

/// До 8 рядків × усі входи. `STEPS` — скільки добутків по 4 ваги вміщає сума i16:
/// 15·127·2·8, 31·127·2·4 і 63·127·2·2 менші за 32768.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn k_panel<const BITS: usize, const STEPS: usize>(rows: &[u8], row_bytes: usize, acts: &[ActQ256], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let t_n = acts.len();
    let n = rows.len() / row_bytes;
    let blocks = acts[0].d.len();
    let bytes = row_bytes / blocks;
    // SAFETY: масив чисел, нулі — коректне значення.
    let mut p: Panel = unsafe { std::mem::zeroed() };
    let mut acc = [_mm256_setzero_ps(); MAX_INPUTS];
    assert!(t_n <= MAX_INPUTS && n <= PANEL);
    for b in 0..blocks {
        // SAFETY: блоки лежать у рядках, а активації мають 256 значень на суперблок.
        unsafe {
            unpack_panel::<BITS>(&mut p, std::array::from_fn(|r| rows[r.min(n - 1) * row_bytes + b * bytes..].as_ptr()));
            let vec = |v: &[i16; 16]| _mm256_load_si256(v.as_ptr() as *const __m256i);
            let (d, dmin) = (_mm256_load_ps(p.d.as_ptr()), _mm256_load_ps(p.dmin.as_ptr()));
            for (a, acc) in acts.iter().zip(&mut acc) {
                let x = a.q.as_ptr().add(b * 256) as *const i32;
                let mut sum = _mm256_setzero_si256();
                let mut s = 0;
                while s < 64 {
                    let mut part = _mm256_setzero_si256();
                    for k in s..s + STEPS {
                        let w = _mm256_load_si256(p.w[k].as_ptr() as *const __m256i);
                        part = _mm256_add_epi16(part, _mm256_maddubs_epi16(w, _mm256_set1_epi32(x.add(k).read_unaligned())));
                    }
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(part, vec(&p.scale[s / 4])));
                    s += STEPS;
                }
                let (sums, pairs) = if BITS == 6 { (&a.sum16, 8) } else { (&a.sum32, 4) };
                let sums = sums.as_ptr().add(b * pairs * 2) as *const i32;
                let mut off = _mm256_setzero_si256();
                for k in 0..pairs {
                    off = _mm256_add_epi32(off, _mm256_madd_epi16(vec(&p.min[k]), _mm256_set1_epi32(sums.add(k).read_unaligned())));
                }
                let y = _mm256_fmsub_ps(_mm256_cvtepi32_ps(sum), d, _mm256_mul_ps(_mm256_cvtepi32_ps(off), dmin));
                *acc = _mm256_fmadd_ps(y, _mm256_set1_ps(a.d[b]), *acc);
            }
        }
    }
    for (t, acc) in acc[..t_n].iter().enumerate() {
        let mut lanes = [0f32; PANEL];
        // SAFETY: у lanes рівно 8 значень f32.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), *acc) };
        for (r, v) in lanes[..n].iter().enumerate() {
            out[r * t_n + t] = *v;
        }
    }
}

/// Найбільше входів за один виклик [`k_rows`]: їхні суперблоки разом із панеллю ще вміщаються в L1.
#[cfg(target_arch = "x86_64")]
pub(crate) const MAX_INPUTS: usize = 32;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn unpack_panel<const BITS: usize>(p: &mut Panel, blocks: [*const u8; PANEL]) {
    use std::arch::x86_64::*;
    for (r, &block) in blocks.iter().enumerate() {
        // SAFETY: читання в межах блоку за його розміткою.
        unsafe {
            let (scales, mins): ([i16; 16], [i16; 16]) = if BITS == 6 {
                let s = std::array::from_fn(|i| *block.add(192 + i) as i8 as i16);
                p.d[r] = half_at(block.add(208));
                p.dmin[r] = p.d[r] * 32.0;
                (s, s)
            } else {
                let (s, m) = k_scales(std::slice::from_raw_parts(block.add(4), 12));
                p.d[r] = half_at(block);
                p.dmin[r] = half_at(block.add(2));
                (std::array::from_fn(|i| s[i / 2] as i16), std::array::from_fn(|i| if i < 8 { m[i] as i16 } else { 0 }))
            };
            for i in 0..16 {
                p.scale[i][r * 2] = scales[i];
                p.scale[i][r * 2 + 1] = scales[i];
                p.min[i / 2][r * 2 + i % 2] = mins[i];
            }
        }
    }
    for g in 0..8 {
        // SAFETY: як вище; w[g · 8..g · 8 + 8] вирівняні по 32 байти. Транспонування 8 × 8 слів по 4 ваги.
        unsafe {
            let v: [__m256i; 8] = std::array::from_fn(|r| k_group::<BITS>(blocks[r], g));
            let a: [__m256i; 8] = std::array::from_fn(|i| {
                let (x, y) = (v[i / 2 * 2], v[i / 2 * 2 + 1]);
                if i % 2 == 0 { _mm256_unpacklo_epi32(x, y) } else { _mm256_unpackhi_epi32(x, y) }
            });
            for half in 0..2 {
                let (a, b, c, d) = (a[half], a[2 + half], a[4 + half], a[6 + half]);
                let (lo, hi) = (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
                let (lo2, hi2) = (_mm256_unpacklo_epi64(c, d), _mm256_unpackhi_epi64(c, d));
                let mut put = |k: usize, v| _mm256_store_si256(p.w[g * 8 + k].as_mut_ptr() as *mut __m256i, v);
                put(half * 2, _mm256_permute2x128_si256::<0x20>(lo, lo2));
                put(half * 2 + 1, _mm256_permute2x128_si256::<0x20>(hi, hi2));
                put(half * 2 + 4, _mm256_permute2x128_si256::<0x31>(lo, lo2));
                put(half * 2 + 5, _mm256_permute2x128_si256::<0x31>(hi, hi2));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl GgufQuant {
    /// Рядок ваг Q4_0 або Q8_0 × T входів, квантизованих до int8 блоками по 32.
    /// Формати Q4_K, Q5_K і Q6_K рахує [`k_rows`].
    ///
    /// # Safety
    /// Потрібні AVX2 і FMA. `row` складається з цілих блоків, а кожен вхід має стільки ж значень.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dot_q8<const T: usize>(self, row: &[u8], acts: [&ActQ8; T]) -> [f32; T] {
        use std::arch::x86_64::*;
        let (size, bytes) = self.layout();
        debug_assert!(row.len().is_multiple_of(bytes) && acts.iter().all(|a| a.q.len() == row.len() / bytes * size));
        debug_assert!(!self.is_k());
        let ones = _mm256_set1_epi16(1);
        let m4 = _mm256_set1_epi8(15);
        let mut acc = [_mm256_setzero_ps(); T];
        for (b, block) in row.chunks_exact(bytes).enumerate() {
            let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
            // SAFETY: блок Q8_0 має 32 байти ваг після масштабу, Q4_0 — 16.
            let w = unsafe {
                if self == Self::Q8_0 {
                    _mm256_loadu_si256(block[2..34].as_ptr() as *const __m256i)
                } else {
                    let q = _mm_loadu_si128(block[2..18].as_ptr() as *const __m128i);
                    let q = _mm256_set_m128i(_mm_srli_epi16::<4>(q), q);
                    _mm256_sub_epi8(_mm256_and_si256(q, m4), _mm256_set1_epi8(8))
                }
            };
            let abs = _mm256_sign_epi8(w, w);
            for (t, a) in acts.iter().enumerate() {
                // SAFETY: b — номер групи з 32 активацій у межах входу.
                let x = unsafe { _mm256_loadu_si256(a.q.as_ptr().add(b * 32) as *const __m256i) };
                let p = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(x, w));
                let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
                acc[t] = _mm256_fmadd_ps(p, _mm256_set1_ps(d * a.d[b]), acc[t]);
            }
        }
        std::array::from_fn(|t| {
            let mut lanes = [0f32; 8];
            // SAFETY: у lanes рівно 8 значень f32.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc[t]) };
            lanes.iter().sum::<f32>()
        })
    }
}

#[cfg(all(test, feature = "train"))]
mod tests {
    use super::*;
    use candle_core::{quantized::{GgmlDType, QStorage, QTensor}, Device};
    use std::borrow::Cow;

    #[test]
    fn gguf_blocks_match_ggml_reference() {
        for (format, reference, scale_offsets) in [
            (GgufQuant::Q4_0, GgmlDType::Q4_0, &[0][..]),
            (GgufQuant::Q8_0, GgmlDType::Q8_0, &[0][..]),
            (GgufQuant::Q4K, GgmlDType::Q4K, &[0, 2][..]),
            (GgufQuant::Q5K, GgmlDType::Q5K, &[0, 2][..]),
            (GgufQuant::Q6K, GgmlDType::Q6K, &[208][..]),
        ] {
            let (n, bytes) = format.layout();
            let mut block: Vec<u8> = (0..bytes).map(|i| (i * 131 + 101) as u8).collect();
            for &offset in scale_offsets {
                block[offset..offset + 2].copy_from_slice(&f16::from_f32(0.125).to_bits().to_le_bytes());
            }
            let mut actual = vec![0.0; n];
            format.decode(&block, &mut actual);
            let want = QTensor::new(
                QStorage::from_data(Cow::Borrowed(&block), &Device::Cpu, reference).unwrap(),
                n,
            ).unwrap().dequantize(&Device::Cpu).unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(actual, want, "{format:?}");
        }
    }
}
