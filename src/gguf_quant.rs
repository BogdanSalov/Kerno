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
    let (mut scales, mut mins) = ([0; 8], [0; 8]);
    for g in 0..4 {
        let (s, m, both) = (packed[g], packed[g + 4], packed[g + 8]);
        (scales[g], mins[g]) = (s & 63, m & 63);
        scales[g + 4] = (both & 15) | ((s >> 6) << 4);
        mins[g + 4] = (both >> 4) | ((m >> 6) << 4);
    }
    (scales, mins)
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

#[cfg(target_arch = "x86_64")]
impl GgufQuant {
    /// Рядок ваг × T входів, квантизованих до int8 блоками по 32: блоки ваг розпаковуються
    /// в регістри один раз, добутки цілочисельні. Для T = 4 (prefill) і T = 1 (генерація).
    ///
    /// # Safety
    /// Потрібні AVX2 і FMA. `row` складається з цілих блоків, а кожен вхід має стільки ж значень.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dot_q8<const T: usize>(self, row: &[u8], acts: [&ActQ8; T]) -> [f32; T] {
        use std::arch::x86_64::*;
        let (size, bytes) = self.layout();
        let groups = size / 32;
        debug_assert!(row.len() % bytes == 0 && acts.iter().all(|a| a.q.len() == row.len() / bytes * size));
        let ones = _mm256_set1_epi16(1);
        let m4 = _mm256_set1_epi8(15);
        let mut acc = [_mm256_setzero_ps(); T];
        let mut offset = [0f32; T];
        for (b, block) in row.chunks_exact(bytes).enumerate() {
            let half = |at: usize| f16::from_le_bytes([block[at], block[at + 1]]).to_f32();
            // SAFETY: 32 байти від `at` лежать у блоці — це видно з layout() кожного формату.
            let load = |at: usize| unsafe { _mm256_loadu_si256(block[at..at + 32].as_ptr() as *const __m256i) };
            // SAFETY: g — номер групи з 32 активацій у межах входу.
            let input = |a: &ActQ8, g: usize| unsafe { _mm256_loadu_si256(a.q.as_ptr().add(g * 32) as *const __m256i) };
            match self {
                Self::Q4K | Self::Q5K => {
                    let (d, dmin) = (half(0), half(2));
                    let (scales, mins) = k_scales(&block[4..16]);
                    let five = self == Self::Q5K;
                    let low_at = if five { 48 } else { 16 };
                    let high = if five { load(16) } else { _mm256_setzero_si256() };
                    for g in 0..groups {
                        let packed = load(low_at + g / 2 * 32);
                        let mut w = _mm256_and_si256(if g % 2 == 0 { packed } else { _mm256_srli_epi16::<4>(packed) }, m4);
                        if five {
                            let bit = _mm256_set1_epi8((1u8 << g) as i8);
                            let set = _mm256_cmpeq_epi8(_mm256_and_si256(high, bit), bit);
                            w = _mm256_or_si256(w, _mm256_and_si256(set, _mm256_set1_epi8(16)));
                        }
                        let (scale, min) = (d * scales[g] as f32, dmin * mins[g] as f32);
                        for (t, a) in acts.iter().enumerate() {
                            let i = b * groups + g;
                            // Ваги 0..=31, тож сума пари добутків не виходить за i16.
                            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(w, input(a, i)), ones);
                            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale * a.d[i]), acc[t]);
                            offset[t] += min * a.sum[i];
                        }
                    }
                }
                Self::Q4_0 | Self::Q8_0 | Self::Q6K => {
                    let d = half(if self == Self::Q6K { 208 } else { 0 });
                    for g in 0..groups {
                        // Ваги зі знаком і множники для двох половин групи (у Q6_K вони різні).
                        let (w, mul) = match self {
                            Self::Q8_0 => (load(2), ones),
                            Self::Q4_0 => {
                                // SAFETY: блок Q4_0 має 16 байтів ваг після масштабу.
                                let q = unsafe { _mm_loadu_si128(block[2..18].as_ptr() as *const __m128i) };
                                let q = _mm256_set_m128i(_mm_srli_epi16::<4>(q), q);
                                (_mm256_sub_epi8(_mm256_and_si256(q, m4), _mm256_set1_epi8(8)), ones)
                            }
                            _ => {
                                let (chunk, part) = (g / 4, g % 4);
                                let low = load(chunk * 64 + part % 2 * 32);
                                let low = if part < 2 { low } else { _mm256_srli_epi16::<4>(low) };
                                let high = _mm256_srl_epi16(load(128 + chunk * 32), _mm_cvtsi32_si128(part as i32 * 2));
                                let high = _mm256_slli_epi16::<4>(_mm256_and_si256(high, _mm256_set1_epi8(3)));
                                let q = _mm256_or_si256(_mm256_and_si256(low, m4), high);
                                let scale = |i: usize| _mm_set1_epi16(block[192 + g * 2 + i] as i8 as i16);
                                (_mm256_sub_epi8(q, _mm256_set1_epi8(32)), _mm256_set_m128i(scale(1), scale(0)))
                            }
                        };
                        let abs = _mm256_sign_epi8(w, w);
                        for (t, a) in acts.iter().enumerate() {
                            let i = b * groups + g;
                            let p = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(input(a, i), w));
                            let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, mul));
                            acc[t] = _mm256_fmadd_ps(p, _mm256_set1_ps(d * a.d[i]), acc[t]);
                        }
                    }
                }
            }
        }
        std::array::from_fn(|t| {
            let mut lanes = [0f32; 8];
            // SAFETY: у lanes рівно 8 значень f32.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc[t]) };
            lanes.iter().sum::<f32>() - offset[t]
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
