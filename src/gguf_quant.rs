//! Block layouts for the GGML types stored in GGUF.
use half::f16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufQuant {
    Q4_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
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
                let scales = &block[4..16];
                let high_bits = self == Self::Q5K;
                let low = &block[if high_bits { 48 } else { 16 }..];
                for (group, dst) in output.chunks_exact_mut(32).enumerate() {
                    let (scale, min) = if group < 4 {
                        (scales[group] & 63, scales[group + 4] & 63)
                    } else {
                        let packed = scales[group + 4];
                        ((packed & 15) | ((scales[group - 4] >> 6) << 4),
                         (packed >> 4) | ((scales[group] >> 6) << 4))
                    };
                    let factor = d * scale as f32;
                    let offset = dmin * min as f32;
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
