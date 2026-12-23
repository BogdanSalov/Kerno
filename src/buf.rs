//! Буфер ваг: або власний вектор, або ділянка файлу, відображеного в пам'ять (mmap).
//!
//! З mmap великі моделі відкриваються миттєво: ОС підвантажує сторінки файлу лише тоді,
//! коли їх читають, і може викинути їх під тиском пам'яті, бо вони вже є на диску.

use std::ops::Deref;
use std::sync::Arc;

use bytemuck::Pod;
use memmap2::Mmap;
use safetensors::Dtype;

/// Дійсні числа тензора (little-endian) у f32. None — тип не дійсний.
pub(crate) fn floats(dtype: Dtype, bytes: &[u8]) -> Option<Vec<f32>> {
    let size = match dtype {
        Dtype::F16 | Dtype::BF16 => 2,
        Dtype::F32 => 4,
        Dtype::F64 => 8,
        _ => return None,
    };
    let mut out = vec![0.0; bytes.len() / size];
    read_floats(dtype, bytes, &mut out);
    Some(out)
}

/// Те саме в готовий буфер. Дійсність типу перевіряє викликач.
pub(crate) fn read_floats(dtype: Dtype, bytes: &[u8], out: &mut [f32]) {
    fn each<const N: usize>(bytes: &[u8], out: &mut [f32], decode: impl Fn([u8; N]) -> f32) {
        for (o, c) in out.iter_mut().zip(bytes.chunks_exact(N)) {
            *o = decode(c.try_into().unwrap());
        }
    }
    match dtype {
        Dtype::BF16 => each(bytes, out, |b| half::bf16::from_le_bytes(b).to_f32()),
        Dtype::F16 => each(bytes, out, |b| half::f16::from_le_bytes(b).to_f32()),
        Dtype::F32 => each(bytes, out, f32::from_le_bytes),
        Dtype::F64 => each(bytes, out, |b| f64::from_le_bytes(b) as f32),
        _ => unreachable!("тип {dtype:?} не дійсний"),
    }
}

#[derive(Clone)]
pub enum Buf<T: Pod> {
    Owned(Vec<T>),
    Mapped {
        map: Arc<Mmap>,
        offset: usize,
        len: usize,
    },
}

impl<T: Pod> Buf<T> {
    /// Ділянка mmap як `&[T]`. Якщо зсув не вирівняний під `T`, дані копіюються.
    pub fn from_mmap(map: &Arc<Mmap>, offset: usize, bytes: usize) -> Self {
        let size = std::mem::size_of::<T>();
        let len = bytes / size;
        let ptr = unsafe { map.as_ptr().add(offset) };
        if (ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
            Buf::Mapped {
                map: Arc::clone(map),
                offset,
                len,
            }
        } else {
            let mut v = vec![T::zeroed(); len];
            bytemuck::cast_slice_mut::<T, u8>(&mut v)
                .copy_from_slice(&map[offset..offset + len * size]);
            Buf::Owned(v)
        }
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self, Buf::Mapped { .. })
    }

    /// Змінювані дані: відображений буфер спершу копіюється в пам'ять.
    pub fn make_mut(&mut self) -> &mut Vec<T> {
        if let Buf::Mapped { .. } = self {
            *self = Buf::Owned(self.deref().to_vec());
        }
        match self {
            Buf::Owned(v) => v,
            Buf::Mapped { .. } => unreachable!(),
        }
    }
}

impl<T: Pod> Deref for Buf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Buf::Owned(v) => v,
            Buf::Mapped { map, offset, len } => {
                // SAFETY: межі й вирівнювання перевірено у from_mmap; Mmap живе, поки живе Arc.
                unsafe { std::slice::from_raw_parts(map.as_ptr().add(*offset) as *const T, *len) }
            }
        }
    }
}

impl<T: Pod> From<Vec<T>> for Buf<T> {
    fn from(v: Vec<T>) -> Self {
        Buf::Owned(v)
    }
}
