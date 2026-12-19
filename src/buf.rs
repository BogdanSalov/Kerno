//! Буфер ваг: або власний вектор, або ділянка файлу, відображеного в пам'ять (mmap).
//!
//! З mmap великі моделі відкриваються миттєво: ОС підвантажує сторінки файлу лише тоді,
//! коли їх читають, і може викинути їх під тиском пам'яті, бо вони вже є на диску.

use std::ops::Deref;
use std::sync::Arc;

use bytemuck::Pod;
use memmap2::Mmap;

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
        if (ptr as usize) % std::mem::align_of::<T>() == 0 {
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
