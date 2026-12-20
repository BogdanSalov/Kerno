//! Налаштування CPU для генерації: потоки на фізичних ядрах і великі сторінки для ваг.
//!
//! Генерація впирається в читання ваг з пам'яті. Два логічні потоки одного ядра (SMT) ділять
//! його кеші й порти, тож на кожне фізичне ядро краще один потік, прив'язаний до нього:
//! так потік не переїжджає між ядрами й не втрачає свій кеш L1/L2. Великі сторінки (2 МБ
//! замість 4 КБ) зменшують промахи TLB, коли потоки йдуть гігабайтами ваг.

use std::collections::BTreeSet;

/// Логічні CPU, доступні процесу, по одному на фізичне ядро (у порядку номерів).
pub fn physical_cpus() -> Vec<usize> {
    let allowed = allowed_cpus();
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for cpu in allowed {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        let read = |f: &str| {
            std::fs::read_to_string(format!("{base}/{f}"))
                .ok()
                .and_then(|s| s.trim().parse::<i64>().ok())
        };
        let key = (
            read("physical_package_id").unwrap_or(0),
            read("core_id").unwrap_or(cpu as i64),
        );
        if seen.insert(key) {
            out.push(cpu);
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn allowed_cpus() -> Vec<usize> {
    // SAFETY: cpu_set_t — звичайна структура з бітів; sched_getaffinity лише заповнює її.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            return (0..libc::CPU_SETSIZE as usize)
                .filter(|&c| libc::CPU_ISSET(c, &set))
                .collect();
        }
    }
    (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect()
}

#[cfg(not(target_os = "linux"))]
fn allowed_cpus() -> Vec<usize> {
    (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect()
}

#[cfg(target_os = "linux")]
fn pin_to(cpu: usize) {
    // SAFETY: як вище; помилка прив'язки не критична.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_to(_cpu: usize) {}

/// Як налаштовано пул потоків rayon.
#[derive(Debug, Clone)]
pub struct ThreadSetup {
    pub threads: usize,
    pub pinned: bool,
    pub physical_cores: usize,
    pub logical_cpus: usize,
}

/// Глобальний пул rayon: `threads` потоків (None — по одному на фізичне ядро), за `pin` —
/// кожен прив'язаний до свого ядра. Викликати один раз на старті, до першої паралельної роботи.
pub fn init_threads(threads: Option<usize>, pin: bool) -> anyhow::Result<ThreadSetup> {
    let cores = physical_cpus();
    let logical = allowed_cpus().len();
    let n = threads.unwrap_or(cores.len()).max(1);
    // Прив'язуємо лише коли потоків не більше за ядра: інакше ОС розподілить краще.
    let pinned = pin && n <= cores.len() && cores.len() > 1;
    let cpus = cores.clone();
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .start_handler(move |i| {
            if pinned {
                pin_to(cpus[i % cpus.len()]);
            }
        })
        .build_global()?;
    Ok(ThreadSetup {
        threads: n,
        pinned,
        physical_cores: cores.len(),
        logical_cpus: logical,
    })
}

const HUGE: usize = 2 << 20;

/// Просить ядро класти ділянку на великі сторінки (transparent huge pages, режим madvise).
/// Діє на сторінки, яких ще не торкались, тож викликати до заповнення.
pub fn advise_huge(ptr: *const u8, len: usize) {
    #[cfg(target_os = "linux")]
    {
        let start = (ptr as usize).div_ceil(HUGE) * HUGE;
        let end = (ptr as usize + len) / HUGE * HUGE;
        if end > start {
            // SAFETY: ділянка лежить усередині виділеного буфера; madvise не змінює дані.
            unsafe {
                libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (ptr, len);
}

/// Нульовий вектор для великих ваг: пам'ять виділяється без заповнення (ОС дає нульові
/// сторінки при першому записі), і до першого запису позначається для великих сторінок.
pub fn zeroed_vec<T: bytemuck::Zeroable + Copy>(n: usize) -> Vec<T> {
    if n * std::mem::size_of::<T>() < 4 * HUGE {
        return vec![T::zeroed(); n];
    }
    let layout = std::alloc::Layout::array::<T>(n).expect("розмір буфера");
    // SAFETY: layout ненульовий; нульові байти — коректне значення T (Zeroable); ємність = n.
    unsafe {
        let p = std::alloc::alloc_zeroed(layout);
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        advise_huge(p, layout.size());
        Vec::from_raw_parts(p as *mut T, n, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_cpus_are_a_subset_of_allowed() {
        let p = physical_cpus();
        assert!(!p.is_empty());
        let a = allowed_cpus();
        assert!(p.iter().all(|c| a.contains(c)));
    }

    #[test]
    fn zeroed_vec_is_zero() {
        let v: Vec<i8> = zeroed_vec(20 << 20);
        assert_eq!(v.len(), 20 << 20);
        assert!(v.iter().step_by(4096).all(|&x| x == 0));
        let s: Vec<f32> = zeroed_vec(10);
        assert_eq!(s, vec![0.0; 10]);
    }
}
