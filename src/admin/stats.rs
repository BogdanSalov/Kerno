//! Показники комп'ютера: процесор, пам'ять, температура, диск, живлення. Усе з /proc і /sys, без сторонніх програм.
//! Чого система не повідомляє, того немає й у відповіді.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use serde::Serialize;

const SAMPLE: Duration = Duration::from_secs(5);
/// Точка графіка — середнє за хвилину, усього за добу.
const PER_POINT: usize = 12;
const POINTS: usize = 24 * 60;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Sample {
    /// Завантаження процесора, відсотки.
    pub cpu: Option<f32>,
    pub mem_total: u64,
    pub mem_available: u64,
    pub swap_total: u64,
    pub swap_free: u64,
    /// Скільки пам'яті займає сам Kerno.
    pub process_mem: u64,
    /// Температура процесора, °C.
    pub temp: Option<f32>,
    pub disk_total: u64,
    pub disk_free: u64,
    pub battery: Option<Battery>,
    /// Скільки секунд працює комп'ютер.
    pub uptime: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Battery {
    pub percent: u8,
    pub on_battery: bool,
}

impl Sample {
    fn mem_percent(&self) -> Option<f32> {
        (self.mem_total > 0).then(|| 100.0 * (self.mem_total - self.mem_available.min(self.mem_total)) as f32 / self.mem_total as f32)
    }

    /// На що власникові варто зважити.
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(temp) = self.temp.filter(|t| *t >= 90.0) {
            out.push(format!("Процесор гарячий: {temp:.0} °C. Перевірте охолодження."));
        }
        if self.mem_total > 0 && self.mem_available < self.mem_total / 20 {
            out.push("Пам'яті майже не лишилося. Виберіть меншу модель або закрийте інші програми.".into());
        }
        if self.disk_total > 0 && self.disk_free < 5 << 30 {
            out.push(format!("На диску лишилося {:.1} ГБ.", self.disk_free as f64 / (1u64 << 30) as f64));
        }
        if let Some(battery) = self.battery.as_ref().filter(|b| b.on_battery) {
            out.push(format!("Комп'ютер працює від батареї, лишилося {}%.", battery.percent));
        }
        out
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Point {
    /// Unix-час, секунди.
    pub time: u64,
    pub cpu: Option<f32>,
    pub mem: Option<f32>,
    pub temp: Option<f32>,
}

#[derive(Default)]
struct State {
    now: Sample,
    minute: Vec<Sample>,
    points: VecDeque<Point>,
}

#[derive(Default)]
pub struct Stats(Mutex<State>);

impl Stats {
    pub fn now(&self) -> Sample {
        self.lock().now.clone()
    }

    pub fn history(&self) -> Vec<Point> {
        self.lock().points.iter().cloned().collect()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn add(&self, sample: Sample, time: u64) {
        let mut state = self.lock();
        state.minute.push(sample.clone());
        state.now = sample;
        // Перша точка з'являється одразу, щоб графік не був порожнім хвилину після запуску.
        if state.minute.len() < PER_POINT && !state.points.is_empty() {
            return;
        }
        let average = |pick: &dyn Fn(&Sample) -> Option<f32>| {
            let values: Vec<f32> = state.minute.iter().filter_map(pick).collect();
            (!values.is_empty()).then(|| (10.0 * values.iter().sum::<f32>() / values.len() as f32).round() / 10.0)
        };
        let point = Point { time, cpu: average(&|s| s.cpu), mem: average(&|s| s.mem_percent()), temp: average(&|s| s.temp) };
        state.minute.clear();
        state.points.push_back(point);
        if state.points.len() > POINTS {
            state.points.pop_front();
        }
    }

    /// Збирає показники, доки працює сервер.
    pub async fn watch(&self, dir: &Path) {
        let mut cpu = cpu_times();
        let mut tick = tokio::time::interval(SAMPLE);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        tick.tick().await;
        self.add(read(dir, None), super::now());
        loop {
            tick.tick().await;
            let next = cpu_times();
            let busy = cpu.zip(next).and_then(|(a, b)| cpu_percent(a, b));
            cpu = next;
            self.add(read(dir, busy), super::now());
        }
    }
}

fn read(dir: &Path, cpu: Option<f32>) -> Sample {
    let file = |path: &str| std::fs::read_to_string(path).unwrap_or_default();
    let mem = file("/proc/meminfo");
    let (disk_total, disk_free) = disk(dir).unwrap_or_default();
    Sample {
        cpu,
        mem_total: kib(&mem, "MemTotal:"),
        mem_available: kib(&mem, "MemAvailable:"),
        swap_total: kib(&mem, "SwapTotal:"),
        swap_free: kib(&mem, "SwapFree:"),
        process_mem: kib(&file("/proc/self/status"), "VmRSS:"),
        temp: temperature(Path::new("/sys/class")),
        disk_total,
        disk_free,
        battery: battery(&Path::new("/sys/class/power_supply")),
        uptime: file("/proc/uptime").split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0),
    }
}

/// Рядок виду `MemTotal:  16000 kB` у байтах.
fn kib(text: &str, key: &str) -> u64 {
    text.lines()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
        .unwrap_or(0) * 1024
}

/// (усього, простій) від увімкнення комп'ютера.
fn cpu_times() -> Option<(u64, u64)> {
    parse_cpu(&std::fs::read_to_string("/proc/stat").ok()?)
}

fn parse_cpu(stat: &str) -> Option<(u64, u64)> {
    let values: Vec<u64> = stat.lines().next()?.strip_prefix("cpu ")?.split_whitespace().take(8).filter_map(|v| v.parse().ok()).collect();
    // Простій — це idle та iowait.
    (values.len() >= 5).then(|| (values.iter().sum(), values[3] + values[4]))
}

fn cpu_percent(before: (u64, u64), after: (u64, u64)) -> Option<f32> {
    let total = after.0.checked_sub(before.0).filter(|t| *t > 0)?;
    let idle = after.1.saturating_sub(before.1).min(total);
    Some(100.0 * (total - idle) as f32 / total as f32)
}

fn entries(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut list: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
    list.sort();
    list
}

fn text(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

/// Найгарячіший датчик процесора. Датчики диска, Wi-Fi й батареї не рахуються.
fn temperature(class: &Path) -> Option<f32> {
    let degrees = |path: &Path| text(path)?.parse::<f32>().ok().map(|t| t / 1000.0).filter(|t| (1.0..150.0).contains(t));
    let sensors = entries(&class.join("hwmon")).into_iter()
        .filter(|d| text(&d.join("name")).is_some_and(|n| ["coretemp", "k10temp", "zenpower", "cpu_thermal"].contains(&n.as_str())))
        .flat_map(|d| entries(&d))
        .filter(|f| f.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("temp") && n.ends_with("_input")));
    let zones = entries(&class.join("thermal")).into_iter()
        .filter(|d| text(&d.join("type")).is_some_and(|t| t == "x86_pkg_temp" || t.starts_with("cpu")))
        .map(|d| d.join("temp"));
    sensors.chain(zones).filter_map(|f| degrees(&f)).reduce(f32::max)
}

fn battery(dir: &Path) -> Option<Battery> {
    let supplies = entries(dir);
    // Батареї мишок і навушників мають scope = Device.
    let own = supplies.iter().find(|d| text(&d.join("type")).as_deref() == Some("Battery") && text(&d.join("scope")).as_deref() != Some("Device"))?;
    Some(Battery {
        percent: text(&own.join("capacity"))?.parse().ok()?,
        on_battery: text(&own.join("status")).as_deref() == Some("Discharging"),
    })
}

/// (усього, вільно) на диску з текою `dir`.
#[cfg(unix)]
fn disk(dir: &Path) -> Option<(u64, u64)> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: statvfs лише заповнює структуру; рядок завершується нулем.
    unsafe {
        let mut fs: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(path.as_ptr(), &mut fs) == 0)
            .then(|| (fs.f_blocks as u64 * fs.f_frsize as u64, fs.f_bavail as u64 * fs.f_frsize as u64))
    }
}

#[cfg(not(unix))]
fn disk(_: &Path) -> Option<(u64, u64)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_files_are_parsed() {
        let before = parse_cpu("cpu  100 0 100 700 100 0 0 0 0 0\ncpu0 1 1 1 1 1\n").unwrap();
        let after = parse_cpu("cpu  150 0 125 750 175 0 0 0 0 0\n").unwrap();
        assert_eq!(cpu_percent(before, after), Some(37.5));
        assert_eq!(cpu_percent(after, after), None);
        assert_eq!(kib("MemTotal:       16000 kB\nMemAvailable:    8000 kB\n", "MemAvailable:"), 8000 * 1024);
        assert_eq!(kib("", "MemTotal:"), 0);
    }

    #[test]
    fn only_processor_sensors_and_own_battery_count() {
        let dir = tempfile::tempdir().unwrap();
        let put = |path: &str, value: &str| {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, format!("{value}\n")).unwrap();
        };
        assert_eq!(temperature(dir.path()), None);
        assert!(battery(dir.path()).is_none());
        put("hwmon/hwmon0/name", "nvme");
        put("hwmon/hwmon0/temp1_input", "99000");
        put("hwmon/hwmon1/name", "coretemp");
        put("hwmon/hwmon1/temp1_input", "61000");
        put("hwmon/hwmon1/temp2_input", "64500");
        put("hwmon/hwmon1/temp2_crit", "100000");
        assert_eq!(temperature(dir.path()), Some(64.5));

        put("power/hidpp0/type", "Battery");
        put("power/hidpp0/scope", "Device");
        put("power/hidpp0/capacity", "5");
        put("power/zbat/type", "Battery");
        put("power/zbat/capacity", "81");
        put("power/zbat/status", "Discharging");
        let battery = battery(&dir.path().join("power")).unwrap();
        assert_eq!((battery.percent, battery.on_battery), (81, true));
    }

    #[test]
    fn history_keeps_minute_averages() {
        let stats = Stats::default();
        let sample = |cpu| Sample { cpu: Some(cpu), mem_total: 100, mem_available: 25, ..Default::default() };
        stats.add(sample(10.0), 1);
        for i in 0..PER_POINT {
            stats.add(sample(if i % 2 == 0 { 20.0 } else { 40.0 }), 60);
        }
        let points = stats.history();
        assert_eq!(points.iter().map(|p| (p.time, p.cpu, p.mem)).collect::<Vec<_>>(), [(1, Some(10.0), Some(75.0)), (60, Some(30.0), Some(75.0))]);
        assert_eq!(stats.now().cpu, Some(40.0));
    }
}
