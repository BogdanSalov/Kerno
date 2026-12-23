//! Запуск програм на Python, які модель пише для обчислень ([`super::compute`]).
//!
//! Програма працює в пісочниці ([`crate::sandbox`]) у власній тимчасовій теці, з обмеженими часом і
//! пам'яттю. Під час першого старту сервер у фоні ставить NumPy, SciPy, SymPy і Matplotlib у
//! `data/python/venv`; доки їх немає, вистачає системного `python3` з його стандартною бібліотекою.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result};

use super::code::CodeConfig;
use crate::sandbox::Sandbox;
use crate::searxng::{check_python, run_logged};

const PACKAGES: &[&str] = &["numpy>=2,<3", "scipy>=1.14,<2", "sympy>=1.13,<2", "matplotlib>=3.9,<4", "numpy-financial>=1,<2"];
/// Позначка завершеного встановлення; у ній перелік пакетів, для якого воно робилося.
const INSTALLED: &str = ".kerno-installed";
const MAX_TIME: Duration = Duration::from_secs(60);
const MAX_MEMORY: u64 = 2 << 30;
const MAX_CHARTS: usize = 4;
const MAX_CHART: u64 = 4 << 20;
const MAX_ERROR: usize = 600;

/// Виконує program.py. Функції, які з NumPy прибрали, а моделі їх пам'ятають (`np.pmt`, `np.trapz`), повертає
/// на місце: інакше модель переписувала б програму ще кілька хвилин. Показує помилку одним рядком і зберігає
/// графіки, які програма не зберегла сама.
const RUNNER: &str = r#"
import sys, traceback
def fail(line, kind, text):
    print(f"line {line}: {kind}: {text}", file=sys.stderr)
    sys.exit(1)
try:
    with open("program.py", encoding="utf-8") as file:
        source = file.read()
    code = compile(source, "program.py", "exec")
    if "numpy" in source:
        try:
            import numpy, numpy_financial
            for name in ("fv", "ipmt", "irr", "mirr", "nper", "npv", "pmt", "ppmt", "pv", "rate"):
                setattr(numpy, name, getattr(numpy_financial, name))
            if not hasattr(numpy, "trapz"):
                numpy.trapz = numpy.trapezoid
        except ImportError:
            pass
    exec(code, {"__name__": "__main__"})
except SystemExit as e:
    if e.code not in (None, 0):
        fail("?", "SystemExit", e.code)
except SyntaxError as e:
    fail(e.lineno, "SyntaxError", e.msg)
except BaseException as e:
    lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "program.py"]
    fail(lines[-1] if lines else "?", type(e).__name__, e)
plt = sys.modules.get("matplotlib.pyplot")
if plt:
    import glob
    if not glob.glob("*.png"):
        for n in plt.get_fignums():
            plt.figure(n).savefig(f"chart-{n:02}.png", dpi=130, bbox_inches="tight")
"#;

#[derive(Debug)]
pub struct Python {
    dir: PathBuf,
    /// Теки системного Python і venv: без них у пісочниці він не запуститься.
    system: OnceLock<Option<Interpreter>>,
    venv: OnceLock<Interpreter>,
}

#[derive(Clone, Debug)]
struct Interpreter {
    path: PathBuf,
    read: Vec<PathBuf>,
}

pub(crate) struct Output {
    pub text: String,
    /// Графіки у форматі PNG.
    pub charts: Vec<Vec<u8>>,
}

pub(crate) enum Failure {
    /// Помилка в програмі: її варто показати моделі.
    Program(String),
    /// Запустити не вдалося або роботу зупинили; модель тут не допоможе.
    Unavailable(String),
}

impl Interpreter {
    fn find(path: &Path) -> Result<Self> {
        let out = Command::new(path)
            .args(["-I", "-c", "import sys; print(sys.executable, sys.prefix, sys.base_prefix, sys.base_exec_prefix, sep='\\n')"])
            .output()
            .with_context(|| format!("не вдалося запустити {}", path.display()))?;
        anyhow::ensure!(out.status.success(), "{} не працює", path.display());
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let mut lines = text.lines().map(PathBuf::from);
        let path = lines.next().filter(|p| p.is_absolute()).context("Python не назвав свого файлу")?;
        let mut read: Vec<PathBuf> = lines.filter(|p| p.is_absolute() && p.parent().is_some()).collect();
        read.dedup();
        Ok(Self { path, read })
    }
}

impl Python {
    /// Лише те, що вже є на комп'ютері; нічого не встановлює.
    pub fn new(dir: &Path) -> Arc<Self> {
        Arc::new(Self { dir: std::path::absolute(dir).unwrap_or_else(|_| dir.to_owned()), system: OnceLock::new(), venv: OnceLock::new() })
    }

    /// Готує Python у фоні. Якщо програми тут запускати не можна, пояснює це в журналі.
    pub fn start(dir: &Path) -> Arc<Self> {
        let python = Self::new(dir);
        let background = python.clone();
        std::thread::spawn(move || {
            if let Err(error) = background.probe() {
                tracing::warn!("обчислення на Python недоступні, тож рахуватиме сама модель: {error:#}");
            } else if let Err(error) = background.install() {
                tracing::warn!("обчислення працюють лише зі стандартною бібліотекою Python, без графіків: {error:#}");
            } else {
                tracing::info!("обчислення: Python із NumPy, SciPy, SymPy і Matplotlib готовий");
            }
        });
        python
    }

    fn interpreter(&self) -> Option<&Interpreter> {
        self.venv.get().or_else(|| self.system.get_or_init(|| Interpreter::find(Path::new("python3")).ok()).as_ref())
    }

    /// Чи є наукові бібліотеки, а з ними й графіки.
    pub(crate) fn libraries(&self) -> bool {
        self.venv.get().is_some()
    }

    pub(crate) fn available(&self) -> bool {
        self.probe().is_ok()
    }

    fn probe(&self) -> Result<()> {
        let python = self.interpreter().context("не знайдено python3")?;
        Sandbox::new(python.read.clone(), &std::env::temp_dir()).map(|_| ())
    }

    fn cache(&self) -> PathBuf {
        self.dir.join("matplotlib")
    }

    pub fn install(&self) -> Result<()> {
        let venv = self.dir.join("venv");
        let python = venv.join("bin/python");
        let wanted = PACKAGES.join("\n");
        if std::fs::read_to_string(venv.join(INSTALLED)).ok().as_deref() != Some(&wanted) || Interpreter::find(&python).is_err() {
            check_python("python3")?;
            tracing::info!("перший запуск: встановлюю бібліотеки Python для обчислень (близько 80 МБ з інтернету)…");
            std::fs::create_dir_all(&self.dir)?;
            let log = self.dir.join("install.log");
            run_logged(Command::new("python3").args(["-m", "venv", "--clear"]).arg(&venv), &log, "створення venv")?;
            // Лише готові пакети: збирання з коду на ноутбуці тривало б годинами й потребує компіляторів.
            run_logged(Command::new(&python).args(["-m", "pip", "install", "--only-binary=:all:"]).args(PACKAGES), &log, "встановлення бібліотек Python")?;
            // Список шрифтів Matplotlib складає кілька секунд, а в пісочниці зберегти його нікуди.
            run_logged(Command::new(&python).args(["-c", "import matplotlib.pyplot"]).env("MPLCONFIGDIR", self.cache()), &log, "підготовка Matplotlib")?;
            std::fs::write(venv.join(INSTALLED), &wanted)?;
        }
        let _ = self.venv.set(Interpreter::find(&python)?);
        Ok(())
    }

    pub(crate) fn run(&self, program: &str) -> Result<Output, Failure> {
        let unavailable = |error: anyhow::Error| Failure::Unavailable(format!("{error:#}"));
        let python = self.interpreter().ok_or_else(|| Failure::Unavailable("не знайдено python3".into()))?;
        let dir = tempfile::Builder::new().prefix("kerno-python-").tempdir().map_err(|e| unavailable(e.into()))?;
        std::fs::write(dir.path().join("program.py"), program).map_err(|e| unavailable(e.into()))?;
        let mut place = CodeConfig::new(dir.path(), &[], MAX_TIME).map_err(unavailable)?;
        place.max_time = MAX_TIME;
        place.max_memory = Some(MAX_MEMORY);
        let read = python.read.iter().cloned().chain([self.cache()]).collect();
        place.sandbox = Some(Arc::new(Sandbox::new(read, &place.root).map_err(unavailable)?));
        // env запускає Python із потрібними змінними: решту середовища пісочниця прибирає.
        let mut argv: Vec<String> = ["/usr/bin/env", "MPLBACKEND=Agg", "OPENBLAS_NUM_THREADS=1", "PYTHONUTF8=1"].map(String::from).to_vec();
        argv.push(format!("MPLCONFIGDIR={}", self.cache().display()));
        argv.push(python.path.display().to_string());
        argv.extend(["-I", "-B", "-W", "ignore", "-c", RUNNER].map(String::from));
        let (result, stdout) = place.run_argv_capture(&argv, "python", 0, false).map_err(unavailable)?;
        // «Стоп» — не помилка програми.
        crate::progress::check().map_err(unavailable)?;
        if !result.ok {
            let stderr = result.log.rsplit_once("\n[stderr]\n").map_or("", |(_, text)| text.trim());
            let error = if stderr.is_empty() { result.log.lines().nth(1).unwrap_or("програма не завершилася") } else { stderr };
            return Err(Failure::Program(super::tools::clip(error, MAX_ERROR)));
        }
        let output = Output { text: stdout.trim().to_owned(), charts: charts(dir.path()) };
        if output.text.is_empty() && output.charts.is_empty() {
            return Err(Failure::Program("the program printed nothing; print() the answer".into()));
        }
        Ok(output)
    }
}

fn charts(dir: &Path) -> Vec<Vec<u8>> {
    let mut paths: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
    paths.sort();
    // Посилання вело б за межі теки, куди сама програма доступу не має.
    paths.retain(|p| p.symlink_metadata().is_ok_and(|m| m.is_file() && m.len() <= MAX_CHART));
    paths.iter().take(MAX_CHARTS).filter_map(|p| std::fs::read(p).ok()).filter(|png| png.starts_with(b"\x89PNG\r\n\x1a\n")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// None — тут немає python3 або ядро не має Landlock; на такому комп'ютері Kerno програм і не запускає.
    fn python() -> Option<Arc<Python>> {
        let python = Python::new(Path::new("/nonexistent"));
        python.available().then_some(python)
    }

    fn error(result: Result<Output, Failure>) -> String {
        match result {
            Ok(output) => panic!("програма мала впасти: {}", output.text),
            Err(Failure::Program(error) | Failure::Unavailable(error)) => error,
        }
    }

    #[test]
    fn program_prints_its_result() {
        let Some(python) = python() else { return };
        let Ok(output) = python.run("from fractions import Fraction\nprint('Сума:', Fraction(1, 3) + Fraction(1, 6))\nopen('note.txt', 'w').write('тут писати можна')\n") else {
            panic!("програма правильна")
        };
        assert_eq!((output.text.as_str(), output.charts.len()), ("Сума: 1/2", 0));
    }

    #[test]
    fn errors_name_the_line_of_the_program() {
        let Some(python) = python() else { return };
        assert_eq!(error(python.run("x = 1\nprint(x / 0)\n")), "line 2: ZeroDivisionError: division by zero");
        assert!(error(python.run("print('a'\n")).starts_with("line 1: SyntaxError"));
        assert!(error(python.run("x = 5\n")).contains("printed nothing"));
        assert!(error(python.run("x = bytearray(3 << 30)\n")).contains("MemoryError"));
    }

    #[test]
    fn program_can_only_compute() {
        let Some(python) = python() else { return };
        // Чужа тека поза робочою; вона існує й доступна самому тесту.
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, "таємниця").unwrap();
        for (what, code) in [
            ("читання", format!("print(open({secret:?}).read())")),
            ("запис", format!("open({secret:?}, 'w')")),
            ("обрізання", format!("import os; os.truncate({secret:?}, 0)")),
            ("вилучення", format!("import os; os.remove({secret:?})")),
            ("права", format!("import os; os.chmod({secret:?}, 0)")),
            ("жорстке посилання", format!("import os; os.link({secret:?}, 'x.png')")),
            ("середовище сервера", format!("print(open('/proc/{}/environ').read())", std::process::id())),
            ("мережа", "import socket; socket.create_connection(('127.0.0.1', 80), 1)".into()),
            ("локальний сокет", "import socket; socket.socket(socket.AF_UNIX)".into()),
            ("процес", "import subprocess; print(subprocess.run(['/bin/ls', '/']))".into()),
            ("fork", "import os; print(os.fork())".into()),
            ("сигнал", format!("import os; os.kill({}, 0); print('ok')", std::process::id())),
            ("група процесів", "import os; os.setsid(); print('ok')".into()),
        ] {
            let error = error(python.run(&code));
            assert!(error.contains("PermissionError") || error.contains("Operation not permitted") || error.contains("Permission denied") || error.contains("Invalid cross-device link"), "{what}: {error}");
        }
        assert_eq!(std::fs::read_to_string(&secret).unwrap(), "таємниця");
        let Ok(output) = python.run("import os, threading\nt = threading.Thread(target=lambda: print('потік'))\nt.start(); t.join()\nprint(sorted(os.environ))\n") else {
            panic!("потоки дозволено")
        };
        assert!(output.text.starts_with("потік") && !output.text.contains("CARGO_MANIFEST_DIR"), "{}", output.text);
    }

    /// Потребує інтернету: `cargo test --release --lib -- --ignored scientific`.
    #[test]
    #[ignore]
    fn scientific_libraries_work_inside_the_sandbox() {
        let dir = tempfile::tempdir().unwrap();
        let python = Python::new(dir.path());
        python.install().unwrap();
        for (code, text, charts) in [
            ("import numpy as np\nprint(round(-np.pmt(0.015, 36, 250000), 2), np.trapz([1, 1]), np.std([1, 3]))", "9038.1 1.0 1.0", 0),
            ("from scipy import stats, optimize\nprint(round(stats.norm.cdf(1.96), 3), round(optimize.brentq(lambda x: x * x - 2, 0, 2), 4))", "0.975 1.4142", 0),
            ("import sympy as sp\nx = sp.symbols('x')\nprint(sp.diff(x**3 * sp.sin(x), x))", "x**3*cos(x) + 3*x**2*sin(x)", 0),
            ("import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.title('Графік')\nplt.show()\nprint('ok')", "ok", 1),
            ("import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.savefig('a.png')\nplt.show()", "", 1),
        ] {
            match python.run(code) {
                Ok(output) => assert_eq!((output.text.as_str(), output.charts.len()), (text, charts), "{code}"),
                Err(Failure::Program(error) | Failure::Unavailable(error)) => panic!("{code}: {error}"),
            }
        }
    }

    #[test]
    fn a_link_is_not_taken_for_a_chart() {
        let Some(python) = python() else { return };
        let outside = tempfile::tempdir().unwrap();
        let picture = outside.path().join("a.png");
        std::fs::write(&picture, b"\x89PNG\r\n\x1a\nprivate").unwrap();
        let Ok(output) = python.run(&format!(
            "import os\nos.symlink({picture:?}, 'a.png')\nopen('b.png', 'wb').write(b'text')\nopen('c.png', 'wb').write(b'\\x89PNG\\r\\n\\x1a\\nown')\n"
        )) else { panic!("програма правильна") };
        assert_eq!(output.charts, [b"\x89PNG\r\n\x1a\nown"]);
    }
}
