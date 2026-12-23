//! Службові команди проєкту.
//!
//!   cargo dist                    готовий образ у target/dist/ (тека + .tar.gz)
//!   cargo dist --portable         бінарники для будь-якого x86-64 CPU (без target-cpu=native)
//!   cargo dist --train            з kerno-train і вікном навчання kerno-trainer
//!   cargo dist --no-gui --train   без kerno-gui, з kerno-train
//!   cargo dist --no-android       без Android-додатка
//!   cargo dist --out ~/kerno      скопіювати образ у свою теку
//!   cargo xtask android           лише Android-додаток: target/dist/kerno-android.apk
//!
//! Образ містить release-бінарники kerno, kerno-tools і kerno-gui, kerno.toml (з kerno.toml.example),
//! Android-додаток kerno-android.apk, configs/, порожні models/, data/ і projects/, скрипти запуску й оновлення та README. Моделі не включаються:
//! їх кладуть у models/ (кожна модель — окрема підтека).

mod android;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{exit, Command};

const HELP: &str = "\
cargo xtask <команда>

Команди:
  dist        зібрати готовий образ програми в target/dist/
  android     зібрати лише Android-додаток: target/dist/kerno-android.apk
  help        ця довідка

Параметри dist:
  --out DIR       куди скласти образ (за замовчуванням target/dist/kerno-<версія>-<ос>-<архітектура>)
  --portable      без оптимізації під цей процесор (працюватиме на будь-якому x86-64)
  --no-gui        без kerno-gui
  --train         додати kerno-train (feature train, довше збирається) і вікно навчання kerno-trainer
  --no-archive    не пакувати в .tar.gz
  --no-android    без Android-додатка
  --android       зупинитися, якщо Android Studio не знайдено (інакше образ збереться без додатка)

Параметри dist і android (потрібні, якщо Android Studio не знайшлася сама):
  --android-studio DIR   тека Android Studio
  --android-sdk DIR      тека Android SDK
";

struct Opts {
    out: Option<PathBuf>,
    portable: bool,
    gui: bool,
    train: bool,
    archive: bool,
    android: Android,
    android_paths: android::Paths,
}

/// Чи збирати Android-додаток.
#[derive(Clone, Copy, PartialEq)]
enum Android {
    /// Якщо знайдено Android Studio.
    Auto,
    Required,
    Off,
}

fn main() {
    let mut args = env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let rest: Vec<String> = args.collect();
    let res = match cmd.as_str() {
        "dist" => parse(&rest).and_then(|o| dist(&o)),
        "android" => parse(&rest).and_then(|o| android_only(&o)),
        "help" | "-h" | "--help" => {
            print!("{HELP}");
            Ok(())
        }
        other => Err(format!("невідома команда «{other}»\n\n{HELP}")),
    };
    if let Err(e) = res {
        eprintln!("помилка: {e}");
        exit(1);
    }
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { out: None, portable: false, gui: true, train: false, archive: true,
        android: Android::Auto, android_paths: android::Paths::default() };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => o.out = Some(PathBuf::from(it.next().ok_or("--out потребує шляху")?)),
            "--portable" => o.portable = true,
            "--no-gui" => o.gui = false,
            "--train" => o.train = true,
            "--no-archive" => o.archive = false,
            "--no-android" => o.android = Android::Off,
            "--android" => o.android = Android::Required,
            "--android-studio" => o.android_paths.studio = Some(dir_arg(a, it.next())?),
            "--android-sdk" => o.android_paths.sdk = Some(dir_arg(a, it.next())?),
            "-h" | "--help" => {
                print!("{HELP}");
                exit(0);
            }
            other => return Err(format!("невідомий параметр «{other}»\n\n{HELP}")),
        }
    }
    Ok(o)
}

/// Абсолютний шлях: Gradle запускається з іншої теки.
fn dir_arg(name: &str, value: Option<&String>) -> Result<PathBuf, String> {
    let dir = value.ok_or(format!("{name} потребує шляху"))?;
    std::path::absolute(dir).map_err(|e| format!("{dir}: {e}"))
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("корінь проєкту").to_path_buf()
}

fn version(root: &Path) -> String {
    let toml = fs::read_to_string(root.join("Cargo.toml")).unwrap_or_default();
    toml.lines()
        .find_map(|l| l.strip_prefix("version = \"").and_then(|v| v.strip_suffix('"')))
        .unwrap_or("0.0.0")
        .to_string()
}

fn run(cmd: &mut Command) -> Result<(), String> {
    eprintln!("$ {cmd:?}");
    let st = cmd.status().map_err(|e| format!("не вдалося запустити {:?}: {e}", cmd.get_program()))?;
    if !st.success() {
        return Err(format!("{:?} завершилася з помилкою ({st})", cmd.get_program()));
    }
    Ok(())
}

fn copy_dir(from: &Path, to: &Path) -> Result<(), String> {
    fs::create_dir_all(to).map_err(|e| format!("{}: {e}", to.display()))?;
    for e in fs::read_dir(from).map_err(|e| format!("{}: {e}", from.display()))? {
        let e = e.map_err(|e| e.to_string())?;
        let p = e.path();
        if p.is_dir() {
            copy_dir(&p, &to.join(e.file_name()))?;
        } else {
            fs::copy(&p, to.join(e.file_name())).map_err(|err| format!("{}: {err}", p.display()))?;
        }
    }
    Ok(())
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(unix)]
fn make_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(not(unix))]
fn make_executable(_: &Path) -> Result<(), String> {
    Ok(())
}

fn android_only(o: &Opts) -> Result<(), String> {
    let root = root();
    let apk = android::build(&root, &android::find(&root, &o.android_paths)?)?;
    let dir = root.join("target").join("dist");
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let dst = dir.join(android::APK);
    fs::copy(&apk, &dst).map_err(|e| format!("{}: {e}", apk.display()))?;
    eprintln!("\nГотово: {}", dst.display());
    Ok(())
}

fn dist(o: &Opts) -> Result<(), String> {
    let root = root();
    // Інструменти шукаємо до довгої збірки, щоб про їх брак стало відомо одразу.
    let mut skipped = None;
    let android_tools = match o.android {
        Android::Off => None,
        mode => match android::find(&root, &o.android_paths) {
            Ok(tools) => Some(tools),
            Err(e) if mode == Android::Required || o.android_paths.studio.is_some() || o.android_paths.sdk.is_some() => {
                return Err(e);
            }
            Err(e) => {
                eprintln!("Увага: образ буде без Android-додатка. {e}");
                skipped = Some(e);
                None
            }
        },
    };
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let name = format!("kerno-{}-{}-{}", version(&root), env::consts::OS, env::consts::ARCH);
    let out = o.out.clone().unwrap_or_else(|| root.join("target").join("dist").join(&name));

    // 1. Release-збірка. RUSTFLAGS із середовища переважає rustflags із .cargo/config.toml.
    let mut build = Command::new(&cargo);
    build.current_dir(&root).args(["build", "--release", "-p", "kerno", "--bin", "kerno", "--bin", "kerno-tools"]);
    if o.train {
        build.args(["--bin", "kerno-train", "--features", "train"]);
    }
    if o.gui {
        build.args(["-p", "kerno-gui", "--bin", "kerno-gui"]);
    }
    if o.gui && o.train {
        build.args(["-p", "kerno-trainer", "--bin", "kerno-trainer"]);
    }
    if o.portable {
        build.env("RUSTFLAGS", "");
    }
    run(&mut build)?;
    let apk = android_tools.map(|tools| android::build(&root, &tools)).transpose()?;

    // 2. Тека образу. Наявні models/, data/ і projects/ користувача не чіпаємо, решту оновлюємо.
    fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let release = root.join("target").join("release");
    let mut bins = vec!["kerno", "kerno-tools"];
    if o.gui {
        bins.push("kerno-gui");
    }
    if o.train {
        bins.push("kerno-train");
    }
    // Вікно навчання без kerno-train нічого не вміє, тож іде в образ лише разом із ним.
    if o.gui && o.train {
        bins.push("kerno-trainer");
    }
    for b in &bins {
        let file = format!("{b}{}", env::consts::EXE_SUFFIX);
        let dst = out.join(&file);
        let _ = fs::remove_file(&dst);
        fs::copy(release.join(&file), &dst).map_err(|e| format!("{file}: {e}"))?;
    }
    // Без нової збірки прибираємо й старий APK: він може не підходити до нового сервера.
    let _ = fs::remove_file(out.join(android::APK));
    if let Some(apk) = &apk {
        fs::copy(apk, out.join(android::APK)).map_err(|e| format!("{}: {e}", apk.display()))?;
    }
    let _ = fs::remove_dir_all(out.join("configs"));
    copy_dir(&root.join("configs"), &out.join("configs"))?;
    // kerno.toml не перезаписуємо, якщо користувач уже щось у ньому змінив.
    let settings = out.join("kerno.toml");
    let example = fs::read_to_string(root.join("kerno.toml.example")).map_err(|e| format!("kerno.toml.example: {e}"))?;
    if !settings.exists() {
        write(&settings, &example)?;
    }
    write(&out.join("kerno.toml.example"), &example)?;
    for d in ["models", "data", "projects"] {
        fs::create_dir_all(out.join(d)).map_err(|e| format!("{d}: {e}"))?;
    }
    write(&out.join("models").join("README.txt"), MODELS_NOTE)?;
    let pk = root.join("packaging");
    for f in ["README.md", "common.sh", "start.sh", "server.sh", "autostart.sh", "update.sh"] {
        let dst = out.join(f);
        // Новий файл, а не запис поверх: bash дочитує скрипт під час роботи, а start.sh може бути запущений.
        let _ = fs::remove_file(&dst);
        fs::copy(pk.join(f), &dst).map_err(|e| format!("packaging/{f}: {e}"))?;
        if f.ends_with(".sh") {
            make_executable(&dst)?;
        }
    }
    let shortcut = ["install-shortcut.sh", "kerno.png"];
    if o.gui {
        let [script, icon] = shortcut.map(|f| out.join(f));
        fs::copy(pk.join("install-shortcut.sh"), &script).map_err(|e| format!("packaging/install-shortcut.sh: {e}"))?;
        make_executable(&script)?;
        fs::copy(root.join("assets/icon/kerno-256.png"), &icon).map_err(|e| format!("assets/icon/kerno-256.png: {e}"))?;
    } else {
        for f in ["start.sh"].iter().chain(&shortcut) {
            let _ = fs::remove_file(out.join(f));
        }
    }
    let _ = fs::copy(root.join("LICENSE"), out.join("LICENSE"));
    write(&out.join(SOURCE), &source(&root, o))?;

    // 3. Архів без вмісту models/, data/ і projects/ (там можуть бути моделі, дані й проєкти користувача).
    if o.archive && o.out.is_none() {
        let parent = out.parent().expect("батьківська тека");
        let tgz = parent.join(format!("{name}.tar.gz"));
        let mut tar = Command::new("tar");
        tar.current_dir(parent).arg("czf").arg(&tgz).args(["data", "projects"].map(|d| format!("--exclude={name}/{d}/*")));
        // Шлях до репозиторію потрібен лише на цьому комп'ютері.
        tar.arg(format!("--exclude={name}/{SOURCE}"));
        // Підтеки models/ (самі моделі) не пакуємо, а підказку й порожню теку — так.
        for e in fs::read_dir(out.join("models")).into_iter().flatten().flatten() {
            if e.path().is_dir() {
                tar.arg(format!("--exclude={name}/models/{}", e.file_name().to_string_lossy()));
            }
        }
        run(tar.arg(&name))?;
        eprintln!("архів: {}", tgz.display());
    }
    eprintln!(
        "\nГотово: {}\n  1. Покладіть моделі в models/ (кожна — окрема підтека).\n  2. Запуск: ./start.sh (сервер + вікно чату) або ./server.sh (лише сервер, чат у браузері).\n     Вмикати разом із комп'ютером: ./autostart.sh. Оновити: ./update.sh.",
        out.display()
    );
    if apk.is_some() {
        eprintln!("  3. Додаток для телефону: {}.", android::APK);
    }
    if let Some(e) = skipped {
        eprintln!("\nУвага: Android-додатка в образі немає. {e}");
    }
    Ok(())
}

/// Звідки зібрано образ: за цим файлом update.sh знаходить репозиторій і збирає з тими самими параметрами.
const SOURCE: &str = ".source";

/// Рядки: тека репозиторію, коміт, далі по одному параметру dist.
fn source(root: &Path, o: &Opts) -> String {
    let commit = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_default();
    let mut lines = vec![root.display().to_string(), commit];
    lines.extend(dist_args(o));
    lines.join("\n") + "\n"
}

/// Параметри, що визначають склад образу (без --out і --no-archive).
fn dist_args(o: &Opts) -> Vec<String> {
    let flags = [
        (o.portable, "--portable"),
        (!o.gui, "--no-gui"),
        (o.train, "--train"),
        (o.android == Android::Off, "--no-android"),
        (o.android == Android::Required, "--android"),
    ];
    let mut args: Vec<String> = flags.iter().filter(|(on, _)| *on).map(|(_, flag)| flag.to_string()).collect();
    for (flag, dir) in [("--android-studio", &o.android_paths.studio), ("--android-sdk", &o.android_paths.sdk)] {
        if let Some(dir) = dir {
            args.extend([flag.to_string(), dir.display().to_string()]);
        }
    }
    args
}

const MODELS_NOTE: &str = "\
Сюди кладуть моделі: кожна модель — окрема підтека.

  models/
    bitnet-b1.58-2B-4T/     (тека з Hugging Face: config.json, *.safetensors, tokenizer.json)
    my-kerno/               (чекпойнт kerno-train: config.json, model.safetensors)

Модель вибирається у вікні чату (kerno-gui) або в kerno.toml: default_model = \"ім'я-підтеки\".
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_repeats_build_options() {
        let given = ["--portable", "--no-gui", "--train", "--android", "--android-studio", "/opt/my studio"].map(String::from);
        let mut all = given.to_vec();
        all.extend(["--out", "/x", "--no-archive"].map(String::from));
        assert_eq!(dist_args(&parse(&all).unwrap()), given);
        // Додані до update.sh параметри стоять після збережених і мають перевагу.
        let both = ["--no-android", "--android"].map(String::from);
        assert_eq!(dist_args(&parse(&both).unwrap()), ["--android"]);
        assert!(dist_args(&parse(&[]).unwrap()).is_empty());
    }

    /// Значення всіх атрибутів `name="…"` у файлі.
    fn attrs(text: &str, name: &str) -> Vec<String> {
        text.split(&format!(" {name}=\"")).skip(1).filter_map(|s| s.split('"').next()).map(str::to_string).collect()
    }

    /// Android не читає SVG, тож його іконка — окремі файли. Вони мають збігатися зі спільною іконкою.
    #[test]
    fn android_icon_matches_shared_icon() {
        let read = |p: &str| fs::read_to_string(root().join(p)).unwrap();
        let svg = read("assets/icon/kerno.svg");
        let res = "android/app/src/main/res/drawable/ic_launcher_";
        let (back, front) = (read(&format!("{res}background.xml")), read(&format!("{res}foreground.xml")));

        let mut colors = attrs(&back, "android:fillColor");
        colors.extend(attrs(&front, "android:strokeColor"));
        colors.extend(attrs(&front, "android:fillColor"));
        let mut shared = attrs(&svg, "fill");
        shared.retain(|c| c != "none");
        shared.insert(1, attrs(&svg, "stroke").remove(0));
        assert_eq!(colors, shared);

        let paths = attrs(&front, "android:pathData");
        assert_eq!(paths[0], attrs(&svg, "d")[0]);
        assert_eq!(attrs(&front, "android:strokeWidth"), attrs(&svg, "stroke-width"));
        let [x, y, r] = ["cx", "cy", "r"].map(|a| attrs(&svg, a).remove(0));
        assert!(paths[1].starts_with(&format!("M{x},{y}m-{r},0a{r},{r} ")), "{}", paths[1]);
    }
}
