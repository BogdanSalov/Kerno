//! Збірка Android-додатка (тека android/) інструментами встановленої Android Studio.
//!
//! Зі Studio береться її JDK, з її налаштувань — шлях до Android SDK, а Gradle запускає
//! `gradlew` самого проєкту. Окремо встановлювати Java чи Gradle не потрібно.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

/// Ім'я додатка в готовому образі.
pub const APK: &str = "kerno-android.apk";

#[derive(Default)]
pub struct Paths {
    pub studio: Option<PathBuf>,
    pub sdk: Option<PathBuf>,
}

#[derive(Debug)]
pub struct Tools {
    pub studio: PathBuf,
    pub jdk: PathBuf,
    pub sdk: PathBuf,
}

/// Середовище, у якому шукаємо: окремо від процесу, щоб пошук можна було перевірити тестами.
struct Host {
    home: PathBuf,
    /// Теки, куди Studio ставлять для всіх користувачів.
    system: Vec<PathBuf>,
    /// ANDROID_HOME і ANDROID_SDK_ROOT.
    sdk_vars: Vec<PathBuf>,
    path: Vec<PathBuf>,
}

impl Host {
    fn current() -> Self {
        let dir = |k: &str| env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let mut system: Vec<PathBuf> = [
            "/opt/android-studio",
            "/usr/local/android-studio",
            "/usr/share/android-studio",
            "/snap/android-studio/current/android-studio",
            "/snap/android-studio/current",
            "/var/lib/flatpak/app/com.google.AndroidStudio/current/active/files/extra/android-studio",
            "/Applications/Android Studio.app",
        ]
        .map(PathBuf::from)
        .to_vec();
        system.extend(dir("ProgramFiles").map(|d| d.join("Android/Android Studio")));
        system.extend(dir("LOCALAPPDATA").map(|d| d.join("Programs/Android Studio")));
        Host {
            home: dir("HOME").or_else(|| dir("USERPROFILE")).unwrap_or_default(),
            system,
            sdk_vars: ["ANDROID_HOME", "ANDROID_SDK_ROOT"].into_iter().filter_map(dir).collect(),
            path: env::var_os("PATH").map(|p| env::split_paths(&p).collect()).unwrap_or_default(),
        }
    }

    /// Теки `AndroidStudio<версія>` всередині `parents`, найновіші (за часом зміни) першими.
    fn profiles(&self, parents: &[&str]) -> Vec<PathBuf> {
        let mut found: Vec<(SystemTime, PathBuf)> = parents
            .iter()
            .flat_map(|p| subdirs(&self.home.join(p)))
            .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("AndroidStudio")))
            .map(|p| (modified(&p), p))
            .collect();
        found.sort_by(|a, b| b.cmp(a));
        found.into_iter().map(|(_, p)| p).collect()
    }

    fn studio(&self) -> Option<PathBuf> {
        let mut candidates = Vec::new();
        // Studio записує сюди теку, з якої її запускали востаннє: так знаходиться будь-яке місце встановлення.
        for cache in self.profiles(&[".cache/Google", "Library/Caches/Google", "AppData/Local/Google"]) {
            if let Ok(home) = fs::read_to_string(cache.join(".home")) {
                candidates.push(PathBuf::from(home.trim()));
            }
        }
        for dir in &self.path {
            for name in ["studio", "studio.sh", "android-studio"] {
                if let Ok(launcher) = dir.join(name).canonicalize() {
                    candidates.extend(launcher.ancestors().nth(2).map(Path::to_path_buf));
                }
            }
        }
        candidates.push(self.home.join("android-studio"));
        candidates.push(self.home.join("Applications/Android Studio.app"));
        // JetBrains Toolbox: apps/android-studio або apps/AndroidStudio/ch-0/<версія>.
        let toolbox = self.home.join(".local/share/JetBrains/Toolbox/apps");
        candidates.push(toolbox.join("android-studio"));
        let mut versions: Vec<PathBuf> =
            subdirs(&toolbox.join("AndroidStudio")).iter().flat_map(|channel| subdirs(channel)).collect();
        versions.sort_by_key(|p| std::cmp::Reverse(modified(p)));
        candidates.extend(versions);
        candidates.extend(self.system.iter().cloned());
        candidates.iter().find_map(|c| studio_root(c))
    }

    fn sdk(&self, project: &Path) -> Option<PathBuf> {
        // Gradle віддає перевагу local.properties, тож починаємо з нього.
        let local = fs::read_to_string(project.join("local.properties")).unwrap_or_default();
        let mut candidates: Vec<PathBuf> = local
            .lines()
            .filter_map(|l| l.trim().strip_prefix("sdk.dir")?.trim_start().strip_prefix('='))
            .map(|v| PathBuf::from(v.trim().replace("\\:", ":").replace("\\\\", "\\")))
            .collect();
        candidates.extend(self.sdk_vars.iter().cloned());
        for config in self.profiles(&[".config/Google", "Library/Application Support/Google", "AppData/Roaming/Google"]) {
            let text = fs::read_to_string(config.join("options/other.xml")).unwrap_or_default();
            candidates.extend(sdk_from_settings(&text, &self.home));
        }
        for dir in ["Android/Sdk", "Library/Android/sdk", "AppData/Local/Android/Sdk"] {
            candidates.push(self.home.join(dir));
        }
        candidates.into_iter().find(|p| is_sdk(p))
    }

    fn find(&self, project: &Path, paths: &Paths) -> Result<Tools, String> {
        let studio = match &paths.studio {
            Some(p) => studio_root(p).ok_or_else(|| format!("у {} немає Android Studio", p.display()))?,
            None => self.studio().ok_or(
                "Android Studio не знайдено. Вкажіть її теку: --android-studio DIR",
            )?,
        };
        let jdk = jdk(&studio)
            .ok_or_else(|| format!("в Android Studio ({}) немає вбудованого JDK (тека jbr)", studio.display()))?;
        let sdk = match &paths.sdk {
            Some(p) if is_sdk(p) => p.clone(),
            Some(p) => return Err(format!("у {} немає Android SDK", p.display())),
            None => self.sdk(project).ok_or(
                "Android SDK не знайдено. Вкажіть його теку: --android-sdk DIR. Якщо SDK ще не встановлено, \
                 його завантажує початкове налаштування Android Studio",
            )?,
        };
        Ok(Tools { studio, jdk, sdk })
    }
}

fn subdirs(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect()
}

fn modified(path: &Path) -> SystemTime {
    path.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH)
}

/// Корінь Studio. Для macOS приймає і `Android Studio.app`, і `Android Studio.app/Contents`.
fn studio_root(dir: &Path) -> Option<PathBuf> {
    [dir.to_path_buf(), dir.join("Contents")].into_iter().find(|d| {
        ["bin/studio.sh", "bin/studio", "bin/studio64.exe", "MacOS/studio"].iter().any(|f| d.join(f).is_file())
    })
}

fn jdk(studio: &Path) -> Option<PathBuf> {
    ["jbr", "jbr/Contents/Home", "jre", "jre/Contents/Home"]
        .iter()
        .map(|d| studio.join(d))
        .find(|d| d.join("bin").join(format!("java{}", env::consts::EXE_SUFFIX)).is_file())
}

fn is_sdk(dir: &Path) -> bool {
    ["platforms", "platform-tools", "build-tools", "licenses"].iter().any(|d| dir.join(d).is_dir())
}

/// Шлях до SDK з `options/other.xml`: `"android.sdk.path": "…"` або `name="android.sdk.path" value="…"`.
fn sdk_from_settings(text: &str, home: &Path) -> Option<PathBuf> {
    let (_, rest) = text.split_once("android.sdk.path\"")?;
    let value = rest.split('"').nth(1)?;
    Some(PathBuf::from(value.replace("\\\\", "\\").replace("$USER_HOME$", &home.to_string_lossy())))
}

pub fn project(root: &Path) -> PathBuf {
    root.join("android")
}

pub fn find(root: &Path, paths: &Paths) -> Result<Tools, String> {
    if !project(root).join("gradlew").is_file() {
        return Err("У репозиторії немає проєкту додатка (android/gradlew).".into());
    }
    Host::current().find(&project(root), paths)
}

/// Збирає release-APK і повертає шлях до нього.
pub fn build(root: &Path, tools: &Tools) -> Result<PathBuf, String> {
    let project = project(root);
    eprintln!(
        "Android Studio: {}\n  JDK: {}\n  Android SDK: {}",
        tools.studio.display(),
        tools.jdk.display(),
        tools.sdk.display()
    );
    let mut gradle = if cfg!(windows) {
        Command::new(project.join("gradlew.bat"))
    } else {
        // Через sh, бо біт виконання може загубитися під час копіювання репозиторію.
        let mut sh = Command::new("sh");
        sh.arg("gradlew");
        sh
    };
    // Без демона: інакше після збірки він ще кілька годин тримав би пам'ять, потрібну моделям.
    gradle
        .current_dir(&project)
        .args(["--no-daemon", "--console=plain", ":app:assembleRelease"])
        .env("JAVA_HOME", &tools.jdk)
        .env("ANDROID_HOME", &tools.sdk)
        // Застаріла змінна: якщо вона вказує на інший SDK, збірка зупиняється з помилкою.
        .env_remove("ANDROID_SDK_ROOT");
    crate::run(&mut gradle).map_err(|e| {
        format!(
            "Android-додаток не зібрано: {e}\nПричина в журналі Gradle вище. Якщо бракує SDK Platform чи ліцензії, \
             встановіть їх в Android Studio: Settings → Languages & Frameworks → Android SDK.\n\
             Зібрати Kerno без додатка: cargo dist --no-android"
        )
    })?;
    apk(&project.join("app/build/outputs/apk/release"))
}

/// APK, який Gradle описав в `output-metadata.json`.
fn apk(dir: &Path) -> Result<PathBuf, String> {
    let meta = dir.join("output-metadata.json");
    let text = fs::read_to_string(&meta).map_err(|e| format!("{}: {e}", meta.display()))?;
    let file = text
        .split_once("\"outputFile\"")
        .and_then(|(_, rest)| rest.split('"').nth(1))
        .ok_or_else(|| format!("{}: немає outputFile", meta.display()))?;
    if file.contains("unsigned") {
        return Err(format!("{file} не підписано, телефон його не встановить: задайте signingConfig для release"));
    }
    let path = dir.join(file);
    if path.is_file() { Ok(path) } else { Err(format!("{} не знайдено", path.display())) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(path: PathBuf) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "").unwrap();
    }

    fn studio(dir: &Path) {
        touch(dir.join("bin/studio.sh"));
        touch(dir.join("jbr/bin").join(format!("java{}", env::consts::EXE_SUFFIX)));
    }

    fn host(home: &Path) -> Host {
        Host { home: home.into(), system: vec![], sdk_vars: vec![], path: vec![] }
    }

    #[test]
    fn finds_studio_in_custom_dir_and_sdk_from_its_settings() {
        let tmp = tempfile::tempdir().unwrap();
        let (home, custom) = (tmp.path().join("home"), tmp.path().join("apps/my studio"));
        studio(&custom);
        fs::create_dir_all(home.join("sdks/android/platforms")).unwrap();
        let cache = home.join(".cache/Google/AndroidStudio2025.2");
        fs::create_dir_all(&cache).unwrap();
        fs::write(cache.join(".home"), custom.to_str().unwrap()).unwrap();
        let options = home.join(".config/Google/AndroidStudio2025.2/options");
        fs::create_dir_all(&options).unwrap();
        fs::write(options.join("other.xml"),
            r#"<component name="PropertiesComponent"><![CDATA[{"keyToString": {"android.sdk.path": "$USER_HOME$/sdks/android"}}]]>"#).unwrap();

        let tools = host(&home).find(&tmp.path().join("android"), &Paths::default()).unwrap();
        assert_eq!(tools.studio, custom);
        assert_eq!(tools.jdk, custom.join("jbr"));
        assert_eq!(tools.sdk, home.join("sdks/android"));
    }

    #[test]
    fn skips_removed_installs_and_prefers_local_properties() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let cache = home.join(".cache/Google/AndroidStudio2024.1");
        fs::create_dir_all(&cache).unwrap();
        fs::write(cache.join(".home"), "/removed/android-studio").unwrap();
        let toolbox = home.join(".local/share/JetBrains/Toolbox/apps/AndroidStudio/ch-0/251.1");
        studio(&toolbox);
        fs::create_dir_all(home.join("Android/Sdk/platforms")).unwrap();
        let project = tmp.path().join("android");
        fs::create_dir_all(&project).unwrap();
        let mut host = host(&home);
        host.sdk_vars = vec!["/removed/sdk".into()];
        let tools = host.find(&project, &Paths::default()).unwrap();
        assert_eq!((tools.studio, tools.sdk), (toolbox, home.join("Android/Sdk")));

        let own = tmp.path().join("own-sdk");
        fs::create_dir_all(own.join("platforms")).unwrap();
        fs::write(project.join("local.properties"), format!("# коментар\nsdk.dir={}\n", own.display())).unwrap();
        assert_eq!(host.find(&project, &Paths::default()).unwrap().sdk, own);
    }

    #[test]
    fn explains_what_is_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let host = host(tmp.path());
        let find = |paths: Paths| host.find(tmp.path(), &paths).unwrap_err();
        assert!(find(Paths::default()).contains("--android-studio"));
        studio(&tmp.path().join("android-studio"));
        assert!(find(Paths::default()).contains("--android-sdk"));
        assert!(find(Paths { studio: Some("/nowhere".into()), sdk: None }).contains("/nowhere"));
    }

    #[test]
    fn takes_only_a_signed_apk() {
        let tmp = tempfile::tempdir().unwrap();
        let write = |name: &str| {
            fs::write(tmp.path().join("output-metadata.json"),
                format!(r#"{{"elements": [{{"type": "SINGLE", "outputFile": "{name}"}}]}}"#)).unwrap();
            fs::write(tmp.path().join(name), "").unwrap();
        };
        write("app-release-unsigned.apk");
        assert!(apk(tmp.path()).unwrap_err().contains("signingConfig"));
        write("app-release.apk");
        assert_eq!(apk(tmp.path()).unwrap(), tmp.path().join("app-release.apk"));
    }
}
