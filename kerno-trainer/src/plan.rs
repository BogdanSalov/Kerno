//! Що й куди: файли робочої теки, команди kerno-train для кожного кроку, оцінки пам'яті.
//!
//! Робоча тека (за замовчуванням `~/kerno-навчання`):
//!   tokenizer.json, data/train.bin, data/val.bin, config.json,
//!   pretrain/ (+ best/), sft/ (+ best/), dialogs-example.jsonl

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::runner::Task;

/// Розміри, які має сенс пропонувати: більші не вчаться на CPU за розумний час.
pub const SIZES: &[(&str, &str, &str)] = &[
    ("tiny", "Крихітна", "Перевірити, що все працює: хвилини на навчання, текст ледь схожий на слова."),
    ("small", "Мала", "Найкраща для ноутбука: за ніч навчається писати прості зв'язні речення."),
    ("base", "Середня", "Помітно розумніша, але на CPU це дні навчання й кілька ГБ пам'яті."),
    ("medium", "Велика", "Лише для сервера з відеокартою NVIDIA."),
];

pub fn size_title(name: &str) -> &'static str {
    SIZES.iter().find(|s| s.0 == name).map_or("", |s| s.1)
}

/// Параметри етапу навчання, які видно у вікні.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Hyper {
    pub steps: u64,
    pub batch: u64,
    pub seq_len: u64,
    pub lr: f64,
    pub warmup: u64,
}

impl Hyper {
    pub fn pretrain() -> Self {
        Hyper { steps: 5000, batch: 16, seq_len: 256, lr: 1e-3, warmup: 200 }
    }
    pub fn sft() -> Self {
        Hyper { steps: 1000, batch: 8, seq_len: 256, lr: 3e-4, warmup: 50 }
    }
    pub fn tokens_per_step(&self) -> u64 {
        self.batch * self.seq_len
    }
    fn args(&self) -> Vec<String> {
        let steps = self.steps.max(1);
        // Графік на ~400 точок, валідація й збереження ~25 разів за навчання.
        let log = (steps / 400).clamp(1, 50);
        let eval = (steps / 25).clamp(25, 1000);
        let mut a = vec![];
        for (k, v) in [
            ("--steps", steps.to_string()),
            ("--batch", self.batch.max(1).to_string()),
            ("--seq-len", self.seq_len.max(8).to_string()),
            ("--lr", format!("{:e}", self.lr)),
            ("--min-lr", format!("{:e}", self.lr / 10.0)),
            ("--warmup", self.warmup.min(steps / 2).to_string()),
            ("--log-every", log.to_string()),
            ("--eval-every", eval.to_string()),
            ("--save-every", eval.to_string()),
        ] {
            a.push(k.to_string());
            a.push(v);
        }
        a
    }
}

impl Default for Hyper {
    fn default() -> Self {
        Hyper::pretrain()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Pretrain,
    Sft,
}

impl Stage {
    pub fn dir_name(self) -> &'static str {
        match self {
            Stage::Pretrain => "pretrain",
            Stage::Sft => "sft",
        }
    }
}

pub struct Work {
    pub root: PathBuf,
}

/// Стан збереженого навчання (`train_state.json` від kerno-train).
#[derive(Deserialize, Default, Debug)]
pub struct Saved {
    pub step: u64,
    pub best_val: Option<f32>,
}

impl Work {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Work { root: root.into() }
    }
    pub fn tokenizer(&self) -> PathBuf {
        self.root.join("tokenizer.json")
    }
    pub fn train_bin(&self) -> PathBuf {
        self.root.join("data/train.bin")
    }
    pub fn val_bin(&self) -> PathBuf {
        self.root.join("data/val.bin")
    }
    pub fn config(&self) -> PathBuf {
        self.root.join("config.json")
    }
    pub fn stage(&self, s: Stage) -> PathBuf {
        self.root.join(s.dir_name())
    }
    /// Модель етапу: найкраща на перевірці (`best/`), а без перевірочних даних — остання збережена.
    pub fn best(&self, s: Stage) -> PathBuf {
        let best = self.stage(s).join("best");
        if best.join("model.safetensors").is_file() || !self.stage(s).join("model.safetensors").is_file() {
            best
        } else {
            self.stage(s)
        }
    }
    pub fn example_dialogs(&self) -> PathBuf {
        self.root.join("dialogs-example.jsonl")
    }

    pub fn has_data(&self) -> bool {
        self.tokenizer().is_file() && self.train_bin().is_file()
    }
    pub fn has_model(&self, s: Stage) -> bool {
        self.best(s).join("model.safetensors").is_file()
    }
    /// Збережене (можливо, незавершене) навчання етапу.
    pub fn saved(&self, s: Stage) -> Option<Saved> {
        let dir = self.stage(s);
        if !dir.join("model.safetensors").is_file() {
            return None;
        }
        std::fs::read_to_string(dir.join("train_state.json")).ok().and_then(|t| serde_json::from_str(&t).ok())
    }
    /// Розмір моделі, з якою почато претрейн (з config.json робочої теки).
    pub fn config_preset(&self) -> Option<String> {
        let t = std::fs::read_to_string(self.config()).ok()?;
        let v: serde_json::Value = serde_json::from_str(&t).ok()?;
        let name = v["name"].as_str()?;
        Some(if name == "target" { "small".into() } else { name.into() })
    }

    fn p(path: PathBuf) -> String {
        path.to_string_lossy().into_owned()
    }

    /// Крок 1: токенізатор і бінарний корпус.
    pub fn prepare(&self, files: &[PathBuf], vocab: u64) -> Vec<Task> {
        let files: Vec<String> = files.iter().map(|f| f.to_string_lossy().into_owned()).collect();
        let mut tok = vec!["tokenizer".to_string()];
        tok.extend(files.iter().cloned());
        tok.extend(["--vocab-size".into(), vocab.to_string(), "--out".into(), Self::p(self.tokenizer())]);
        let mut prep = vec!["prepare".to_string()];
        prep.extend(files);
        prep.extend([
            "--tokenizer".into(),
            Self::p(self.tokenizer()),
            "--out-train".into(),
            Self::p(self.train_bin()),
            "--out-val".into(),
            Self::p(self.val_bin()),
            "--val-fraction".into(),
            "0.02".into(),
        ]);
        vec![Task { label: "Навчаю токенізатор".into(), args: tok }, Task { label: "Готую корпус".into(), args: prep }]
    }

    /// Крок 3: претрейн. Без `resume` — з нуля, з конфігом обраного розміру.
    pub fn pretrain(&self, size: &str, h: &Hyper, resume: bool) -> Vec<Task> {
        let mut tasks = Vec::new();
        if !resume {
            tasks.push(Task {
                label: "Створюю модель".into(),
                args: ["init-config", "--size", size, "--tokenizer"]
                    .iter()
                    .map(|s| s.to_string())
                    .chain([Self::p(self.tokenizer()), "--out".into(), Self::p(self.config())])
                    .collect(),
            });
        }
        let mut a: Vec<String> = vec!["pretrain".into(), "--config".into(), Self::p(self.config()), "--tokenizer".into(), Self::p(self.tokenizer())];
        a.extend(["--data".into(), Self::p(self.train_bin()), "--out".into(), Self::p(self.stage(Stage::Pretrain))]);
        if self.val_bin().is_file() {
            a.extend(["--val".into(), Self::p(self.val_bin())]);
        }
        a.extend(h.args());
        a.push("--progress-json".into());
        if resume {
            a.push("--resume".into());
        }
        tasks.push(Task { label: "Навчаю модель".into(), args: a });
        tasks
    }

    /// Крок 4: SFT на діалогах, стартуючи з найкращого претрейну.
    pub fn sft(&self, dialogs: &Path, val: Option<&Path>, h: &Hyper, resume: bool) -> Vec<Task> {
        let mut a: Vec<String> = vec!["sft".into(), "--init".into(), Self::p(self.best(Stage::Pretrain)), "--tokenizer".into(), Self::p(self.tokenizer())];
        a.extend(["--data".into(), dialogs.to_string_lossy().into_owned(), "--out".into(), Self::p(self.stage(Stage::Sft))]);
        if let Some(v) = val {
            a.extend(["--val".into(), v.to_string_lossy().into_owned()]);
        }
        a.extend(h.args());
        a.push("--progress-json".into());
        if resume {
            a.push("--resume".into());
        }
        vec![Task { label: "Вчу вести розмову".into(), args: a }]
    }

    pub fn sample(&self, s: Stage, prompt: &str, chat: bool, temperature: f32) -> Task {
        let mut a: Vec<String> = vec!["sample".into(), "--checkpoint".into(), Self::p(self.best(s)), "--prompt".into(), prompt.into()];
        a.extend(["--temperature".into(), format!("{temperature}"), "--max-new".into(), "160".into()]);
        // Інше зерно щоразу, щоб «Ще раз» давало інший варіант.
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        a.extend(["--seed".into(), seed.to_string()]);
        if chat {
            a.push("--chat".into());
        }
        Task { label: "Генерую".into(), args: a }
    }

    /// Зразок діалогів. Наявний файл не перезаписується: користувач міг уже дописати свої.
    pub fn write_example_dialogs(&self) -> std::io::Result<PathBuf> {
        let p = self.example_dialogs();
        if !p.exists() {
            std::fs::create_dir_all(&self.root)?;
            std::fs::write(&p, EXAMPLE_DIALOGS)?;
        }
        Ok(p)
    }
}

const EXAMPLE_DIALOGS: &str = concat!(
    r#"{"messages":[{"role":"user","content":"Привіт! Як справи?"},{"role":"assistant","content":"Привіт! Усе добре, дякую. Чим можу допомогти?"}]}"#,
    "\n",
    r#"{"messages":[{"role":"user","content":"Як мене звати?"},{"role":"assistant","content":"Вас звати Богдан."}],"memory":["Мене звати Богдан"]}"#,
    "\n",
    r#"{"messages":[{"role":"user","content":"Скільки буде 2 + 3?"},{"role":"assistant","content":"2 + 3 = 5."}]}"#,
    "\n",
    r#"{"messages":[{"role":"user","content":"Порадь, що почитати ввечері."},{"role":"assistant","content":"Спробуйте «Тигролови» Івана Багряного: це захоплива пригодницька книжка."},{"role":"user","content":"А щось коротше?"},{"role":"assistant","content":"Тоді новели Михайла Коцюбинського, наприклад «Intermezzo»."}]}"#,
    "\n",
);

/// Скільки діалогів у JSONL і перша помилка, якщо рядок не схожий на діалог.
pub fn check_dialogs(path: &Path) -> Result<usize, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut n = 0;
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("рядок {}: не JSON ({e})", i + 1))?;
        let msgs = v["messages"].as_array().ok_or(format!("рядок {}: немає поля \"messages\"", i + 1))?;
        if !msgs.iter().any(|m| m["role"] == "assistant") {
            return Err(format!("рядок {}: немає відповіді з \"role\":\"assistant\"", i + 1));
        }
        n += 1;
    }
    if n == 0 {
        return Err("у файлі немає діалогів".into());
    }
    Ok(n)
}

/// Текстові файли з вибраних файлів і тек (теки — рекурсивно).
pub fn corpus_files(chosen: &[PathBuf]) -> Vec<PathBuf> {
    fn walk(p: &Path, out: &mut Vec<PathBuf>) {
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.path()).collect();
            entries.sort();
            for e in entries {
                if !e.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')) {
                    walk(&e, out);
                }
            }
        } else if p.extension().is_some_and(|e| ["txt", "jsonl", "md"].iter().any(|x| e.eq_ignore_ascii_case(x))) {
            out.push(p.to_path_buf());
        }
    }
    let mut out = Vec::new();
    for c in chosen {
        walk(c, &mut out);
    }
    out.dedup();
    out
}

pub fn total_size(files: &[PathBuf]) -> u64 {
    files.iter().filter_map(|f| f.metadata().ok()).map(|m| m.len()).sum()
}

/// Оцінка пам'яті на навчання: ваги, градієнти й два моменти AdamW (по f32) плюс активації.
/// Коефіцієнти заміряно на tiny (1.2 ГБ) і small (2.9 ГБ) з batch 16 × 256 (кожна проміжна матриця
/// зберігається для зворотного проходу, а SSM-скан тримає стан d_inner × d_state на кожен токен).
pub fn train_memory(cfg: &serde_json::Value, params: u64, h: &Hyper) -> u64 {
    let g = |k: &str| cfg[k].as_u64().unwrap_or(0);
    let tokens = h.batch * h.seq_len;
    let per_token_layer = g("d_inner") * g("d_state") * 4 + g("d_model") * 24 + g("d_ff") * g("top_k").max(1) * 6;
    let act = tokens * (g("n_layers") * per_token_layer + g("vocab") * 3) * 4;
    params * 16 + act + 400_000_000
}

/// Оперативна пам'ять комп'ютера: (усього, доступно), байти.
pub fn system_memory() -> Option<(u64, u64)> {
    let t = std::fs::read_to_string("/proc/meminfo").ok()?;
    let get = |k: &str| t.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()).map(|kb| kb * 1024);
    Some((get("MemTotal:")?, get("MemAvailable:")?))
}

/// Тека моделей Kerno: поруч із програмою (готовий образ), у корені репозиторію або в поточній теці.
pub fn guess_models_dir() -> Option<PathBuf> {
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let candidates = [exe_dir.join("models"), exe_dir.join("../../models"), PathBuf::from("models")];
    candidates.into_iter().find(|p| p.is_dir()).map(|p| p.canonicalize().unwrap_or(p))
}

/// Ім'я теки моделі: лише літери, цифри, `-` і `_`.
pub fn model_name(s: &str) -> String {
    let n: String = s.trim().chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect();
    n.trim_matches('-').to_string()
}

/// Скопіювати навчену модель у теку моделей Kerno, щоб вона з'явилась у виборі моделей.
pub fn install(from: &Path, models_dir: &Path, name: &str) -> Result<PathBuf, String> {
    let name = model_name(name);
    if name.is_empty() {
        return Err("вкажіть назву моделі".into());
    }
    let dst = models_dir.join(&name);
    std::fs::create_dir_all(&dst).map_err(|e| format!("{}: {e}", dst.display()))?;
    for f in ["config.json", "model.safetensors", "tokenizer.json"] {
        let src = from.join(f);
        if !src.is_file() {
            return Err(format!("у {} немає {f}", from.display()));
        }
        // Через тимчасовий файл: сервер може саме читати попередню версію.
        let tmp = dst.join(format!("{f}.tmp"));
        std::fs::copy(&src, &tmp).map_err(|e| format!("{f}: {e}"))?;
        std::fs::rename(&tmp, dst.join(f)).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has(t: &Task, a: &str, b: &str) -> bool {
        t.args.windows(2).any(|w| w[0] == a && w[1] == b)
    }

    #[test]
    fn prepare_makes_tokenizer_then_corpus() {
        let w = Work::new("/r");
        let t = w.prepare(&[PathBuf::from("/c/a.txt")], 8000);
        assert_eq!(t[0].args[..2], ["tokenizer", "/c/a.txt"]);
        assert!(has(&t[0], "--vocab-size", "8000") && has(&t[0], "--out", "/r/tokenizer.json"));
        assert_eq!(t[1].args[0], "prepare");
        assert!(has(&t[1], "--out-train", "/r/data/train.bin"));
    }

    #[test]
    fn pretrain_from_scratch_and_resume() {
        let w = Work::new("/r");
        let h = Hyper::pretrain();
        let fresh = w.pretrain("small", &h, false);
        assert_eq!(fresh.len(), 2);
        assert!(has(&fresh[0], "--size", "small"));
        let train = &fresh[1];
        assert!(has(train, "--out", "/r/pretrain") && has(train, "--steps", "5000"));
        assert!(train.args.contains(&"--progress-json".into()) && !train.args.contains(&"--resume".into()));
        // немає val.bin — без --val
        assert!(!train.args.contains(&"--val".into()));
        let again = w.pretrain("small", &h, true);
        assert_eq!(again.len(), 1);
        assert!(again[0].args.contains(&"--resume".into()));
    }

    #[test]
    fn hyper_args_scale_with_steps() {
        let mut h = Hyper::pretrain();
        h.steps = 100;
        h.warmup = 500;
        let t = Work::new("/r").pretrain("tiny", &h, true);
        assert!(has(&t[0], "--eval-every", "25") && has(&t[0], "--log-every", "1"));
        // warmup не довший за половину навчання
        assert!(has(&t[0], "--warmup", "50"));
    }

    #[test]
    fn sft_starts_from_best_pretrain() {
        let w = Work::new("/r");
        let t = w.sft(Path::new("/d.jsonl"), None, &Hyper::sft(), false);
        assert!(has(&t[0], "--init", "/r/pretrain/best") && has(&t[0], "--out", "/r/sft"));
    }

    #[test]
    fn example_dialogs_are_valid() {
        let dir = tempfile::tempdir().unwrap();
        let w = Work::new(dir.path());
        let p = w.write_example_dialogs().unwrap();
        assert_eq!(check_dialogs(&p), Ok(4));
        std::fs::write(&p, format!("{EXAMPLE_DIALOGS}{}", EXAMPLE_DIALOGS.lines().next().unwrap())).unwrap();
        w.write_example_dialogs().unwrap();
        assert_eq!(check_dialogs(&p), Ok(5), "дописані діалоги лишаються");
        std::fs::write(&p, "{\"messages\":[{\"role\":\"user\",\"content\":\"а\"}]}\n").unwrap();
        assert!(check_dialogs(&p).unwrap_err().contains("assistant"));
        std::fs::write(&p, "не json\n").unwrap();
        assert!(check_dialogs(&p).unwrap_err().starts_with("рядок 1"));
    }

    #[test]
    fn corpus_walks_folders_and_skips_other_files() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        std::fs::create_dir_all(d.join("sub/.git")).unwrap();
        for f in ["a.txt", "sub/b.jsonl", "sub/c.png", "sub/.git/x.txt", "d.MD"] {
            std::fs::write(d.join(f), "текст").unwrap();
        }
        let files = corpus_files(&[d.to_path_buf()]);
        let names: Vec<_> = files.iter().map(|f| f.strip_prefix(d).unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["a.txt", "d.MD", "sub/b.jsonl"]);
        assert_eq!(total_size(&files), 3 * "текст".len() as u64);
    }

    #[test]
    fn install_copies_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("best");
        std::fs::create_dir_all(&src).unwrap();
        assert!(install(&src, dir.path(), "моя").unwrap_err().contains("немає"));
        for f in ["config.json", "model.safetensors", "tokenizer.json"] {
            std::fs::write(src.join(f), f).unwrap();
        }
        let dst = install(&src, &dir.path().join("models"), " Моя модель/1 ").unwrap();
        assert!(dst.ends_with("Моя-модель-1"));
        assert_eq!(std::fs::read_to_string(dst.join("model.safetensors")).unwrap(), "model.safetensors");
        assert!(!dst.join("model.safetensors.tmp").exists());
        assert!(install(&src, dir.path(), "///").is_err());
    }

    #[test]
    fn saved_state_and_preset() {
        let dir = tempfile::tempdir().unwrap();
        let w = Work::new(dir.path());
        assert!(w.saved(Stage::Pretrain).is_none());
        std::fs::create_dir_all(w.stage(Stage::Pretrain)).unwrap();
        std::fs::write(w.stage(Stage::Pretrain).join("model.safetensors"), "").unwrap();
        std::fs::write(w.stage(Stage::Pretrain).join("train_state.json"), r#"{"step":300,"best_val":4.5,"stage":"pretrain"}"#).unwrap();
        assert_eq!(w.saved(Stage::Pretrain).unwrap().step, 300);
        // без перевірки best/ немає: беремо останній чекпойнт
        assert!(w.has_model(Stage::Pretrain));
        assert_eq!(w.best(Stage::Pretrain), w.stage(Stage::Pretrain));
        std::fs::create_dir_all(w.stage(Stage::Pretrain).join("best")).unwrap();
        std::fs::write(w.stage(Stage::Pretrain).join("best/model.safetensors"), "").unwrap();
        assert!(w.best(Stage::Pretrain).ends_with("best"));
        std::fs::write(w.config(), r#"{"name":"target"}"#).unwrap();
        assert_eq!(w.config_preset().as_deref(), Some("small"));
    }
}
