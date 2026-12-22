//! Кілька готових моделей одночасно: ролі (розмова й код), довантаження за потреби
//! і вивантаження, коли не вистачає пам'яті.
//!
//! ```toml
//! # kerno.toml
//! [models]
//! chat = "mamaylm-gemma-3-4b"   # розмова українською
//! code = "qwen2.5-coder-7b"     # агент для коду
//! keep_loaded = "auto"          # auto — обидві в пам'яті, якщо вміщаються; all — завжди обидві; one — лише одна
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::hf::{HfModel, HfTokenizer, LoadOptions};
use crate::pipeline::{HfBundle, HfOptions};
use crate::router::Role;

/// Скільки моделей тримати в пам'яті одночасно.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum KeepLoaded {
    /// Друга модель лишається в пам'яті, якщо вільної RAM вистачає; інакше найдавніше вживана вивантажується.
    #[default]
    Auto,
    /// Ніколи не вивантажувати.
    All,
    /// Завжди лише одна модель (менше пам'яті, але перемикання 5–15 с).
    One,
}

/// Ролі моделей для рушія.
#[derive(Clone, Debug, Default)]
pub struct RolesConfig {
    /// Ім'я основної (розмовної) HF-моделі з `EngineConfig::hf` (порожньо — ім'я теки).
    pub chat_name: String,
    /// Модель для коду: (ім'я, параметри). None — увесь код іде в розмовну модель.
    pub code: Option<(String, HfOptions)>,
    /// Тека моделей: з неї можна вибрати будь-яку HF-модель для окремого повідомлення.
    pub models_dir: Option<PathBuf>,
    /// Параметри для моделей, вибраних з `models_dir` (`dir` підставляється).
    pub hf_template: HfOptions,
    pub keep_loaded: KeepLoaded,
    /// Корінь LoRA-адаптерів: `<root>/<модель>/<користувач>/`. None — `EngineConfig::adapters_dir`.
    pub adapters_root: Option<PathBuf>,
}

pub struct HfSlot {
    pub name: String,
    pub opts: HfOptions,
    pub role: Option<Role>,
    pub bundle: Option<Arc<HfBundle>>,
    /// Оцінка пам'яті після завантаження.
    pub est_bytes: u64,
    last_used: u64,
}

#[derive(Default)]
pub struct HfPool {
    pub slots: Vec<HfSlot>,
    pub keep: KeepLoaded,
    tick: u64,
}

/// Вільна пам'ять (MemAvailable з /proc/meminfo). None — невідомо (не Linux).
pub fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// Завантажує HF-модель з токенізатором (з квантизацією з `opts.quant`).
pub fn load_bundle(opts: &HfOptions) -> Result<HfBundle> {
    let t0 = Instant::now();
    let (model, tok) = load_model(&opts.dir, opts)?;
    tracing::info!(
        "HF-модель {} ({}, {:.2}B параметрів, {}, ваги {:.0} МБ) завантажена за {:.1} с",
        opts.dir.display(),
        model.cfg.architecture,
        model.total_params() as f64 / 1e9,
        model.quant.map_or("як у файлі".to_string(), |p| format!("{p:?}")),
        model.weight_bytes() as f64 / 1e6,
        t0.elapsed().as_secs_f32()
    );
    let draft = load_draft(opts, &model, &tok);
    Ok(HfBundle {
        model,
        tok,
        opts: opts.clone(),
        draft,
    })
}

fn load_model(path: &std::path::Path, opts: &HfOptions) -> Result<(HfModel, HfTokenizer)> {
    let load = LoadOptions { scale: opts.scale, quant: opts.quant };
    let (mut model, tok) = if crate::gguf::is_path(path) {
        let gguf = crate::gguf::Gguf::open(path)?;
        let model = HfModel::from_gguf(path, &gguf, load)?;
        let tok = HfTokenizer::from_gguf(path, &model.cfg, &gguf)?;
        (model, tok)
    } else {
        let model = HfModel::load_with(path, load)?;
        let tok = HfTokenizer::load(path, &model.cfg)?;
        (model, tok)
    };
    model.kv_precision = opts.kv;
    Ok((model, tok))
}

static DRAFTS: std::sync::OnceLock<std::collections::HashMap<PathBuf, PathBuf>> =
    std::sync::OnceLock::new();

/// Draft-моделі з `[models] drafts` у kerno.toml: тека моделі → тека draft-моделі.
pub fn set_drafts(map: std::collections::HashMap<PathBuf, PathBuf>) {
    let map = map
        .into_iter()
        .map(|(k, v)| (k.canonicalize().unwrap_or(k), v))
        .collect();
    let _ = DRAFTS.set(map);
}

/// Draft-модель для speculative decoding: `opts.draft`, `[models] drafts` або підтека `draft/` теки моделі.
/// Має бути меншою за основну і мати той самий токенізатор; інакше speculative decoding
/// вимикається з попередженням (основна модель працює як звичайно).
fn load_draft(opts: &HfOptions, model: &HfModel, tok: &HfTokenizer) -> Option<HfModel> {
    let key = opts.dir.canonicalize().unwrap_or_else(|_| opts.dir.clone());
    let mapped = DRAFTS.get().and_then(|m| m.get(&key).cloned());
    let dir = opts.draft.clone().or(mapped).or_else(|| {
        let d = opts.dir.join("draft");
        d.join("config.json").is_file().then_some(d)
    })?;
    let t0 = Instant::now();
    let check = || -> Result<HfModel> {
        let (d, dtok) = load_model(&dir, opts)?;
        let sample = "Привіт! Hello, world. fn main() { println!(\"{}\", 2 + 2); } 1234567890";
        anyhow::ensure!(
            dtok.encode(sample)? == tok.encode(sample)?
                && dtok.tok.get_vocab_size(true) == tok.tok.get_vocab_size(true),
            "токенізатор інший, ніж в основної моделі"
        );
        anyhow::ensure!(
            d.weight_bytes() * 2 <= model.weight_bytes(),
            "draft-модель має бути принаймні вдвічі меншою за основну ({:.0} МБ проти {:.0} МБ)",
            d.weight_bytes() as f64 / 1e6,
            model.weight_bytes() as f64 / 1e6
        );
        Ok(d)
    };
    match check() {
        Ok(d) => {
            tracing::info!(
                "draft-модель {} ({:.2}B, {:.0} МБ) для speculative decoding завантажена за {:.1} с",
                dir.display(),
                d.total_params() as f64 / 1e9,
                d.weight_bytes() as f64 / 1e6,
                t0.elapsed().as_secs_f32()
            );
            Some(d)
        }
        Err(e) => {
            tracing::warn!(
                "draft-модель {} не підходить: {e:#}; speculative decoding вимкнено",
                dir.display()
            );
            None
        }
    }
}

const MARGIN: u64 = 768 << 20;

impl HfPool {
    pub fn new(keep: KeepLoaded) -> Self {
        HfPool { slots: vec![], keep, tick: 0 }
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.slots.iter().position(|s| s.name == name)
    }

    pub fn role_slot(&self, role: Role) -> Option<usize> {
        self.slots.iter().position(|s| s.role == Some(role))
    }

    /// Модель, яка відповідала останньою (навіть якщо її вже вивантажено).
    pub fn last_used(&self) -> Option<usize> {
        (0..self.slots.len()).filter(|&i| self.slots[i].last_used > 0).max_by_key(|&i| self.slots[i].last_used)
    }

    pub fn add(&mut self, name: String, opts: HfOptions, role: Option<Role>) -> usize {
        if let Some(i) = self.find(&name) {
            if role.is_some() && self.slots[i].role.is_none() {
                self.slots[i].role = role;
            }
            return i;
        }
        let est_bytes = crate::hf::HfConfig::estimate_dir(&opts.dir, opts.quant).unwrap_or(0);
        self.slots.push(HfSlot {
            name,
            opts,
            role,
            bundle: None,
            est_bytes,
            last_used: 0,
        });
        self.slots.len() - 1
    }

    /// Вже завантажена модель (без довантаження).
    pub fn loaded(&self, idx: usize) -> Option<Arc<HfBundle>> {
        self.slots.get(idx).and_then(|s| s.bundle.clone())
    }

    pub fn loaded_names(&self) -> Vec<String> {
        self.slots
            .iter()
            .filter(|s| s.bundle.is_some())
            .map(|s| s.name.clone())
            .collect()
    }

    /// Вставляє вже завантажену модель (на старті рушія).
    pub fn put(&mut self, idx: usize, b: HfBundle) {
        self.tick += 1;
        let s = &mut self.slots[idx];
        s.est_bytes = s.est_bytes.max(b.model.weight_bytes() as u64);
        s.bundle = Some(Arc::new(b));
        s.last_used = self.tick;
    }

    /// Модель зі слота, за потреби довантажена. Якщо пам'яті не вистачає, спершу вивантажує
    /// найдавніше вживані інші моделі (за `keep`). Повертає модель і імена вивантажених.
    pub fn acquire(&mut self, idx: usize) -> Result<(Arc<HfBundle>, Vec<String>)> {
        self.tick += 1;
        let tick = self.tick;
        if let Some(b) = self.slots[idx].bundle.clone() {
            self.slots[idx].last_used = tick;
            return Ok((b, vec![]));
        }
        let need = self.slots[idx].est_bytes + MARGIN;
        let mut others: Vec<usize> = (0..self.slots.len())
            .filter(|&i| i != idx && self.slots[i].bundle.is_some())
            .collect();
        others.sort_by_key(|&i| self.slots[i].last_used);
        let mut evict = Vec::new();
        match self.keep {
            KeepLoaded::All => {}
            KeepLoaded::One => evict = others,
            KeepLoaded::Auto => match mem_available() {
                // Невідомо, скільки пам'яті: безпечніше тримати одну модель.
                None => evict = others,
                Some(mut avail) => {
                    for i in others {
                        if avail >= need {
                            break;
                        }
                        avail += self.slots[i].est_bytes;
                        evict.push(i);
                    }
                }
            },
        }
        let mut names = Vec::new();
        for i in evict {
            tracing::info!(
                "вивантажую модель {} (~{:.1} ГБ), щоб звільнити пам'ять для {}",
                self.slots[i].name,
                self.slots[i].est_bytes as f64 / 1e9,
                self.slots[idx].name
            );
            self.slots[i].bundle = None;
            names.push(self.slots[i].name.clone());
        }
        let b = Arc::new(load_bundle(&self.slots[idx].opts)?);
        let s = &mut self.slots[idx];
        s.est_bytes = b.model.weight_bytes() as u64;
        s.bundle = Some(Arc::clone(&b));
        s.last_used = tick;
        Ok((b, names))
    }

    /// Вивантажує всі моделі (перед перемиканням основної моделі, щоб не тримати дві копії).
    pub fn unload_all(&mut self) {
        for s in &mut self.slots {
            s.bundle = None;
        }
    }
}
