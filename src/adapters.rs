//! Реєстр LoRA-адаптерів користувачів: версії, активна версія, відкат і вливання в модель.
//!
//! data/adapters/<user>/
//!   v1.safetensors, v1.json   — ваги адаптера та метадані (втрати до/після, чи прийнято)
//!   state.json                — активна версія і до якого моменту журналу вже навчено

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::model::Model;
use crate::sessions::FilterReport;

/// Налаштування LoRA: W' = W + (alpha / rank) · B·A, де A: [rank, in], B: [out, rank].
/// `targets` — групи шарів з адаптерами: attn, cross, ssm, expert, router, head, mem.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraSpec {
    pub rank: usize,
    pub alpha: f64,
    pub targets: Vec<String>,
    /// HF-моделі: адаптери лише в останніх N шарах (0 — у всіх).
    #[serde(default)]
    pub layers: usize,
}

impl LoraSpec {
    pub fn scale(&self) -> f64 {
        self.alpha / self.rank as f64
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdapterMeta {
    pub version: u32,
    pub created_ms: u64,
    pub lora: LoraSpec,
    pub steps: usize,
    pub filter: FilterReport,
    pub session_loss_before: f32,
    pub session_loss_after: f32,
    pub control_loss_before: Option<f32>,
    pub control_loss_after: Option<f32>,
    pub accepted: bool,
    pub reason: String,
}

/// Результат донавчання адаптера.
#[derive(Debug)]
pub enum LoraOutcome {
    /// Замало якісних прикладів — навчання не запускалось.
    Skipped { reason: String },
    Trained(AdapterMeta),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AdapterState {
    pub active: Option<u32>,
    /// Репліки журналу з ts ≤ цього значення вже використані для навчання.
    pub trained_until_ms: u64,
}

#[derive(Clone)]
pub struct AdapterStore {
    pub root: PathBuf,
}

impl AdapterStore {
    pub fn user_dir(&self, user: &str) -> PathBuf {
        self.root.join(user)
    }
    pub fn weights_path(&self, user: &str, v: u32) -> PathBuf {
        self.user_dir(user).join(format!("v{v}.safetensors"))
    }
    pub fn meta_path(&self, user: &str, v: u32) -> PathBuf {
        self.user_dir(user).join(format!("v{v}.json"))
    }

    pub fn state(&self, user: &str) -> AdapterState {
        std::fs::read_to_string(self.user_dir(user).join("state.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save_state(&self, user: &str, st: &AdapterState) -> Result<()> {
        std::fs::create_dir_all(self.user_dir(user))?;
        std::fs::write(
            self.user_dir(user).join("state.json"),
            serde_json::to_string_pretty(st)?,
        )?;
        Ok(())
    }

    pub fn save_meta(&self, user: &str, m: &AdapterMeta) -> Result<()> {
        std::fs::create_dir_all(self.user_dir(user))?;
        std::fs::write(
            self.meta_path(user, m.version),
            serde_json::to_string_pretty(m)?,
        )?;
        Ok(())
    }

    /// Зберігає опис навченої версії, активує її, якщо вона прийнята, і запам'ятовує,
    /// до якої репліки журнал уже використано.
    pub(crate) fn publish(&self, user: &str, meta: &AdapterMeta, trained_until_ms: u64) -> Result<()> {
        self.save_meta(user, meta)?;
        let mut state = self.state(user);
        if meta.accepted {
            state.active = Some(meta.version);
        }
        state.trained_until_ms = trained_until_ms;
        self.save_state(user, &state)
    }

    /// Перелік версій для командного рядка; активну позначено зірочкою.
    pub fn summary(&self, user: &str) -> String {
        let active = self.state(user).active;
        let mut out = String::new();
        for m in self.list(user) {
            out.push_str(&format!(
                "{} v{:<3} {} прикладів {:>3}  {}\n",
                if Some(m.version) == active { "*" } else { " " },
                m.version,
                if m.accepted { "прийнято " } else { "відхилено" },
                m.filter.used,
                m.reason
            ));
        }
        out + &active_line(active)
    }

    /// Усі версії, від старшої до новішої.
    pub fn list(&self, user: &str) -> Vec<AdapterMeta> {
        let mut v: Vec<AdapterMeta> = std::fs::read_dir(self.user_dir(user))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.starts_with('v') && n.ends_with(".json")
            })
            .filter_map(|e| serde_json::from_str(&std::fs::read_to_string(e.path()).ok()?).ok())
            .collect();
        v.sort_by_key(|m| m.version);
        v
    }

    pub fn next_version(&self, user: &str) -> u32 {
        self.list(user).last().map_or(1, |m| m.version + 1)
    }

    pub fn active_meta(&self, user: &str) -> Option<AdapterMeta> {
        let a = self.state(user).active?;
        self.list(user).into_iter().find(|m| m.version == a)
    }

    /// Відкат: до вказаної прийнятої версії, `Some(0)` — до базової моделі без адаптера,
    /// `None` — до попередньої прийнятої версії перед активною.
    pub fn rollback(&self, user: &str, to: Option<u32>) -> Result<Option<u32>> {
        let mut st = self.state(user);
        let list = self.list(user);
        let target = match to {
            Some(0) => None,
            Some(v) => match list.iter().find(|m| m.version == v) {
                Some(m) if m.accepted => Some(v),
                Some(_) => bail!("версія v{v} не пройшла перевірку, її не можна активувати"),
                None => bail!("немає версії v{v}"),
            },
            None => {
                let cur = st.active.unwrap_or(0);
                list.iter()
                    .rev()
                    .find(|m| m.accepted && m.version < cur)
                    .map(|m| m.version)
            }
        };
        st.active = target;
        self.save_state(user, &st)?;
        Ok(target)
    }

    /// Вливає активний адаптер у модель (f32-ваги). Повертає версію, якщо вона є.
    pub fn apply_active(&self, user: &str, model: &mut Model) -> Result<Option<u32>> {
        let Some(meta) = self.active_meta(user) else {
            return Ok(None);
        };
        merge_lora(
            model,
            &self.weights_path(user, meta.version),
            meta.lora.scale(),
        )?;
        Ok(Some(meta.version))
    }
}

/// Рядок для командного рядка про активну версію адаптера.
pub fn active_line(active: Option<u32>) -> String {
    format!("активна: {}", active.map_or("базова модель".into(), |v| format!("v{v}")))
}

fn read_f32(st: &SafeTensors, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let t = st.tensor(name)?;
    let v = crate::buf::floats(t.dtype(), t.data()).with_context(|| format!("{name}: непідтримуваний тип {:?}", t.dtype()))?;
    Ok((v, t.shape().to_vec()))
}

/// W += scale · B·A для кожної пари `<шар>.lora_a` / `<шар>.lora_b` з файлу.
pub fn merge_lora(model: &mut Model, path: &std::path::Path, scale: f64) -> Result<usize> {
    let bytes = std::fs::read(path).with_context(|| format!("адаптер {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes)?;
    let mut n = 0;
    for name in st.names() {
        let Some(base) = name.strip_suffix(".lora_a") else {
            continue;
        };
        let (a, sa) = read_f32(&st, name)?;
        let (b, sb) = read_f32(&st, &format!("{base}.lora_b"))?;
        let (r, in_dim, out_dim) = (sa[0], sa[1], sb[0]);
        anyhow::ensure!(sb[1] == r, "{base}: ранги A і B не збігаються");
        let lin = model
            .linear_mut(base)
            .with_context(|| format!("у моделі немає шару {base}"))?;
        anyhow::ensure!(
            lin.in_dim == in_dim && lin.out_dim == out_dim,
            "{base}: розміри адаптера не збігаються з шаром"
        );
        let mut delta = vec![0f32; out_dim * in_dim];
        for o in 0..out_dim {
            for k in 0..r {
                let bk = b[o * r + k] * scale as f32;
                if bk == 0.0 {
                    continue;
                }
                let row = &a[k * in_dim..(k + 1) * in_dim];
                for (dst, av) in delta[o * in_dim..(o + 1) * in_dim].iter_mut().zip(row) {
                    *dst += bk * av;
                }
            }
        }
        lin.add_delta(&delta)?;
        n += 1;
    }
    Ok(n)
}
