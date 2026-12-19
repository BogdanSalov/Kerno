//! Дані для навчання: суцільний потік токенів (претрейн) і діалоги (SFT).

use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use rand::rngs::StdRng;
use rand::Rng;
use serde::Deserialize;

use super::model::MemoryBatch;
use crate::memory::embed_text;
use crate::tokenizer::Tokenizer;

/// Потік токенів з файлу `prepare` (u32 little-endian).
pub struct TokenDataset {
    pub tokens: Vec<u32>,
}

pub struct Batch {
    pub input: Tensor,
    pub target: Tensor,
    /// Маска втрат [B, T] (лише для SFT).
    pub mask: Option<Tensor>,
    pub memory: Option<MemoryBatch>,
}

impl TokenDataset {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("не вдалося прочитати {}", path.display()))?;
        let tokens: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok(TokenDataset { tokens })
    }

    fn make(&self, starts: &[usize], t: usize, dev: &Device) -> Result<Batch> {
        let mut inp = Vec::with_capacity(starts.len() * t);
        let mut tgt = Vec::with_capacity(starts.len() * t);
        for &s in starts {
            inp.extend_from_slice(&self.tokens[s..s + t]);
            tgt.extend_from_slice(&self.tokens[s + 1..s + t + 1]);
        }
        let b = starts.len();
        Ok(Batch {
            input: Tensor::from_vec(inp, (b, t), dev)?,
            target: Tensor::from_vec(tgt, (b, t), dev)?,
            mask: None,
            memory: None,
        })
    }

    /// Випадкові вікна довжини `t`.
    pub fn sample(&self, rng: &mut StdRng, b: usize, t: usize, dev: &Device) -> Result<Batch> {
        if self.tokens.len() <= t + 1 {
            bail!(
                "у датасеті лише {} токенів, а seq_len = {t}",
                self.tokens.len()
            );
        }
        let starts: Vec<usize> = (0..b)
            .map(|_| rng.random_range(0..self.tokens.len() - t - 1))
            .collect();
        self.make(&starts, t, dev)
    }

    /// Фіксовані рівномірно розставлені вікна для валідації.
    pub fn eval_batches(&self, n: usize, b: usize, t: usize, dev: &Device) -> Result<Vec<Batch>> {
        let span = self.tokens.len().saturating_sub(t + 1);
        if span == 0 {
            bail!("валідаційний датасет закороткий для seq_len = {t}");
        }
        let total = n * b;
        (0..n)
            .map(|i| {
                let starts: Vec<usize> = (0..b).map(|j| (i * b + j) * span / total).collect();
                self.make(&starts, t, dev)
            })
            .collect()
    }
}

#[derive(Deserialize, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub think: bool,
}

#[derive(Deserialize, Clone)]
pub struct Dialog {
    pub messages: Vec<Message>,
    #[serde(default)]
    pub memory: Vec<String>,
}

impl Dialog {
    /// Одна пара «питання → відповідь».
    pub fn single(user: &str, assistant: &str, memory: Vec<String>) -> Self {
        Dialog {
            messages: vec![
                Message {
                    role: "user".into(),
                    content: user.into(),
                    think: false,
                },
                Message {
                    role: "assistant".into(),
                    content: assistant.into(),
                    think: false,
                },
            ],
            memory,
        }
    }
}

struct SftExample {
    ids: Vec<u32>,
    /// mask[i] = 1, якщо передбачення ids[i] входить у втрати (лише відповіді асистента).
    mask: Vec<f32>,
    memory: Vec<String>,
}

/// Діалоги з JSONL:
/// `{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…","think":false}],"memory":["факт"]}`
pub struct SftDataset {
    examples: Vec<SftExample>,
    pad: u32,
    mem_dim: usize,
    max_memory: usize,
}

impl SftDataset {
    pub fn load(path: &Path, tok: &Tokenizer, mem_dim: usize, max_memory: usize) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("не вдалося прочитати {}", path.display()))?;
        let mut dialogs = Vec::new();
        for (n, line) in text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            dialogs.push(
                serde_json::from_str::<Dialog>(line)
                    .with_context(|| format!("{}:{}", path.display(), n + 1))?,
            );
        }
        Self::from_dialogs(&dialogs, tok, mem_dim, max_memory)
            .with_context(|| path.display().to_string())
    }

    pub fn from_dialogs(
        dialogs: &[Dialog],
        tok: &Tokenizer,
        mem_dim: usize,
        max_memory: usize,
    ) -> Result<Self> {
        let sp = tok.specials();
        let mut examples = Vec::new();
        for (n, d) in dialogs.iter().enumerate() {
            let mut ids = vec![sp.bos];
            let mut mask = vec![0.0];
            for m in &d.messages {
                match m.role.as_str() {
                    "user" => {
                        let enc = tok.encode(&m.content);
                        ids.push(sp.user);
                        mask.push(0.0);
                        mask.extend(std::iter::repeat_n(0.0, enc.len()));
                        ids.extend(enc);
                    }
                    "assistant" => {
                        ids.push(sp.assistant);
                        mask.push(0.0);
                        if m.think {
                            // <think> ставить роутер складності, модель його не генерує.
                            ids.push(sp.think);
                            mask.push(0.0);
                        }
                        let enc = tok.encode(&m.content);
                        mask.extend(std::iter::repeat_n(1.0, enc.len() + 1));
                        ids.extend(enc);
                        ids.push(sp.eos);
                    }
                    r => bail!(
                        "діалог {}: невідома роль {r:?} (очікується user або assistant)",
                        n + 1
                    ),
                }
            }
            examples.push(SftExample {
                ids,
                mask,
                memory: d.memory.clone(),
            });
        }
        if examples.is_empty() {
            bail!("немає жодного діалогу");
        }
        Ok(SftDataset {
            examples,
            pad: sp.pad,
            mem_dim,
            max_memory,
        })
    }

    pub fn len(&self) -> usize {
        self.examples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    fn make(&self, idx: &[usize], t: usize, dev: &Device) -> Result<Batch> {
        let b = idx.len();
        // Обрізаємо батч до найдовшого діалогу: короткі приклади не ганяємо через сотні паддінгів.
        let longest = idx
            .iter()
            .map(|&i| self.examples[i].ids.len())
            .max()
            .unwrap_or(2);
        let t = t.min(longest.saturating_sub(1).max(1));
        let (mut inp, mut tgt, mut msk) = (Vec::new(), Vec::new(), Vec::new());
        let m = idx
            .iter()
            .map(|&i| self.examples[i].memory.len().min(self.max_memory))
            .max()
            .unwrap_or(0);
        let mut mem = vec![0f32; b * m * self.mem_dim];
        let mut mem_mask = vec![0f32; b * m];
        for (bi, &i) in idx.iter().enumerate() {
            let ex = &self.examples[i];
            let mut ids = ex.ids.clone();
            let mut mask = ex.mask.clone();
            ids.resize(t + 1, self.pad);
            mask.resize(t + 1, 0.0);
            inp.extend_from_slice(&ids[..t]);
            tgt.extend_from_slice(&ids[1..t + 1]);
            msk.extend_from_slice(&mask[1..t + 1]);
            for (j, fact) in ex.memory.iter().take(m).enumerate() {
                let e = embed_text(fact, self.mem_dim);
                let off = (bi * m + j) * self.mem_dim;
                mem[off..off + self.mem_dim].copy_from_slice(&e);
                mem_mask[bi * m + j] = 1.0;
            }
        }
        let memory = if m > 0 {
            Some(MemoryBatch {
                emb: Tensor::from_vec(mem, (b, m, self.mem_dim), dev)?,
                mask: Tensor::from_vec(mem_mask, (b, m), dev)?,
            })
        } else {
            None
        };
        Ok(Batch {
            input: Tensor::from_vec(inp, (b, t), dev)?,
            target: Tensor::from_vec(tgt, (b, t), dev)?,
            mask: Some(Tensor::from_vec(msk, (b, t), dev)?.to_dtype(DType::F32)?),
            memory,
        })
    }

    pub fn sample(&self, rng: &mut StdRng, b: usize, t: usize, dev: &Device) -> Result<Batch> {
        let idx: Vec<usize> = (0..b)
            .map(|_| rng.random_range(0..self.examples.len()))
            .collect();
        self.make(&idx, t, dev)
    }

    /// Останні `n_examples` діалогів — фіксований валідаційний набір.
    pub fn eval_batches(
        &self,
        n_examples: usize,
        b: usize,
        t: usize,
        dev: &Device,
    ) -> Result<Vec<Batch>> {
        let start = self.examples.len().saturating_sub(n_examples);
        let idx: Vec<usize> = (start..self.examples.len()).collect();
        idx.chunks(b).map(|c| self.make(c, t, dev)).collect()
    }
}
