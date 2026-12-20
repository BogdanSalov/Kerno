//! Готові моделі з Hugging Face: Transformer-ядро в стилі Llama/BitNet.
//!
//! Підтримується:
//! - `BitNetForCausalLM` (microsoft/bitnet-b1.58-2B-4T): ReLU² у FFN, sub-norm перед `o_proj`
//!   і `down_proj`, тернарні ваги, упаковані по 4 у байт;
//! - `LlamaForCausalLM` з `quantization_config.quant_method = "bitnet"` (tiiuae/Falcon3-*-1.58bit);
//! - звичайні Llama-подібні моделі у bf16/f16/f32 (без квантизації).
//!
//! Як у `transformers` (`integrations/bitnet.py`): ваги шарів тернарні {-1, 0, +1} з одним масштабом
//! на тензор, а активації перед кожним BitLinear квантизуються до int8 на токен (absmax).
//! Тому множення матриць тут цілочисельне: лише додавання й віднімання int8.
//!
//! Ваги читаються з `*.safetensors` через mmap. Упаковані тернарні ваги один раз
//! перепаковуються у формат ядра Kerno (2 біти, блоки по 64), решта (ембедінги, `lm_head`)
//! використовується прямо з файлу.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::buf::Buf;
use crate::quant::{quantize_act_i8, Linear, Weights};
use crate::tensor::Rng;

// ---------------------------------------------------------------- конфіг

#[derive(Clone, Debug, Serialize)]
pub struct HfConfig {
    pub architecture: String,
    pub model_type: String,
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub act: String,
    pub max_ctx: usize,
    pub tie_embeddings: bool,
    /// Ваги шарів тернарні, активації int8 (quant_method = "bitnet").
    pub bitnet: bool,
    /// `linear_class` з quantization_config: "bitlinear" (масштаб ділить) або "autobitlinear" (множить).
    pub linear_class: String,
    pub quantization_mode: String,
    /// RMSNorm усередині кожного BitLinear (quantization_config.use_rms_norm).
    pub bitlinear_rms_norm: bool,
    pub bitlinear_rms_eps: f32,
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
}

fn ids(v: Option<&Value>) -> Vec<u32> {
    match v {
        Some(Value::Number(n)) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_u64())
            .map(|x| x as u32)
            .collect(),
        _ => vec![],
    }
}

impl HfConfig {
    pub fn from_json(j: &Value) -> Result<Self> {
        let u = |k: &str| j.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let f = |k: &str| j.get(k).and_then(|v| v.as_f64());
        let s = |k: &str| j.get(k).and_then(|v| v.as_str()).map(String::from);
        let architecture = j
            .get("architectures")
            .and_then(|a| a.get(0))
            .and_then(|a| a.as_str())
            .unwrap_or("")
            .to_string();
        let model_type = s("model_type").unwrap_or_default();
        let hidden = u("hidden_size").context("config.json: немає hidden_size")?;
        let heads = u("num_attention_heads").context("config.json: немає num_attention_heads")?;
        let head_dim = u("head_dim").unwrap_or(hidden / heads);
        // rope_theta: старий формат (поле верхнього рівня) або новий (rope_parameters / rope_scaling).
        let rope_params = j.get("rope_parameters").or_else(|| j.get("rope_scaling"));
        if let Some(rp) = rope_params {
            let ty = rp
                .get("rope_type")
                .or_else(|| rp.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or("default");
            ensure!(
                ty == "default",
                "RoPE типу «{ty}» поки не підтримується (лише звичайний RoPE)"
            );
        }
        let rope_theta = f("rope_theta")
            .or_else(|| {
                rope_params
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(|v| v.as_f64())
            })
            .unwrap_or(if model_type == "bitnet" {
                500_000.0
            } else {
                10_000.0
            });
        let qc = j.get("quantization_config");
        let qs = |k: &str| {
            qc.and_then(|q| q.get(k))
                .and_then(|v| v.as_str())
                .map(String::from)
        };
        let bitnet = qs("quant_method").as_deref() == Some("bitnet") || model_type == "bitnet";
        let act = s("hidden_act").unwrap_or_else(|| {
            if model_type == "bitnet" {
                "relu2".into()
            } else {
                "silu".into()
            }
        });
        ensure!(
            matches!(
                act.as_str(),
                "relu2" | "silu" | "gelu" | "gelu_pytorch_tanh" | "relu"
            ),
            "функція активації «{act}» не підтримується"
        );
        let mut eos = ids(j.get("eos_token_id"));
        eos.dedup();
        Ok(HfConfig {
            vocab: u("vocab_size").context("config.json: немає vocab_size")?,
            intermediate: u("intermediate_size").context("config.json: немає intermediate_size")?,
            layers: u("num_hidden_layers").context("config.json: немає num_hidden_layers")?,
            kv_heads: u("num_key_value_heads").unwrap_or(heads),
            eps: f("rms_norm_eps").unwrap_or(1e-6) as f32,
            max_ctx: u("max_position_embeddings").unwrap_or(4096),
            tie_embeddings: j
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            linear_class: qs("linear_class").unwrap_or_else(|| "bitlinear".into()),
            quantization_mode: qs("quantization_mode").unwrap_or_else(|| "offline".into()),
            bitlinear_rms_norm: qc
                .and_then(|q| q.get("use_rms_norm"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            bitlinear_rms_eps: qc
                .and_then(|q| q.get("rms_norm_eps"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-6) as f32,
            bos: ids(j.get("bos_token_id")).first().copied(),
            eos,
            architecture,
            model_type,
            hidden,
            heads,
            head_dim,
            rope_theta: rope_theta as f32,
            act,
            bitnet,
        })
    }
}

// ---------------------------------------------------------------- safetensors (кілька файлів, mmap)

struct TensorRef {
    shard: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    offset: usize,
    len: usize,
}

struct Shards {
    maps: Vec<Arc<Mmap>>,
    index: HashMap<String, TensorRef>,
}

impl Shards {
    fn open(dir: &Path) -> Result<Self> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        files.sort();
        ensure!(
            !files.is_empty(),
            "у {} немає файлів *.safetensors",
            dir.display()
        );
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        for (shard, path) in files.iter().enumerate() {
            let file = std::fs::File::open(path)?;
            // SAFETY: файл відкритий лише на читання; змінювати його під час роботи сервера не можна.
            let map = Arc::new(unsafe { Mmap::map(&file)? });
            let st = SafeTensors::deserialize(&map[..])
                .with_context(|| format!("не вдалося прочитати {}", path.display()))?;
            for (name, view) in st.tensors() {
                let offset = view.data().as_ptr() as usize - map.as_ptr() as usize;
                index.insert(
                    name,
                    TensorRef {
                        shard,
                        dtype: view.dtype(),
                        shape: view.shape().to_vec(),
                        offset,
                        len: view.data().len(),
                    },
                );
            }
            maps.push(map);
        }
        Ok(Shards { maps, index })
    }

    fn get(&self, name: &str) -> Result<&TensorRef> {
        self.index
            .get(name)
            .with_context(|| format!("у чекпойнті немає тензора {name}"))
    }

    fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn bytes(&self, t: &TensorRef) -> &[u8] {
        &self.maps[t.shard][t.offset..t.offset + t.len]
    }

    fn buf<T: bytemuck::Pod>(&self, t: &TensorRef) -> Buf<T> {
        Buf::from_mmap(&self.maps[t.shard], t.offset, t.len)
    }

    /// Будь-який дійсний тензор як f32 (для норм, масштабів, зміщень).
    fn f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        let b = self.bytes(t);
        Ok(match t.dtype {
            Dtype::F32 => b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            Dtype::BF16 => b
                .chunks_exact(2)
                .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
            Dtype::F16 => b
                .chunks_exact(2)
                .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
            d => bail!("{name}: тип {d:?} не підтримується"),
        })
    }

    /// Дійсна матриця [out, in] без копіювання (bf16/f16/f32 з mmap).
    fn float_linear(&self, name: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
        let t = self.get(name)?;
        ensure!(
            t.shape.iter().product::<usize>() == in_dim * out_dim,
            "{name}: форма {:?}, очікувалось [{out_dim}, {in_dim}]",
            t.shape
        );
        let w = match t.dtype {
            Dtype::BF16 => Weights::Bf16(self.buf(t)),
            Dtype::F16 => Weights::F16(self.buf(t)),
            Dtype::F32 => Weights::F32(self.buf(t)),
            d => bail!("{name}: тип {d:?} не підтримується для дійсних ваг"),
        };
        Linear::from_raw(in_dim, out_dim, w)
    }
}

// ---------------------------------------------------------------- шари

/// Лінійний шар HF-моделі: тернарний BitLinear (з int8-активаціями) або звичайний.
pub struct HfLinear {
    pub lin: Linear,
    /// Квантизувати вхід до int8 на токен (BitLinear).
    act_quant: bool,
    bias: Option<Vec<f32>>,
    /// RMSNorm на вході (quantization_config.use_rms_norm).
    pre_norm: Option<(Vec<f32>, f32)>,
}

impl HfLinear {
    fn forward(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let normed;
        let xs = match &self.pre_norm {
            Some((w, eps)) => {
                normed = xs.iter().map(|x| rms_norm(x, w, *eps)).collect::<Vec<_>>();
                &normed
            }
            None => xs,
        };
        let mut ys = if self.act_quant {
            let q: Vec<(Vec<i8>, f32)> = xs.iter().map(|x| quantize_act_i8(x)).collect();
            self.lin.forward_batch_i8(&q)
        } else {
            self.lin.forward_batch(xs)
        };
        if let Some(b) = &self.bias {
            for y in &mut ys {
                for (v, bb) in y.iter_mut().zip(b) {
                    *v += bb;
                }
            }
        }
        ys
    }
}

struct Layer {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q: HfLinear,
    k: HfLinear,
    v: HfLinear,
    o: HfLinear,
    attn_sub_norm: Option<Vec<f32>>,
    gate: HfLinear,
    up: HfLinear,
    down: HfLinear,
    ffn_sub_norm: Option<Vec<f32>>,
}

enum Embedding {
    Bf16(Buf<u16>),
    F16(Buf<u16>),
    F32(Buf<f32>),
}

/// Як трактувати `weight_scale` упакованих тернарних ваг.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
pub enum ScaleMode {
    /// За `linear_class` з config.json і перевіркою, що масштаб правдоподібний (< 1).
    Auto,
    /// W = w_тернарні · weight_scale (AutoBitLinear).
    Multiply,
    /// W = w_тернарні / weight_scale (BitLinear, Falcon3-1.58bit).
    Divide,
}

pub struct HfModel {
    pub cfg: HfConfig,
    pub dir: PathBuf,
    embed: Embedding,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    lm_head: Linear,
    inv_freq: Vec<f32>,
    pub scale_mode: ScaleMode,
    /// Точність KV-кешу для нових станів.
    pub kv_precision: KvPrecision,
}

/// Точність, у якій зберігається KV-кеш HF-моделі.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvPrecision {
    /// 4 байти на значення (як було раніше).
    F32,
    /// 2 байти на значення, похибка ~1e-3 відносно f32.
    #[default]
    F16,
    /// 1 байт на значення + масштаб f16 на блок із 32 значень (як q8_0 у llama.cpp).
    Int8,
}

/// Блок int8-квантизації KV: 32 значення ділять один масштаб (або вся голова, якщо head_dim не кратний 32).
const KV_BLOCK: usize = 32;
/// Кеш росте шматками на стільки токенів (а не подвоєнням Vec).
const KV_GROW_TOKENS: usize = 256;

/// K або V одного шару: рядок на кожну позицію (kv_heads · head_dim значень).
#[derive(Clone)]
enum KvBuf {
    F32(Vec<f32>),
    F16(Vec<half::f16>),
    Int8 { q: Vec<i8>, s: Vec<half::f16> },
}

#[derive(Clone)]
pub struct KvStore {
    buf: KvBuf,
    row: usize,
    /// Розмір блоку int8 (ділить head_dim, тож блок не перетинає межу голови).
    blk: usize,
}

impl KvStore {
    pub fn new(p: KvPrecision, row: usize, head_dim: usize) -> Self {
        let buf = match p {
            KvPrecision::F32 => KvBuf::F32(vec![]),
            KvPrecision::F16 => KvBuf::F16(vec![]),
            KvPrecision::Int8 => KvBuf::Int8 { q: vec![], s: vec![] },
        };
        let blk = if head_dim % KV_BLOCK == 0 { KV_BLOCK } else { head_dim };
        KvStore { buf, row, blk }
    }

    fn reserve_for(&mut self, rows: usize) {
        fn grow<T>(v: &mut Vec<T>, need: usize, chunk: usize) {
            if v.capacity() < need {
                v.reserve_exact(need - v.len() + chunk);
            }
        }
        let n = |len: usize, per: usize| (len + rows * per, KV_GROW_TOKENS * per);
        match &mut self.buf {
            KvBuf::F32(v) => {
                let (need, ch) = n(v.len(), self.row);
                grow(v, need, ch)
            }
            KvBuf::F16(v) => {
                let (need, ch) = n(v.len(), self.row);
                grow(v, need, ch)
            }
            KvBuf::Int8 { q, s } => {
                let (need, ch) = n(q.len(), self.row);
                grow(q, need, ch);
                let per = self.row / self.blk;
                let (need, ch) = n(s.len(), per);
                grow(s, need, ch);
            }
        }
    }

    /// Додає рядок (позицію).
    pub fn push(&mut self, x: &[f32]) {
        debug_assert_eq!(x.len(), self.row);
        self.reserve_for(1);
        match &mut self.buf {
            KvBuf::F32(v) => v.extend_from_slice(x),
            KvBuf::F16(v) => v.extend(x.iter().map(|&a| half::f16::from_f32(a))),
            KvBuf::Int8 { q, s } => {
                for b in x.chunks(self.blk) {
                    let m = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let sc = if m > 0.0 { m / 127.0 } else { 1.0 };
                    let sc16 = half::f16::from_f32(sc);
                    let inv = 1.0 / sc16.to_f32();
                    s.push(sc16);
                    q.extend(b.iter().map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8));
                }
            }
        }
    }

    /// Кількість позицій.
    pub fn len(&self) -> usize {
        let n = match &self.buf {
            KvBuf::F32(v) => v.len(),
            KvBuf::F16(v) => v.len(),
            KvBuf::Int8 { q, .. } => q.len(),
        };
        n / self.row.max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Відкидає позиції з n-ї; зайвий запас пам'яті віддається системі.
    pub fn truncate(&mut self, n: usize) {
        let keep = n * self.row;
        let slack = 2 * KV_GROW_TOKENS * self.row;
        fn cut<T>(v: &mut Vec<T>, keep: usize, slack: usize) {
            v.truncate(keep);
            if v.capacity() > keep + slack {
                v.shrink_to(keep + slack / 2);
            }
        }
        match &mut self.buf {
            KvBuf::F32(v) => cut(v, keep, slack),
            KvBuf::F16(v) => cut(v, keep, slack),
            KvBuf::Int8 { q, s } => {
                let per = self.row / self.blk;
                cut(q, keep, slack);
                cut(s, n * per, 2 * KV_GROW_TOKENS * per);
            }
        }
    }

    /// Пам'ять, яку займають збережені позиції. Запас буфера (до 256 токенів) лише
    /// зарезервований: поки в нього нічого не записано, система не виділяє під нього сторінки.
    pub fn bytes(&self) -> usize {
        match &self.buf {
            KvBuf::F32(v) => v.len() * 4,
            KvBuf::F16(v) => v.len() * 2,
            KvBuf::Int8 { q, s } => q.len() + s.len() * 2,
        }
    }

    /// Зарезервована пам'ять (разом із запасом росту).
    pub fn reserved_bytes(&self) -> usize {
        match &self.buf {
            KvBuf::F32(v) => v.capacity() * 4,
            KvBuf::F16(v) => v.capacity() * 2,
            KvBuf::Int8 { q, s } => q.capacity() + s.capacity() * 2,
        }
    }

    /// Значення позиції `j` у діапазоні `off..off + out.len()` рядка (одна голова) → f32.
    /// `off` і довжина — межі голови (кратні блоку int8).
    #[inline]
    pub fn read(&self, j: usize, off: usize, out: &mut [f32]) {
        use half::slice::HalfFloatSliceExt;
        let a = j * self.row + off;
        match &self.buf {
            KvBuf::F32(v) => out.copy_from_slice(&v[a..a + out.len()]),
            KvBuf::F16(v) => v[a..a + out.len()].convert_to_f32_slice(out),
            KvBuf::Int8 { q, s } => {
                let per = self.row / self.blk;
                for (bi, ob) in out.chunks_mut(self.blk).enumerate() {
                    let o = off + bi * self.blk;
                    let sc = s[j * per + o / self.blk].to_f32();
                    let src = &q[j * self.row + o..j * self.row + o + ob.len()];
                    for (d, &v) in ob.iter_mut().zip(src) {
                        *d = v as f32 * sc;
                    }
                }
            }
        }
    }
}

/// Кеш K/V і токени, вже подані в модель.
#[derive(Clone)]
pub struct HfState {
    pub tokens: Vec<u32>,
    k: Vec<KvStore>,
    v: Vec<KvStore>,
}

impl HfState {
    pub fn pos(&self) -> usize {
        self.tokens.len()
    }
    /// Відкидає кінець контексту (для повторного використання спільного префікса).
    pub fn truncate(&mut self, n: usize) {
        self.tokens.truncate(n);
        for c in self.k.iter_mut().chain(self.v.iter_mut()) {
            c.truncate(n);
        }
    }
    /// Пам'ять KV-кешу в байтах.
    pub fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|c| c.bytes()).sum::<usize>() + self.tokens.len() * 4
    }
    /// Зарезервована пам'ять KV-кешу (разом із запасом росту буферів).
    pub fn reserved_bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|c| c.reserved_bytes()).sum()
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

/// RoPE як у Llama: пари (i, i + d/2), `rotate_half`.
fn rope_half(v: &mut [f32], pos: usize, inv_freq: &[f32]) {
    let half = v.len() / 2;
    for i in 0..half {
        let (s, c) = (pos as f32 * inv_freq[i]).sin_cos();
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
    }
}

fn act(name: &str, x: f32) -> f32 {
    match name {
        "relu2" => {
            let r = x.max(0.0);
            r * r
        }
        "relu" => x.max(0.0),
        "gelu" => 0.5 * x * (1.0 + libm_erf(x / std::f32::consts::SQRT_2)),
        "gelu_pytorch_tanh" => 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh()),
        _ => x / (1.0 + (-x).exp()),
    }
}

/// erf (Abramowitz–Stegun 7.1.26, похибка < 1.5e-7).
fn libm_erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-x * x).exp();
    y.copysign(x)
}

impl HfModel {
    /// Чи схожа тека на HF-модель (є config.json з `architectures`).
    pub fn looks_like_hf(dir: &Path) -> bool {
        std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .is_some_and(|j| j.get("architectures").is_some())
    }

    pub fn load(dir: &Path, scale_mode: ScaleMode) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("не вдалося прочитати {}/config.json", dir.display()))?;
        let j: Value = serde_json::from_str(&raw)?;
        let mut cfg = HfConfig::from_json(&j)?;
        // generation_config.json часто має повніший список eos (наприклад, <|eot_id|>).
        if let Ok(g) = std::fs::read_to_string(dir.join("generation_config.json")) {
            if let Ok(g) = serde_json::from_str::<Value>(&g) {
                for id in ids(g.get("eos_token_id")) {
                    if !cfg.eos.contains(&id) {
                        cfg.eos.push(id);
                    }
                }
            }
        }
        let st = Shards::open(dir)?;
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let (qd, kvd) = (cfg.heads * hd, cfg.kv_heads * hd);

        let et = st.get("model.embed_tokens.weight")?;
        ensure!(
            et.shape == [cfg.vocab, h],
            "model.embed_tokens.weight: форма {:?}, очікувалось [{}, {h}]",
            et.shape,
            cfg.vocab
        );
        let embed = match et.dtype {
            Dtype::BF16 => Embedding::Bf16(st.buf(et)),
            Dtype::F16 => Embedding::F16(st.buf(et)),
            Dtype::F32 => Embedding::F32(st.buf(et)),
            d => bail!("ембедінги типу {d:?} не підтримуються"),
        };
        let lm_head = if st.has("lm_head.weight") && !cfg.tie_embeddings {
            st.float_linear("lm_head.weight", h, cfg.vocab)?
        } else {
            st.float_linear("model.embed_tokens.weight", h, cfg.vocab)?
        };

        let mut resolved = scale_mode;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("model.layers.{i}");
            let mut lin = |name: &str, in_dim: usize, out_dim: usize| {
                load_linear(
                    &st,
                    &cfg,
                    &format!("{p}.{name}"),
                    in_dim,
                    out_dim,
                    &mut resolved,
                )
            };
            let q = lin("self_attn.q_proj", h, qd)?;
            let k = lin("self_attn.k_proj", h, kvd)?;
            let v = lin("self_attn.v_proj", h, kvd)?;
            let o = lin("self_attn.o_proj", qd, h)?;
            let gate = lin("mlp.gate_proj", h, cfg.intermediate)?;
            let up = lin("mlp.up_proj", h, cfg.intermediate)?;
            let down = lin("mlp.down_proj", cfg.intermediate, h)?;
            let opt = |name: String| -> Result<Option<Vec<f32>>> {
                if st.has(&name) {
                    st.f32_vec(&name).map(Some)
                } else {
                    Ok(None)
                }
            };
            layers.push(Layer {
                in_norm: st.f32_vec(&format!("{p}.input_layernorm.weight"))?,
                post_norm: st.f32_vec(&format!("{p}.post_attention_layernorm.weight"))?,
                attn_sub_norm: opt(format!("{p}.self_attn.attn_sub_norm.weight"))?,
                ffn_sub_norm: opt(format!("{p}.mlp.ffn_sub_norm.weight"))?,
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
            });
            if i == 0 {
                tracing::info!("HF-модель: шар 0 завантажено, масштаб тернарних ваг: {resolved:?}");
            }
        }
        let inv_freq = (0..hd / 2)
            .map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f32 / hd as f32))
            .collect();
        Ok(HfModel {
            norm: st.f32_vec("model.norm.weight")?,
            dir: dir.to_path_buf(),
            embed,
            layers,
            lm_head,
            inv_freq,
            scale_mode: resolved,
            kv_precision: KvPrecision::default(),
            cfg,
        })
    }

    pub fn kv_dim(&self) -> usize {
        self.cfg.kv_heads * self.cfg.head_dim
    }

    pub fn new_state(&self) -> HfState {
        let kv = KvStore::new(self.kv_precision, self.kv_dim(), self.cfg.head_dim);
        HfState {
            tokens: vec![],
            k: vec![kv.clone(); self.cfg.layers],
            v: vec![kv; self.cfg.layers],
        }
    }

    fn embed_row(&self, t: u32) -> Vec<f32> {
        let h = self.cfg.hidden;
        let r = (t as usize).min(self.cfg.vocab - 1) * h;
        match &self.embed {
            Embedding::Bf16(b) => b[r..r + h]
                .iter()
                .map(|&v| half::bf16::from_bits(v).to_f32())
                .collect(),
            Embedding::F16(b) => b[r..r + h]
                .iter()
                .map(|&v| half::f16::from_bits(v).to_f32())
                .collect(),
            Embedding::F32(b) => b[r..r + h].to_vec(),
        }
    }

    pub fn weight_bytes(&self) -> usize {
        let emb = match &self.embed {
            Embedding::Bf16(b) | Embedding::F16(b) => b.len() * 2,
            Embedding::F32(b) => b.len() * 4,
        };
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down]
                    .iter()
                    .map(|x| x.lin.bytes())
                    .sum::<usize>()
            })
            .sum();
        emb + layers
            + if self.cfg.tie_embeddings {
                0
            } else {
                self.lm_head.bytes()
            }
    }

    pub fn total_params(&self) -> usize {
        let c = &self.cfg;
        let per = c.hidden * (c.heads * c.head_dim) * 2
            + c.hidden * (c.kv_heads * c.head_dim) * 2
            + c.hidden * c.intermediate * 3;
        c.layers * per + c.vocab * c.hidden * if c.tie_embeddings { 1 } else { 2 }
    }

    /// Подає токени в модель (prefill шматками) і повертає логіти після останнього.
    pub fn feed(&self, st: &mut HfState, tokens: &[u32]) -> Vec<f32> {
        let mut logits = vec![];
        for chunk in tokens.chunks(32) {
            logits = self.forward_chunk(st, chunk);
        }
        logits
    }

    fn forward_chunk(&self, st: &mut HfState, tokens: &[u32]) -> Vec<f32> {
        let c = &self.cfg;
        let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
        let group = nh / nkv;
        let start = st.pos();
        let t_n = tokens.len();
        let mut xs: Vec<Vec<f32>> = tokens.iter().map(|&t| self.embed_row(t)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            let hs: Vec<Vec<f32>> = xs.iter().map(|x| rms_norm(x, &l.in_norm, c.eps)).collect();
            let mut q = l.q.forward(&hs);
            let mut k = l.k.forward(&hs);
            let v = l.v.forward(&hs);
            for t in 0..t_n {
                for hq in q[t].chunks_mut(hd) {
                    rope_half(hq, start + t, &self.inv_freq);
                }
                for hk in k[t].chunks_mut(hd) {
                    rope_half(hk, start + t, &self.inv_freq);
                }
                st.k[li].push(&k[t]);
                st.v[li].push(&v[t]);
            }
            let (kc, vc) = (&st.k[li], &st.v[li]);
            // Увага: кожна пара (токен, голова K/V) незалежна → паралельно. Голови запитів
            // однієї групи (GQA) читають рядок кешу один раз (f16/int8 → f32).
            let groups: Vec<Vec<f32>> = (0..t_n * nkv)
                .into_par_iter()
                .with_min_len(2)
                .map(|idx| {
                    let (t, kvh) = (idx / nkv, idx % nkv);
                    let n = start + t + 1; // каузальна маска
                    let qs = &q[t][kvh * group * hd..(kvh + 1) * group * hd];
                    let mut row = vec![0f32; hd];
                    let mut sc = vec![0f32; group * n];
                    for j in 0..n {
                        kc.read(j, kvh * hd, &mut row);
                        for g in 0..group {
                            let qh = &qs[g * hd..(g + 1) * hd];
                            sc[g * n + j] =
                                qh.iter().zip(&row).map(|(a, b)| a * b).sum::<f32>() * scale;
                        }
                    }
                    for s in sc.chunks_mut(n) {
                        let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0;
                        for x in s.iter_mut() {
                            *x = (*x - m).exp();
                            sum += *x;
                        }
                        for x in s.iter_mut() {
                            *x /= sum;
                        }
                    }
                    let mut out = vec![0f32; group * hd];
                    for j in 0..n {
                        vc.read(j, kvh * hd, &mut row);
                        for g in 0..group {
                            let w = sc[g * n + j];
                            for (o, vv) in out[g * hd..(g + 1) * hd].iter_mut().zip(&row) {
                                *o += w * vv;
                            }
                        }
                    }
                    out
                })
                .collect();
            // Голови запитів ідуть підряд: голова h належить групі h / group.
            let heads: Vec<Vec<f32>> = groups.chunks(nkv).map(|g| g.concat()).collect();
            let mut att: Vec<Vec<f32>> = heads;
            if let Some(w) = &l.attn_sub_norm {
                att = att.iter().map(|a| rms_norm(a, w, c.eps)).collect();
            }
            for (x, o) in xs.iter_mut().zip(l.o.forward(&att)) {
                for (a, b) in x.iter_mut().zip(o) {
                    *a += b;
                }
            }
            let hs: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| rms_norm(x, &l.post_norm, c.eps))
                .collect();
            let g = l.gate.forward(&hs);
            let u = l.up.forward(&hs);
            let mut mid: Vec<Vec<f32>> = g
                .iter()
                .zip(&u)
                .map(|(g, u)| g.iter().zip(u).map(|(a, b)| act(&c.act, *a) * b).collect())
                .collect();
            if let Some(w) = &l.ffn_sub_norm {
                mid = mid.iter().map(|m| rms_norm(m, w, c.eps)).collect();
            }
            for (x, d) in xs.iter_mut().zip(l.down.forward(&mid)) {
                for (a, b) in x.iter_mut().zip(d) {
                    *a += b;
                }
            }
        }
        st.tokens.extend_from_slice(tokens);
        let last = rms_norm(xs.last().unwrap(), &self.norm, c.eps);
        self.lm_head.forward(&last)
    }

    /// Логіти для кожної позиції (лише для тестів і перевірки паритету).
    pub fn logits_all(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = self.new_state();
        tokens
            .iter()
            .map(|&t| self.forward_chunk(&mut st, &[t]))
            .collect()
    }
}

/// Завантажує лінійний шар: упакований тернарний (uint8), дійсний з тернаризацією на льоту
/// (BitNet із master-вагами) або звичайний дійсний.
fn load_linear(
    st: &Shards,
    cfg: &HfConfig,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    mode: &mut ScaleMode,
) -> Result<HfLinear> {
    let wname = format!("{prefix}.weight");
    let t = st.get(&wname)?;
    let bias = if st.has(&format!("{prefix}.bias")) {
        Some(st.f32_vec(&format!("{prefix}.bias"))?)
    } else {
        None
    };
    let pre_norm = if cfg.bitlinear_rms_norm && st.has(&format!("{prefix}.rms_norm.weight")) {
        Some((
            st.f32_vec(&format!("{prefix}.rms_norm.weight"))?,
            cfg.bitlinear_rms_eps,
        ))
    } else {
        None
    };
    let packed = t.dtype == Dtype::U8
        && t.shape.len() == 2
        && t.shape[0] * 4 == out_dim
        && t.shape[1] == in_dim;
    let lin = if packed {
        // Упаковка transformers: рядок r = i·R + p лежить у байті [p, c] у бітах 2i..2i+1, код = w + 1.
        let ws = st.f32_vec(&format!("{prefix}.weight_scale"))?;
        ensure!(!ws.is_empty(), "{prefix}.weight_scale порожній");
        let scales = resolve_scales(&ws, out_dim, cfg, mode, prefix);
        let bytes = st.bytes(t);
        let r4 = out_dim / 4;
        Linear::ternary_from_fn(in_dim, out_dim, scales, |r, c| {
            let (i, p) = (r / r4, r % r4);
            ((bytes[p * in_dim + c] >> (2 * i)) & 3) as i8 - 1
        })?
    } else if cfg.bitnet {
        // Master-ваги у float: тернаризація як WeightQuant (один масштаб = середнє |w| тензора).
        let w = st.f32_vec(&wname)?;
        ensure!(w.len() == in_dim * out_dim, "{wname}: форма {:?}", t.shape);
        let s = (w.iter().map(|v| v.abs() as f64).sum::<f64>() / w.len() as f64).max(1e-5) as f32;
        Linear::ternary_from_fn(in_dim, out_dim, vec![s; out_dim], |r, c| {
            (w[r * in_dim + c] / s).round().clamp(-1.0, 1.0) as i8
        })?
    } else {
        st.float_linear(&wname, in_dim, out_dim)?
    };
    let act_quant = cfg.bitnet;
    Ok(HfLinear {
        lin,
        act_quant,
        bias,
        pre_norm,
    })
}

/// Масштаб рядків з `weight_scale` (скаляр або по рядку). У `transformers` BitLinear ділить на нього,
/// а AutoBitLinear множить; `Auto` бере правило з config.json і перевіряє, що вийшло < 1
/// (тернарні ваги навченої моделі мають масштаб ~0.01–0.1), інакше обирає протилежне.
fn resolve_scales(
    ws: &[f32],
    out_dim: usize,
    cfg: &HfConfig,
    mode: &mut ScaleMode,
    prefix: &str,
) -> Vec<f32> {
    if *mode == ScaleMode::Auto {
        let by_config = if cfg.linear_class == "autobitlinear" {
            ScaleMode::Multiply
        } else {
            ScaleMode::Divide
        };
        let s = ws[0].abs();
        let eff = if by_config == ScaleMode::Multiply {
            s
        } else {
            1.0 / s
        };
        *mode = if eff > 1.0 {
            let other = if by_config == ScaleMode::Multiply {
                ScaleMode::Divide
            } else {
                ScaleMode::Multiply
            };
            tracing::warn!(
                "{prefix}: weight_scale = {s} за правилом {by_config:?} дає масштаб {eff} > 1; використовую {other:?} \
                 (перевизначити: --hf-scale)"
            );
            other
        } else {
            by_config
        };
    }
    (0..out_dim)
        .map(|r| {
            let s = if ws.len() == out_dim { ws[r] } else { ws[0] };
            if *mode == ScaleMode::Multiply {
                s
            } else {
                1.0 / s
            }
        })
        .collect()
}

// ---------------------------------------------------------------- токенізатор і шаблон чату

pub struct HfTokenizer {
    pub tok: tokenizers::Tokenizer,
    template: Option<String>,
    bos_token: String,
    eos_token: String,
    /// Усі токени, на яких зупиняється генерація.
    pub stop: Vec<u32>,
}

fn token_str(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(o)) => o
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    }
}

impl HfTokenizer {
    pub fn load(dir: &Path, cfg: &HfConfig) -> Result<Self> {
        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
        let tc: Value = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);
        let mut template = match tc.get("chat_template") {
            Some(Value::String(s)) => Some(s.clone()),
            // Кілька шаблонів: беремо "default".
            Some(Value::Array(a)) => a
                .iter()
                .find(|t| t.get("name").and_then(|n| n.as_str()) == Some("default"))
                .and_then(|t| t.get("template"))
                .and_then(|t| t.as_str())
                .map(String::from),
            _ => None,
        };
        if template.is_none() {
            template = std::fs::read_to_string(dir.join("chat_template.jinja")).ok();
        }
        let bos_token = token_str(tc.get("bos_token"));
        let eos_token = token_str(tc.get("eos_token"));
        let mut stop = cfg.eos.clone();
        for name in [
            eos_token.as_str(),
            "<|eot_id|>",
            "<|end_of_text|>",
            "<|endoftext|>",
            "<|im_end|>",
            "</s>",
        ] {
            if let Some(id) = tok.token_to_id(name) {
                if !name.is_empty() && !stop.contains(&id) {
                    stop.push(id);
                }
            }
        }
        Ok(HfTokenizer {
            tok,
            template,
            bos_token,
            eos_token,
            stop,
        })
    }

    pub fn has_template(&self) -> bool {
        self.template.is_some()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tok
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("токенізація: {e}"))?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.tok.decode(ids, true).unwrap_or_default()
    }

    /// Байти, які дає кожен токен (для constrained decoding). Спецтокени й невідомі id —
    /// порожні (граматика їх не пропускає). Підтримуються byte-level BPE (GPT-2, Llama 3,
    /// BitNet, Falcon3) і SentencePiece з byte fallback (`▁`, `<0x0A>`).
    pub fn token_bytes(&self, vocab: usize) -> Vec<Vec<u8>> {
        let n = vocab.max(self.tok.get_vocab_size(true));
        let special: std::collections::HashSet<u32> = self
            .tok
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, t)| t.special)
            .map(|(id, _)| *id)
            .collect();
        let sentencepiece = self.tok.token_to_id("<0x0A>").is_some();
        let decoder = byte_decoder();
        (0..n as u32)
            .map(|id| {
                if special.contains(&id) {
                    return vec![];
                }
                let Some(s) = self.tok.id_to_token(id) else {
                    return vec![];
                };
                if let Some(h) = s.strip_prefix("<0x").and_then(|r| r.strip_suffix('>')) {
                    if let Ok(b) = u8::from_str_radix(h, 16) {
                        return vec![b];
                    }
                }
                if sentencepiece {
                    s.replace('\u{2581}', " ").into_bytes()
                } else {
                    s.chars()
                        .map(|c| decoder.get(&c).copied())
                        .collect::<Option<Vec<u8>>>()
                        .unwrap_or_else(|| s.into_bytes())
                }
            })
            .collect()
    }
}

/// Обернене відображення GPT-2 `bytes_to_unicode`: символ токена → байт.
fn byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs = bs.clone();
    let mut extra = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    bs.into_iter()
        .zip(cs)
        .map(|(b, c)| (char::from_u32(c).unwrap(), b as u8))
        .collect()
}

impl HfTokenizer {
    /// Рендер діалогу шаблоном чату моделі (Jinja з tokenizer_config.json).
    /// Якщо шаблон не приймає роль system, її текст додається до першого повідомлення користувача.
    pub fn render(&self, messages: &[(String, String)]) -> Result<String> {
        let Some(tpl) = &self.template else {
            // Без шаблону: простий формат «User: … / Assistant: …».
            let mut s = self.bos_token.clone();
            for (role, content) in messages {
                let r = if role == "assistant" {
                    "Assistant"
                } else if role == "system" {
                    "System"
                } else {
                    "User"
                };
                s.push_str(&format!("{r}: {content}\n\n"));
            }
            s.push_str("Assistant:");
            return Ok(s);
        };
        let try_render = |msgs: &[(String, String)]| -> Result<String> {
            let mut env = minijinja::Environment::new();
            env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
            env.add_function(
                "raise_exception",
                |msg: String| -> Result<String, minijinja::Error> {
                    Err(minijinja::Error::new(
                        minijinja::ErrorKind::InvalidOperation,
                        msg,
                    ))
                },
            );
            env.add_function("strftime_now", |_fmt: String| -> String { String::new() });
            env.add_template("chat", tpl)?;
            let list: Vec<minijinja::Value> = msgs
                .iter()
                .map(|(r, c)| minijinja::context! { role => r, content => c })
                .collect();
            Ok(env.get_template("chat")?.render(minijinja::context! {
                messages => list,
                add_generation_prompt => true,
                bos_token => self.bos_token.clone(),
                eos_token => self.eos_token.clone(),
            })?)
        };
        match try_render(messages) {
            Ok(s) => Ok(s),
            Err(e) if messages.first().is_some_and(|m| m.0 == "system") => {
                let mut rest = messages[1..].to_vec();
                if let Some(first) = rest.iter_mut().find(|m| m.0 == "user") {
                    first.1 = format!("{}\n\n{}", messages[0].1, first.1);
                }
                try_render(&rest).with_context(|| format!("шаблон чату: {e:#}"))
            }
            Err(e) => Err(e),
        }
    }
}

// ---------------------------------------------------------------- семплінг

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sampling {
    /// 0 — жадібно.
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    /// Штраф за повтор токенів з останніх 64 (1.0 — вимкнено).
    pub repetition_penalty: f32,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            temperature: 0.6,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.1,
        }
    }
}

pub fn sample(logits: &mut [f32], recent: &[u32], s: &Sampling, rng: &mut Rng) -> u32 {
    if s.repetition_penalty != 1.0 {
        for &t in recent.iter().rev().take(64) {
            if let Some(l) = logits.get_mut(t as usize) {
                *l = if *l > 0.0 {
                    *l / s.repetition_penalty
                } else {
                    *l * s.repetition_penalty
                };
            }
        }
    }
    if s.temperature <= 0.0 {
        return crate::tensor::argmax(logits) as u32;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    let k = s.top_k.clamp(1, logits.len());
    idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(k);
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let m = logits[idx[0]];
    let mut p: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i] - m) / s.temperature).exp())
        .collect();
    let sum: f32 = p.iter().sum();
    let mut cum = 0.0;
    let mut cut = p.len();
    for (n, v) in p.iter_mut().enumerate() {
        *v /= sum;
        cum += *v;
        if cum >= s.top_p {
            cut = n + 1;
            break;
        }
    }
    let total: f32 = p[..cut].iter().sum();
    let mut r = rng.uniform() * total;
    for n in 0..cut {
        r -= p[n];
        if r <= 0.0 {
            return idx[n] as u32;
        }
    }
    idx[cut - 1] as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_half_preserves_norm() {
        let inv: Vec<f32> = (0..4)
            .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / 8.0))
            .collect();
        let mut v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let n0: f32 = v.iter().map(|x| x * x).sum();
        rope_half(&mut v, 7, &inv);
        let n1: f32 = v.iter().map(|x| x * x).sum();
        assert!((n0 - n1).abs() < 1e-3);
    }

    #[test]
    fn ternary_i8_matches_float() {
        let mut rng = Rng::new(3);
        let (i, o) = (192, 8);
        let w: Vec<i8> = (0..i * o)
            .map(|_| (rng.uniform() * 3.0) as i8 - 1)
            .collect();
        let lin = Linear::ternary_from_fn(i, o, vec![0.5; o], |r, c| w[r * i + c]).unwrap();
        let x: Vec<f32> = (0..i).map(|_| rng.normal()).collect();
        let (xq, s) = quantize_act_i8(&x);
        let y = lin.forward_batch_i8(&[(xq.clone(), s), (xq.clone(), s)]);
        for r in 0..o {
            let want: f32 = (0..i)
                .map(|c| w[r * i + c] as f32 * xq[c] as f32)
                .sum::<f32>()
                * 0.5
                / s;
            assert!((y[0][r] - want).abs() < 1e-4, "{} vs {want}", y[0][r]);
            assert_eq!(y[0][r], y[1][r]);
        }
    }

    #[test]
    fn sampling_greedy_and_top_p() {
        let mut rng = Rng::new(1);
        let mut l = vec![0.0, 5.0, 1.0];
        let g = Sampling {
            temperature: 0.0,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        assert_eq!(sample(&mut l, &[], &g, &mut rng), 1);
        let s = Sampling {
            temperature: 1.0,
            top_p: 0.5,
            top_k: 3,
            repetition_penalty: 1.0,
        };
        for _ in 0..20 {
            assert_eq!(sample(&mut l.clone(), &[], &s, &mut rng), 1);
        }
    }
}
