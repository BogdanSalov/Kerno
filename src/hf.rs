//! Готові моделі з Hugging Face: Transformer-ядро в стилі Llama/BitNet/Gemma/Qwen.
//!
//! Підтримується (паритет із transformers перевіряють tests/hf.rs і tests/hf_families.rs):
//! - `BitNetForCausalLM` (microsoft/bitnet-b1.58-2B-4T): ReLU² у FFN, sub-norm перед `o_proj`
//!   і `down_proj`, тернарні ваги, упаковані по 4 у байт;
//! - `LlamaForCausalLM` з `quantization_config.quant_method = "bitnet"` (tiiuae/Falcon3-*-1.58bit);
//! - звичайні Llama/Mistral (зокрема RoPE llama3 і ковзне вікно);
//! - `Qwen2ForCausalLM` (Qwen2.5, Qwen2.5-Coder: зміщення в q/k/v), `Qwen3ForCausalLM` (qk-norm);
//! - `Gemma2ForCausalLM` (MamayLM v0.1): норми (1 + w), «сендвіч»-норми, softcap логітів уваги
//!   й виходу, ковзне вікно через шар, ембедінги × √hidden;
//! - `Gemma3ForCausalLM` і `Gemma3ForConditionalGeneration` (MamayLM v1/v2 на Gemma 3; зображення кодує `vision`):
//!   qk-norm, окремий RoPE для локальних шарів, linear scaling для глобальних.
//!
//! Тернарні ваги: як у `transformers` (`integrations/bitnet.py`), {-1, 0, +1} з одним масштабом
//! на тензор, а активації перед кожним BitLinear квантизуються до int8 на токен (absmax).
//!
//! Дійсні ваги (bf16/f16/f32) можна квантизувати під час завантаження ([`HfQuant`]): int8 з
//! масштабом на рядок або int4 групами по 32. Квантизація йде рядок за рядком прямо з mmap,
//! тож повна f32-копія не потрібна; 7–9B у int4 займають ~4–5.5 ГБ. Множення — int4/int8 ваги
//! × int8-активації блоками по 32 (AVX2). Якщо `lm_head` спільний з ембедінгами, рядки
//! ембедінгів розпаковуються з квантизованої матриці, а bf16-файл після завантаження не потрібен.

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
use crate::hf_lora::{HfLora, LoraProj};
use crate::quant::{quantize_act_i8, quantize_act_q8, quantize_all, ActQ256, Linear, Precision, Weights};
use crate::tensor::Rng;

// ---------------------------------------------------------------- конфіг

/// Як квантизувати дійсні (bf16/f16/f32) ваги шарів під час завантаження.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HfQuant {
    /// int4 для моделей від 3B параметрів, int8 від 1B, менші лишаються як у файлі.
    /// У тернарних моделях (BitNet, Falcon3-1.58bit) у int8 переводиться лише `lm_head`
    /// (і спільні з ним ембедінги): у bf16 він читається на кожен токен і важить більше
    /// за всі тернарні шари разом (656 МБ проти ~520 МБ у BitNet 2B).
    #[default]
    Auto,
    /// Як у файлі (bf16/f16/f32 прямо з mmap).
    None,
    /// int8, масштаб на рядок: ~1 байт на вагу, майже без втрати якості.
    Int8,
    /// int4 групами по 32 (як Q4_0): ~0.56 байта на вагу; 7–9B влазять у ~5 ГБ.
    Int4,
}

impl HfQuant {
    /// Точність для дійсних ваг моделі з `params` параметрами (None — не квантизувати).
    pub fn resolve(self, params: usize, bitnet: bool) -> Option<Precision> {
        match self {
            HfQuant::None => None,
            HfQuant::Int8 => Some(Precision::Int8),
            HfQuant::Int4 => Some(Precision::Int4),
            HfQuant::Auto if bitnet => Some(Precision::Int8),
            HfQuant::Auto if params >= 3_000_000_000 => Some(Precision::Int4),
            HfQuant::Auto if params >= 1_000_000_000 => Some(Precision::Int8),
            HfQuant::Auto => None,
        }
    }
}

/// Масштабування RoPE для довгого контексту.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum RopeScaling {
    None,
    /// Позиції діляться на factor (Gemma 3 для глобальних шарів).
    Linear { factor: f32 },
    /// Llama 3.1+: низькі частоти діляться на factor, високі лишаються, між ними — плавний перехід.
    Llama3 {
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        original_max_position_embeddings: f32,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct HfConfig {
    pub architecture: String,
    pub model_type: String,
    /// Родина: llama, mistral, bitnet, qwen2, qwen3, gemma, gemma2, gemma3.
    pub family: String,
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub rope_scaling: RopeScaling,
    /// Окрема база RoPE для шарів з ковзним вікном (Gemma 3: 10 000).
    pub rope_local_theta: Option<f32>,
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
    /// Gemma: RMSNorm множить на (1 + w); додається до ваг під час завантаження.
    pub norm_offset: f32,
    /// Gemma: ембедінги множаться на √hidden.
    pub embed_scale: f32,
    /// Множник q·k (1/√head_dim; у Gemma — 1/√query_pre_attn_scalar).
    pub query_scale: f32,
    /// Gemma 2: м'яке обмеження логітів уваги й виходу: c·tanh(x / c).
    pub attn_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    /// Ширина ковзного вікна уваги і які шари його використовують.
    pub sliding_window: Option<usize>,
    pub layer_sliding: Vec<bool>,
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

/// Родина моделі за architectures / model_type.
fn family_of(arch: &str, model_type: &str) -> &'static str {
    let a = arch.to_ascii_lowercase();
    let m = model_type.to_ascii_lowercase();
    let has = |s: &str| a.starts_with(s) || m.starts_with(s);
    if has("gemma3") {
        "gemma3"
    } else if has("gemma2") {
        "gemma2"
    } else if has("gemma") {
        "gemma"
    } else if has("qwen3") {
        "qwen3"
    } else if has("qwen2") {
        "qwen2"
    } else if has("bitnet") {
        "bitnet"
    } else if has("mistral") {
        "mistral"
    } else {
        "llama"
    }
}

/// Архітектури, перевірені на паритет із transformers.
pub const SUPPORTED: &[&str] = &[
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "BitNetForCausalLM",
    "Qwen2ForCausalLM",
    "Qwen3ForCausalLM",
    "GemmaForCausalLM",
    "Gemma2ForCausalLM",
    "Gemma3ForCausalLM",
    "Gemma3ForConditionalGeneration",
];

/// (rope_theta, масштабування) з одного словника параметрів RoPE.
fn parse_rope(rp: &Value) -> Result<(Option<f64>, RopeScaling)> {
    let ty = rp
        .get("rope_type")
        .or_else(|| rp.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("default");
    let f = |k: &str, d: f64| rp.get(k).and_then(|v| v.as_f64()).unwrap_or(d) as f32;
    let scaling = match ty {
        "default" => RopeScaling::None,
        "linear" => RopeScaling::Linear { factor: f("factor", 1.0) },
        "llama3" => RopeScaling::Llama3 {
            factor: f("factor", 8.0),
            low_freq_factor: f("low_freq_factor", 1.0),
            high_freq_factor: f("high_freq_factor", 4.0),
            original_max_position_embeddings: f("original_max_position_embeddings", 8192.0),
        },
        _ => bail!("RoPE типу «{ty}» поки не підтримується (є default, linear, llama3)"),
    };
    Ok((rp.get("rope_theta").and_then(|v| v.as_f64()), scaling))
}

/// Частоти RoPE для голови розміру `hd`.
pub(crate) fn rope_inv_freq(hd: usize, theta: f32, scaling: &RopeScaling) -> Vec<f32> {
    (0..hd / 2)
        .map(|i| {
            let f = 1.0 / (theta as f64).powf(2.0 * i as f64 / hd as f64);
            (match *scaling {
                RopeScaling::None => f,
                RopeScaling::Linear { factor } => f / factor as f64,
                RopeScaling::Llama3 {
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position_embeddings: old,
                } => {
                    let (factor, low, high, old) = (
                        factor as f64,
                        low_freq_factor as f64,
                        high_freq_factor as f64,
                        old as f64,
                    );
                    let wavelen = 2.0 * std::f64::consts::PI / f;
                    if wavelen < old / high {
                        f
                    } else if wavelen > old / low {
                        f / factor
                    } else {
                        let smooth = (old / wavelen - low) / (high - low);
                        (1.0 - smooth) * f / factor + smooth * f
                    }
                }
            }) as f32
        })
        .collect()
}

impl HfConfig {
    pub fn from_json(j: &Value) -> Result<Self> {
        let architecture = j
            .get("architectures")
            .and_then(|a| a.get(0))
            .and_then(|a| a.as_str())
            .unwrap_or("")
            .to_string();
        // Мультимодальні моделі (Gemma3ForConditionalGeneration): параметри мовної частини в text_config.
        let t = j.get("text_config").filter(|v| v.is_object()).unwrap_or(j);
        let model_type = t
            .get("model_type")
            .or_else(|| j.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let family = family_of(&architecture, &model_type);
        let gemma = family.starts_with("gemma");
        let gemma3 = family == "gemma3";
        let u = |k: &str| {
            t.get(k)
                .or_else(|| j.get(k))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        let f = |k: &str| t.get(k).or_else(|| j.get(k)).and_then(|v| v.as_f64());
        let s = |k: &str| {
            t.get(k)
                .or_else(|| j.get(k))
                .and_then(|v| v.as_str())
                .map(String::from)
        };
        let b = |k: &str| t.get(k).or_else(|| j.get(k)).and_then(|v| v.as_bool());
        // Gemma 3 зберігає в config.json лише відмінності від Gemma3TextConfig: беремо його значення.
        let d = |k: &str, gemma3_default: usize| -> Result<usize> {
            match u(k) {
                Some(v) => Ok(v),
                None if gemma3 => Ok(gemma3_default),
                None => bail!("config.json: немає {k}"),
            }
        };
        let hidden = d("hidden_size", 2304)?;
        let heads = d("num_attention_heads", 8)?;
        let layers = d("num_hidden_layers", 26)?;
        let head_dim = u("head_dim").unwrap_or(if gemma { 256 } else { hidden / heads });
        let rope_params = t
            .get("rope_parameters")
            .or_else(|| t.get("rope_scaling"))
            .filter(|v| v.is_object());
        // Новий формат transformers: окремі параметри RoPE для глобальних і локальних шарів.
        let (global_rp, local_rp) = match rope_params {
            Some(rp) if rp.get("full_attention").is_some() => {
                (rp.get("full_attention"), rp.get("sliding_attention"))
            }
            other => (other, None),
        };
        let (rp_theta, rope_scaling) = match global_rp {
            Some(rp) => parse_rope(rp)?,
            None => (None, RopeScaling::None),
        };
        let rope_theta = f("rope_theta").or(rp_theta).unwrap_or(match family {
            "bitnet" => 500_000.0,
            "gemma3" | "qwen2" | "qwen3" => 1_000_000.0,
            _ => 10_000.0,
        });
        let rope_local_theta = if gemma3 {
            Some(
                f("rope_local_base_freq")
                    .or_else(|| local_rp.and_then(|r| r.get("rope_theta")).and_then(|v| v.as_f64()))
                    .unwrap_or(10_000.0) as f32,
            )
        } else {
            None
        };
        let qc = j.get("quantization_config").or_else(|| t.get("quantization_config"));
        let qs = |k: &str| {
            qc.and_then(|q| q.get(k))
                .and_then(|v| v.as_str())
                .map(String::from)
        };
        let bitnet = qs("quant_method").as_deref() == Some("bitnet") || model_type == "bitnet";
        let act = if gemma {
            // Як у transformers: Gemma завжди використовує наближення gelu через tanh.
            s("hidden_activation").unwrap_or_else(|| "gelu_pytorch_tanh".into())
        } else {
            s("hidden_act").unwrap_or_else(|| {
                if model_type == "bitnet" {
                    "relu2".into()
                } else {
                    "silu".into()
                }
            })
        };
        let act = match act.as_str() {
            "gelu_new" | "gelu_fast" => "gelu_pytorch_tanh".to_string(),
            "swish" => "silu".to_string(),
            _ => act,
        };
        ensure!(
            matches!(
                act.as_str(),
                "relu2" | "silu" | "gelu" | "gelu_pytorch_tanh" | "relu"
            ),
            "функція активації «{act}» не підтримується"
        );
        let sliding_window = u("sliding_window").or(if gemma3 { Some(4096) } else { None });
        let use_sliding = match family {
            "qwen2" | "qwen3" => b("use_sliding_window").unwrap_or(false),
            _ => true,
        };
        let layer_sliding: Vec<bool> = match t.get("layer_types").and_then(|v| v.as_array()) {
            Some(a) => (0..layers)
                .map(|i| a.get(i).and_then(|v| v.as_str()) == Some("sliding_attention"))
                .collect(),
            None => (0..layers)
                .map(|i| match family {
                    "gemma2" => i % 2 == 0,
                    "gemma3" => (i + 1) % u("sliding_window_pattern").unwrap_or(6).max(1) != 0,
                    "qwen2" | "qwen3" => i >= u("max_window_layers").unwrap_or(layers),
                    "mistral" => true,
                    _ => false,
                })
                .collect(),
        };
        let sliding_window = sliding_window.filter(|_| use_sliding && layer_sliding.iter().any(|&s| s));
        let layer_sliding = if sliding_window.is_some() {
            layer_sliding
        } else {
            vec![false; layers]
        };
        let softcap = |k: &str| f(k).filter(|v| *v > 0.0).map(|v| v as f32);
        let query_scale = if gemma {
            (f("query_pre_attn_scalar").unwrap_or(head_dim as f64) as f32).powf(-0.5)
        } else {
            (head_dim as f32).powf(-0.5)
        };
        let mut eos = ids(t.get("eos_token_id").or_else(|| j.get("eos_token_id")));
        eos.dedup();
        Ok(HfConfig {
            // Для Gemma 3 vocab уточнюється за формою ембедінгів під час завантаження.
            vocab: d("vocab_size", 262_208)?,
            intermediate: d("intermediate_size", 9216)?,
            layers,
            kv_heads: u("num_key_value_heads").unwrap_or(if gemma3 { 4 } else { heads }),
            eps: f("rms_norm_eps").unwrap_or(1e-6) as f32,
            max_ctx: u("max_position_embeddings").unwrap_or(if gemma3 { 131_072 } else { 4096 }),
            tie_embeddings: b("tie_word_embeddings").unwrap_or(gemma),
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
            bos: ids(t.get("bos_token_id").or_else(|| j.get("bos_token_id")))
                .first()
                .copied(),
            eos,
            norm_offset: if gemma { 1.0 } else { 0.0 },
            embed_scale: if gemma { (hidden as f32).sqrt() } else { 1.0 },
            query_scale,
            attn_softcap: softcap("attn_logit_softcapping"),
            final_softcap: softcap("final_logit_softcapping"),
            sliding_window,
            layer_sliding,
            family: family.to_string(),
            architecture,
            model_type,
            hidden,
            heads,
            head_dim,
            rope_theta: rope_theta as f32,
            rope_scaling,
            rope_local_theta,
            act,
            bitnet,
        })
    }

    /// Грубо: скільки параметрів у моделі (для вибору квантизації й оцінки пам'яті).
    pub fn param_count(&self) -> usize {
        let per = self.hidden * (self.heads * self.head_dim) * 2
            + self.hidden * (self.kv_heads * self.head_dim) * 2
            + self.hidden * self.intermediate * 3;
        self.layers * per + self.vocab * self.hidden * if self.tie_embeddings { 1 } else { 2 }
    }

    /// Скільки пам'яті займуть ваги після завантаження з такою квантизацією (оцінка).
    pub fn estimate_bytes(&self, quant: HfQuant) -> u64 {
        let p = self.param_count() as f64;
        let bpw = if self.bitnet {
            // Тернарні шари (~0.25 байта) + lm_head (int8 за замовчуванням) і ембедінги (bf16, mmap).
            let n = (self.vocab * self.hidden) as f64;
            let head = match quant.resolve(self.param_count(), true) {
                Some(Precision::Int4) => n * 0.5625,
                Some(Precision::Int8) => n * 1.03,
                _ => n * 2.0,
            };
            let emb = if self.tie_embeddings { 0.0 } else { n * 2.0 };
            return ((p - n * if self.tie_embeddings { 1.0 } else { 2.0 }) * 0.26 + head + emb)
                as u64;
        } else {
            match quant.resolve(self.param_count(), false) {
                Some(Precision::Int4) => 0.5625,
                Some(Precision::Int8) => 1.03,
                _ => 2.0,
            }
        };
        (p * bpw) as u64
    }

    /// Оцінка пам'яті моделі з теки (None — не HF-модель або помилка в config.json).
    pub fn estimate_dir(dir: &Path, quant: HfQuant) -> Option<u64> {
        if crate::gguf::is_path(dir) {
            return Some(dir.metadata().ok()?.len());
        }
        let j: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
        HfConfig::from_json(&j).ok().map(|c| c.estimate_bytes(quant))
    }
}

// ---------------------------------------------------------------- safetensors (кілька файлів, mmap)

pub(crate) struct TensorRef {
    shard: usize,
    dtype: Dtype,
    gguf_quant: Option<crate::quant::GgufQuant>,
    pub(crate) shape: Vec<usize>,
    offset: usize,
    len: usize,
}

pub(crate) struct Shards {
    maps: Vec<Arc<Mmap>>,
    index: HashMap<String, TensorRef>,
}

impl Shards {
    fn from_gguf(gguf: &crate::gguf::Gguf) -> Self {
        let gemma = gguf.metadata.get("general.architecture").and_then(Value::as_str) == Some("gemma3");
        Self::named(gguf, |name| gguf_tensor_name(name, gemma))
    }

    /// Тензори GGUF під іменами, які дає `name` (None — тензор не потрібен).
    pub(crate) fn named(gguf: &crate::gguf::Gguf, name: impl Fn(&str) -> Option<String>) -> Self {
        use crate::gguf::Encoding;
        let index = gguf.tensors.iter().filter_map(|(raw, t)| {
            let name = name(raw)?;
            let (dtype, gguf_quant) = match t.encoding {
                Encoding::F32 => (Dtype::F32, None),
                Encoding::F16 => (Dtype::F16, None),
                Encoding::Bf16 => (Dtype::BF16, None),
                Encoding::Quant(q) => (Dtype::I8, Some(q)),
            };
            Some((name, TensorRef {
                shard: 0, dtype, gguf_quant, shape: t.shape.clone(), offset: t.offset, len: t.len,
            }))
        }).collect();
        Self { maps: vec![Arc::clone(&gguf.map)], index }
    }

    pub(crate) fn rename(&mut self, name: impl Fn(&str) -> Option<String>) {
        self.index = std::mem::take(&mut self.index).into_iter().filter_map(|(old, t)| Some((name(&old)?, t))).collect();
    }

    pub(crate) fn open(dir: &Path) -> Result<Self> {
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
                        gguf_quant: None,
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

    pub(crate) fn get(&self, name: &str) -> Result<&TensorRef> {
        self.index
            .get(name)
            .with_context(|| format!("у чекпойнті немає тензора {name}"))
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn bytes(&self, t: &TensorRef) -> &[u8] {
        &self.maps[t.shard][t.offset..t.offset + t.len]
    }

    fn buf<T: bytemuck::Pod>(&self, t: &TensorRef) -> Buf<T> {
        Buf::from_mmap(&self.maps[t.shard], t.offset, t.len)
    }

    /// Будь-який дійсний тензор як f32 (для норм, масштабів, зміщень).
    pub(crate) fn f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        crate::buf::floats(t.dtype, self.bytes(t)).with_context(|| format!("{name}: тип {:?} не підтримується", t.dtype))
    }

    /// Дійсна матриця [out, in] без копіювання (bf16/f16/f32 з mmap).
    fn float_linear(&self, name: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
        let t = self.get(name)?;
        ensure!(
            t.shape.iter().product::<usize>() == in_dim * out_dim,
            "{name}: форма {:?}, очікувалось [{out_dim}, {in_dim}]",
            t.shape
        );
        if let Some(format) = t.gguf_quant {
            return Linear::from_raw(in_dim, out_dim, Weights::Gguf { data: self.buf(t), format });
        }
        let w = match t.dtype {
            Dtype::BF16 => Weights::Bf16(self.buf(t)),
            Dtype::F16 => Weights::F16(self.buf(t)),
            Dtype::F32 => Weights::F32(self.buf(t)),
            d => bail!("{name}: тип {d:?} не підтримується для дійсних ваг"),
        };
        Linear::from_raw(in_dim, out_dim, w)
    }

    /// Рядок r дійсної матриці [rows, n] у `out` (bf16/f16/f32).
    fn read_row(&self, t: &TensorRef, r: usize, n: usize, out: &mut [f32]) {
        let row = n * t.dtype.bitsize() / 8;
        crate::buf::read_floats(t.dtype, &self.bytes(t)[r * row..(r + 1) * row], out);
    }

    /// Дійсна матриця: як у файлі або квантизована до int8/int4 пострічково.
    fn float_or_quant(&self, name: &str, in_dim: usize, out_dim: usize, quant: Option<Precision>) -> Result<Linear> {
        let t = self.get(name)?;
        match quant {
            Some(p) if in_dim.is_multiple_of(crate::quant::GROUP) && matches!(t.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) => {
                ensure!(
                    t.shape.iter().product::<usize>() == in_dim * out_dim,
                    "{name}: форма {:?}, очікувалось [{out_dim}, {in_dim}]",
                    t.shape
                );
                Linear::quantize_rows(in_dim, out_dim, p, |r, buf| self.read_row(t, r, in_dim, buf))
            }
            _ => self.float_linear(name, in_dim, out_dim),
        }
    }
}

// ---------------------------------------------------------------- шари

/// Лінійний шар HF-моделі: тернарний BitLinear (з int8-активаціями) або звичайний.
pub struct HfLinear {
    pub lin: Linear,
    /// Квантизувати вхід до int8 на токен (BitLinear).
    pub(crate) act_quant: bool,
    pub(crate) bias: Option<Vec<f32>>,
    /// RMSNorm на вході (quantization_config.use_rms_norm).
    pub(crate) pre_norm: Option<(Vec<f32>, f32)>,
}

impl HfLinear {
    pub(crate) fn forward(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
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
        } else if self.lin.supports_q8() {
            self.lin.forward_batch_q8(xs)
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

    /// Кілька шарів з тим самим входом (q/k/v, gate/up): тернарні BitLinear рахуються за один
    /// паралельний прохід. Тернарні й звичайні Q8-шари повторно використовують квантування
    /// входу в межах відповідної групи, якщо не мають власної вхідної нормалізації.
    pub(crate) fn forward_many(lins: &[&HfLinear], xs: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
        let fused = lins
            .iter()
            .all(|l| l.act_quant && l.pre_norm.is_none() && l.bias.is_none());
        if lins.len() >= 2 && fused {
            let q: Vec<(Vec<i8>, f32)> = xs.iter().map(|x| quantize_act_i8(x)).collect();
            let ls: Vec<&Linear> = lins.iter().map(|l| &l.lin).collect();
            return Linear::forward_many_i8(&ls, &q);
        }
        let (mut shared, mut shared256) = (None, None);
        let eligible = |l: &HfLinear| !l.act_quant && l.pre_norm.is_none() && l.lin.supports_q8();
        let share = lins.iter().filter(|l| eligible(l)).take(2).count() == 2;
        lins.iter().map(|l| {
            if !share || !eligible(l) {
                return l.forward(xs);
            }
            let mut ys = if l.lin.wants_q256() {
                l.lin.forward_q256(shared256.get_or_insert_with(|| quantize_all(xs, ActQ256::new)))
            } else {
                l.lin.forward_prequantized_q8(shared.get_or_insert_with(|| quantize_all(xs, quantize_act_q8)))
            };
            if let Some(bias) = &l.bias {
                for y in &mut ys {
                    for (v, b) in y.iter_mut().zip(bias) {
                        *v += b;
                    }
                }
            }
            ys
        }).collect()
    }

    /// dx = ∂y/∂x · dy (ваги заморожені; квантизація активацій — straight-through).
    pub(crate) fn backward_input(&self, xs: &[Vec<f32>], dys: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let dn = self.lin.backward_input(dys);
        match &self.pre_norm {
            Some((w, eps)) => xs
                .iter()
                .zip(&dn)
                .map(|(x, d)| rms_norm_backward(x, w, *eps, d))
                .collect(),
            None => dn,
        }
    }
}

pub(crate) struct Layer {
    pub(crate) in_norm: Vec<f32>,
    /// Gemma 2/3: норма виходу уваги перед залишковим з'єднанням.
    pub(crate) attn_out_norm: Option<Vec<f32>>,
    /// Норма перед FFN (у Llama — post_attention_layernorm, у Gemma — pre_feedforward_layernorm).
    pub(crate) ffn_in_norm: Vec<f32>,
    pub(crate) ffn_out_norm: Option<Vec<f32>>,
    /// Qwen3, Gemma 3: RMSNorm кожної голови q і k перед RoPE.
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    pub(crate) q: HfLinear,
    pub(crate) k: HfLinear,
    pub(crate) v: HfLinear,
    pub(crate) o: HfLinear,
    pub(crate) attn_sub_norm: Option<Vec<f32>>,
    pub(crate) gate: HfLinear,
    pub(crate) up: HfLinear,
    pub(crate) down: HfLinear,
    pub(crate) ffn_sub_norm: Option<Vec<f32>>,
    pub(crate) sliding: bool,
}

enum Embedding {
    MappedLinear(Linear),
    Bf16(Buf<u16>),
    F16(Buf<u16>),
    F32(Buf<f32>),
    /// Спільна з квантизованим `lm_head` матриця: рядок розпаковується з неї.
    Head,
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

/// Параметри завантаження HF-моделі.
#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub scale: ScaleMode,
    pub quant: HfQuant,
}

pub struct HfModel {
    interleaved_rope: bool,
    pub cfg: HfConfig,
    pub dir: PathBuf,
    embed: Embedding,
    pub(crate) layers: Vec<Layer>,
    pub(crate) norm: Vec<f32>,
    pub(crate) lm_head: Linear,
    pub(crate) inv_freq: Vec<f32>,
    /// Частоти RoPE для шарів з ковзним вікном (Gemma 3), інакше ті самі, що й `inv_freq`.
    pub(crate) inv_freq_local: Vec<f32>,
    pub scale_mode: ScaleMode,
    /// Точність, до якої квантизовано дійсні ваги (None — як у файлі).
    pub quant: Option<Precision>,
    /// Точність KV-кешу для нових станів.
    pub kv_precision: KvPrecision,
    /// Спільні префікси промптів між чатами.
    pub prefix_cache: PrefixCache,
    images: std::sync::Mutex<Images>,
}

/// Найбільше токенів на одне зображення (Gemma 3 використовує саме стільки).
pub const IMAGE_TOKENS: usize = 256;
/// Номери, з яких починаються токени зображень: у словнику таких немає. Кожне зображення має
/// власні номери, тож кеш K/V порівнює контексти зі світлинами так само, як звичайний текст.
const IMAGE_BASE: u32 = 1 << 31;
/// Скільки оброблених зображень тримати: кожне займає до 4 МБ, а рахується десятки секунд.
const IMAGES_KEPT: usize = 8;

/// Зір моделі й зображення, які вона вже бачила.
#[derive(Default)]
struct Images {
    vision: Option<Arc<crate::vision::Vision>>,
    /// Відбиток файлу → номер зображення.
    known: HashMap<[u8; 32], u32>,
    /// Вектори останніх зображень, найсвіжіше в кінці.
    ready: Vec<(u32, Arc<Vec<Vec<f32>>>)>,
}

/// Номер зображення, якому належить токен.
fn image_of(token: u32) -> Option<u32> {
    token.checked_sub(IMAGE_BASE).map(|t| t / IMAGE_TOKENS as u32)
}

fn numbers(image: u32, len: usize) -> Vec<u32> {
    let first = IMAGE_BASE + image * IMAGE_TOKENS as u32;
    (first..first + len as u32).collect()
}

/// Ділить токени на пакети: текст по 32, а зображення цілком, бо його токени бачать одне одного.
fn batches(tokens: &[u32]) -> impl Iterator<Item = &[u32]> {
    tokens.chunk_by(|&a, &b| image_of(a) == image_of(b)).flat_map(|run| {
        run.chunks(if image_of(run[0]).is_some() { IMAGE_TOKENS } else { 32 })
    })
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
        let blk = if head_dim.is_multiple_of(KV_BLOCK) { KV_BLOCK } else { head_dim };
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

    /// Копія перших `n` позицій (лише потрібні байти, без запасу буфера).
    pub fn prefix(&self, n: usize) -> KvStore {
        let keep = n * self.row;
        let buf = match &self.buf {
            KvBuf::F32(v) => KvBuf::F32(v[..keep].to_vec()),
            KvBuf::F16(v) => KvBuf::F16(v[..keep].to_vec()),
            KvBuf::Int8 { q, s } => KvBuf::Int8 {
                q: q[..keep].to_vec(),
                s: s[..n * (self.row / self.blk)].to_vec(),
            },
        };
        KvStore {
            buf,
            row: self.row,
            blk: self.blk,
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

/// Кеш спільних префіксів промпту між чатами (системний промпт, опис інструментів агента).
///
/// Кожен новий чат починається з того самого системного промпту, і без кешу він щоразу
/// проходить через модель заново (для агента з описом інструментів це сотні токенів).
/// Кеш сам знаходить спільний початок: коли два чати починаються з порожнього стану, їхній
/// найдовший спільний префікс токенів зберігається як готовий KV-стан, і наступні нові чати
/// копіюють його замість prefill. Лише для базової моделі (з LoRA K/V інші).
#[derive(Default)]
pub struct PrefixCache {
    inner: std::sync::Mutex<PrefixInner>,
}

#[derive(Default)]
struct PrefixInner {
    /// Токени останнього промпту, що починався з порожнього стану.
    last: Vec<u32>,
    /// Збережені префікси, найсвіжіші в кінці.
    states: Vec<HfState>,
    hits: usize,
}

impl PrefixCache {
    /// Найкоротший префікс, який варто зберігати.
    pub const MIN_TOKENS: usize = 16;
    /// Найдовший префікс (KV-кеш займає пам'ять: ~40 КБ на токен для BitNet 2B в int8).
    pub const MAX_TOKENS: usize = 2048;
    const SLOTS: usize = 3;

    fn lookup(&self, ids: &[u32]) -> Option<HfState> {
        let mut g = self.inner.lock().ok()?;
        let (i, n) = g
            .states
            .iter()
            .enumerate()
            .map(|(i, s)| (i, common_prefix(&s.tokens, ids)))
            .max_by_key(|x| x.1)?;
        // Префікс має бути збережений цілком: інакше це випадковий збіг початку шаблону.
        if n < Self::MIN_TOKENS || n < g.states[i].pos() {
            return None;
        }
        g.hits += 1;
        let st = g.states.remove(i);
        let out = st.clone();
        g.states.push(st);
        Some(out)
    }

    fn learn(&self, st: &HfState, ids: &[u32]) {
        let Ok(mut g) = self.inner.lock() else { return };
        let n = common_prefix(&g.last, ids)
            .min(st.pos())
            .min(Self::MAX_TOKENS);
        g.last = ids.to_vec();
        if n < Self::MIN_TOKENS
            || g.states
                .iter()
                .any(|s| s.pos() >= n && common_prefix(&s.tokens, ids) >= n)
        {
            return;
        }
        // Довший префікс того самого початку замінює коротший.
        g.states.retain(|s| common_prefix(&s.tokens, ids) < s.pos());
        if g.states.len() >= Self::SLOTS {
            g.states.remove(0);
        }
        g.states.push(st.prefix(n));
    }

    /// Скільки разів префікс узято з кешу.
    pub fn hits(&self) -> usize {
        self.inner.lock().map(|g| g.hits).unwrap_or(0)
    }

    /// Пам'ять збережених префіксів.
    pub fn bytes(&self) -> usize {
        self.inner
            .lock()
            .map(|g| g.states.iter().map(|s| s.bytes()).sum())
            .unwrap_or(0)
    }

    pub fn clear(&self) {
        if let Ok(mut g) = self.inner.lock() {
            *g = PrefixInner::default();
        }
    }
}

pub(crate) fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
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
    /// Копія перших `n` токенів стану.
    pub fn prefix(&self, n: usize) -> HfState {
        let n = n.min(self.pos());
        HfState {
            tokens: self.tokens[..n].to_vec(),
            k: self.k.iter().map(|c| c.prefix(n)).collect(),
            v: self.v.iter().map(|c| c.prefix(n)).collect(),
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

/// Позицій кешу на одну задачу уваги.
const ATT_BLOCK: usize = 128;

/// Частковий результат уваги групи голів (GQA) по шматку позицій: максимум і сума
/// експонент для кожної голови та ненормований зважений вектор V.
struct AttnPart {
    m: Vec<f32>,
    l: Vec<f32>,
    acc: Vec<f32>,
}

impl AttnPart {
    fn merge(self, o: AttnPart) -> AttnPart {
        let hd = self.acc.len() / self.m.len();
        let mut r = self;
        for g in 0..r.m.len() {
            let m = r.m[g].max(o.m[g]);
            let (a, b) = ((r.m[g] - m).exp(), (o.m[g] - m).exp());
            r.l[g] = r.l[g] * a + o.l[g] * b;
            for (x, y) in r.acc[g * hd..(g + 1) * hd]
                .iter_mut()
                .zip(&o.acc[g * hd..(g + 1) * hd])
            {
                *x = *x * a + y * b;
            }
            r.m[g] = m;
        }
        r
    }

    fn finish(mut self, hd: usize) -> Vec<f32> {
        for (g, l) in self.l.iter().enumerate() {
            let inv = 1.0 / l;
            self.acc[g * hd..(g + 1) * hd]
                .iter_mut()
                .for_each(|v| *v *= inv);
        }
        self.acc
    }
}

/// Скалярний добуток з 8 незалежними суматорами (компілятор векторизує його в AVX).
#[inline(always)]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f32>()
}

#[derive(Default)]
struct AttentionScratch {
    row: Vec<f32>,
    scores: Vec<f32>,
}

thread_local! {
    static ATTENTION_SCRATCH: std::cell::RefCell<AttentionScratch> = Default::default();
}

/// Увага голів однієї групи `qs` (group · hd) на позиції `js` кешу.
#[allow(clippy::too_many_arguments)]
fn attend_span(
    qs: &[f32],
    kc: &KvStore,
    vc: &KvStore,
    off: usize,
    hd: usize,
    js: std::ops::Range<usize>,
    scale: f32,
    softcap: Option<f32>,
    scratch: &mut AttentionScratch,
) -> AttnPart {
    let group = qs.len() / hd;
    let len = js.len();
    scratch.row.resize(hd, 0.0);
    scratch.scores.resize(group * len, 0.0);
    let row = &mut scratch.row;
    let sc = &mut scratch.scores;
    for (jj, j) in js.clone().enumerate() {
        kc.read(j, off, row);
        for g in 0..group {
            let s = dot8(&qs[g * hd..(g + 1) * hd], row) * scale;
            sc[g * len + jj] = match softcap {
                Some(cap) => cap * (s / cap).tanh(),
                None => s,
            };
        }
    }
    let mut m = vec![0f32; group];
    let mut l = vec![0f32; group];
    for (g, s) in sc.chunks_mut(len).enumerate() {
        let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for x in s.iter_mut() {
            *x = (*x - mx).exp();
            sum += *x;
        }
        m[g] = mx;
        l[g] = sum;
    }
    let mut acc = vec![0f32; group * hd];
    for (jj, j) in js.enumerate() {
        vc.read(j, off, row);
        for g in 0..group {
            let w = sc[g * len + jj];
            for (o, vv) in acc[g * hd..(g + 1) * hd].iter_mut().zip(row.iter()) {
                *o += w * vv;
            }
        }
    }
    AttnPart { m, l, acc }
}

pub(crate) fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = dot8(x, x) / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

/// Градієнт RMSNorm за входом: y = x·r·w, r = 1/√(mean(x²)+eps).
pub(crate) fn rms_norm_backward(x: &[f32], w: &[f32], eps: f32, dy: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    let ms = x.iter().map(|v| v * v).sum::<f32>() / n;
    let r = 1.0 / (ms + eps).sqrt();
    let gx: f32 = dy.iter().zip(w).zip(x).map(|((d, w), x)| d * w * x).sum();
    let c = r * r * r * gx / n;
    dy.iter()
        .zip(w)
        .zip(x)
        .map(|((d, w), x)| r * d * w - c * x)
        .collect()
}

/// RoPE як у Llama: пари (i, i + d/2), `rotate_half`. `sign = -1` — обернений поворот (для backward).
pub(crate) fn rope_half_dir(v: &mut [f32], pos: usize, inv_freq: &[f32], sign: f32) {
    let half = v.len() / 2;
    for i in 0..half {
        let (s, c) = (pos as f32 * inv_freq[i]).sin_cos();
        let s = s * sign;
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
    }
}

fn rope_table(start: usize, count: usize, inv: &[f32]) -> Vec<(f32, f32)> {
    (start..start + count).flat_map(|pos| {
        inv.iter().map(move |&f| (pos as f32 * f).sin_cos())
    }).collect()
}

fn rope_interleaved(v: &mut [f32], angles: &[(f32, f32)]) {
    for (pair, &(s, c)) in v.chunks_exact_mut(2).zip(angles) {
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * c - b * s;
        pair[1] = b * c + a * s;
    }
}

fn rope_cached(v: &mut [f32], angles: &[(f32, f32)]) {
    let (a, b) = v.split_at_mut(v.len() / 2);
    for ((a, b), &(s, c)) in a.iter_mut().zip(b).zip(angles) {
        (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
    }
}

#[cfg(test)]
fn rope_half(v: &mut [f32], pos: usize, inv_freq: &[f32]) {
    rope_half_dir(v, pos, inv_freq, 1.0)
}

pub(crate) fn act(name: &str, x: f32) -> f32 {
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

/// g = act(g) · u. Для GELU (tanh) і SiLU це g · u / (1 + e^z), тож цикл векторизується.
fn gate(name: &str, g: &mut [f32], u: &[f32]) {
    match name {
        "relu" | "relu2" | "gelu" => g.iter_mut().zip(u).for_each(|(g, u)| *g = act(name, *g) * u),
        "gelu_pytorch_tanh" => g.iter_mut().zip(u).for_each(|(g, u)| {
            let x = *g;
            *g = x * u / (1.0 + fast_exp(-1.595_769_2 * (x + 0.044_715 * x * x * x)));
        }),
        _ => g.iter_mut().zip(u).for_each(|(g, u)| *g = *g * u / (1.0 + fast_exp(-*g))),
    }
}

/// e^x без викликів libm і розгалужень (відносна похибка до 1e-6): 2^n · e^r, |r| ≤ ln 2 / 2.
#[inline(always)]
pub(crate) fn fast_exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    // Додавання 1.5 · 2^23 округлює до цілого й лишає його в молодших бітах мантиси.
    let shifted = x * std::f32::consts::LOG2_E + 12_582_912.0;
    let n = shifted - 12_582_912.0;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))));
    p * f32::from_bits((shifted.to_bits() << 23).wrapping_add(127 << 23))
}

/// Похідна функції активації.
pub(crate) fn act_grad(name: &str, x: f32) -> f32 {
    match name {
        "relu2" => 2.0 * x.max(0.0),
        "relu" => (x > 0.0) as u8 as f32,
        "gelu" => {
            let cdf = 0.5 * (1.0 + libm_erf(x / std::f32::consts::SQRT_2));
            let pdf = (-0.5 * x * x).exp() / (2.0 * std::f32::consts::PI).sqrt();
            cdf + x * pdf
        }
        "gelu_pytorch_tanh" => {
            let k = 0.797_884_6f32;
            let u = k * (x + 0.044_715 * x * x * x);
            let t = u.tanh();
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044_715 * x * x)
        }
        _ => {
            let s = 1.0 / (1.0 + (-x).exp());
            s * (1.0 + x * (1.0 - s))
        }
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

/// Префікси імен тензорів: звичайні моделі, Gemma 3 з картинками (старий і новий формат).
const PREFIXES: &[&str] = &["model.", "model.language_model.", "language_model.model.", ""];
const HEADS: &[&str] = &["lm_head.weight", "language_model.lm_head.weight"];

fn gguf_tensor_name(name: &str, gemma: bool) -> Option<String> {
    let top = match name {
        "token_embd.weight" => Some("model.embed_tokens.weight"),
        "output_norm.weight" => Some("model.norm.weight"),
        "output.weight" => Some("lm_head.weight"),
        "rope_freqs.weight" => Some("rope_freqs.weight"),
        _ => None,
    };
    if let Some(name) = top {
        return Some(name.into());
    }
    let (i, tail) = name.strip_prefix("blk.")?.split_once('.')?;
    let (proj, field) = tail.rsplit_once('.')?;
    let proj = match proj {
        "attn_norm" => "input_layernorm",
        // Gemma має «сендвіч»-норми: ffn_norm стоїть перед FFN, а норма після уваги окрема.
        "ffn_norm" if gemma => "pre_feedforward_layernorm",
        "post_attention_norm" if gemma => "post_attention_layernorm",
        "post_ffw_norm" if gemma => "post_feedforward_layernorm",
        "ffn_norm" => "post_attention_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        _ => return None,
    };
    Some(format!("model.layers.{i}.{proj}.{field}"))
}

fn gguf_config(gguf: &crate::gguf::Gguf) -> Result<HfConfig> {
    let m = &gguf.metadata;
    let arch = m.get("general.architecture").and_then(Value::as_str)
        .context("GGUF: немає general.architecture")?;
    let field = |suffix| m.get(&format!("{arch}.{suffix}"));
    let num = |suffix| field(suffix).and_then(Value::as_u64);
    let nn = |suffix| -> Result<u64> {
        num(suffix).filter(|&n| n > 0 && n <= 1_048_576)
            .with_context(|| format!("GGUF: некоректне значення {arch}.{suffix}"))
    };
    let architecture = match arch {
        "llama" if num("attention.sliding_window").unwrap_or(0) > 0 => "MistralForCausalLM",
        "llama" => "LlamaForCausalLM",
        "qwen2" => "Qwen2ForCausalLM",
        "qwen3" => "Qwen3ForCausalLM",
        "gemma3" => "Gemma3ForCausalLM",
        _ => bail!("GGUF: архітектура {arch:?} поки не підтримується"),
    };
    let gemma = arch == "gemma3";
    ensure!(num("expert_count").unwrap_or(0) == 0, "GGUF: MoE поки не підтримується");
    let (hidden, heads) = (nn("embedding_length")?, nn("attention.head_count")?);
    let kv_heads = num("attention.head_count_kv").unwrap_or(heads);
    let head_dim = num("attention.key_length").unwrap_or(hidden / heads);
    ensure!(kv_heads > 0 && heads % kv_heads == 0 && head_dim > 0 && head_dim % 2 == 0
        && heads.checked_mul(head_dim).is_some_and(|d| d <= 1_048_576)
        && num("attention.value_length").is_none_or(|d| d == head_dim)
        && num("rope.dimension_count").is_none_or(|d| d == head_dim),
        "GGUF: непідтримувані розміри уваги або RoPE");
    let tensor = gguf.tensors.get("token_embd.weight").context("GGUF: немає token_embd.weight")?;
    ensure!(tensor.shape.len() == 2 && tensor.shape[0] <= 1_048_576 && tensor.shape[1] == hidden as usize,
        "GGUF: некоректна форма token_embd.weight");
    let vocab = tensor.shape[0];
    let eos: Vec<_> = ["eos_token_id", "eot_token_id", "eom_token_id"].iter().filter_map(|key|
        m.get(&format!("tokenizer.ggml.{key}")).and_then(Value::as_u64).filter(|&id| id < vocab as u64)).collect();
    let mut config = serde_json::json!({
        "architectures":[architecture],
        "hidden_size":hidden,
        "num_attention_heads":heads,
        "num_key_value_heads":kv_heads,
        "head_dim":head_dim,
        "intermediate_size":nn("feed_forward_length")?,
        "num_hidden_layers":nn("block_count")?,
        "vocab_size":vocab,
        "max_position_embeddings":nn("context_length")?,
        "rms_norm_eps":field("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).unwrap_or(if gemma { 1e-6 } else { 1e-5 }),
        "rope_theta":field("rope.freq_base").and_then(Value::as_f64).unwrap_or(if gemma { 1_000_000.0 } else { 10_000.0 }),
        "tie_word_embeddings":!gguf.tensors.contains_key("output.weight"),
        "bos_token_id":m.get("tokenizer.ggml.bos_token_id").and_then(Value::as_u64).filter(|&id| id < vocab as u64),
        "eos_token_id":eos,
        "sliding_window":num("attention.sliding_window").filter(|&n| n > 0)
    });
    if gemma {
        // query_pre_attn_scalar у GGUF не записують: для 27B (62 шари) це hidden / heads, для решти — head_dim.
        config["query_pre_attn_scalar"] = if num("block_count") == Some(62) { hidden / heads } else { head_dim }.into();
        config["rope_local_base_freq"] = field("rope.freq_base_swa").and_then(Value::as_f64).unwrap_or(10_000.0).into();
        config["final_logit_softcapping"] = field("final_logit_softcapping").cloned().unwrap_or_default();
        if field("attention.sliding_window_pattern").is_some() {
            config["sliding_window_pattern"] = nn("attention.sliding_window_pattern")?.into();
        }
    }
    match field("rope.scaling.type").and_then(Value::as_str).unwrap_or("none") {
        "none" => {}
        "linear" => {
            let factor = field("rope.scaling.factor").and_then(Value::as_f64)
                .filter(|f| *f > 0.0).context("GGUF: некоректний rope.scaling.factor")?;
            config["rope_scaling"] = serde_json::json!({"type":"linear","factor":factor});
        }
        kind => bail!("GGUF: масштабування RoPE {kind:?} поки не підтримується"),
    }
    ensure!(num("block_count").is_some_and(|n| n <= gguf.tensors.len() as u64 / 7),
        "GGUF: не вистачає тензорів для вказаної кількості шарів");
    let mut cfg = HfConfig::from_json(&config)?;
    // Конвертер llama.cpp уже додав 1 до ваг RMSNorm у Gemma.
    cfg.norm_offset = 0.0;
    Ok(cfg)
}

impl HfModel {
    /// Чи схожа тека на HF-модель (є config.json з `architectures`).
    pub fn looks_like_hf(dir: &Path) -> bool {
        if crate::gguf::is_path(dir) {
            return dir.is_file();
        }
        std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .is_some_and(|j| j.get("architectures").is_some())
    }

    /// Завантаження без квантизації дійсних ваг (як у файлі).
    pub fn load(dir: &Path, scale_mode: ScaleMode) -> Result<Self> {
        Self::load_with(
            dir,
            LoadOptions {
                scale: scale_mode,
                quant: HfQuant::None,
            },
        )
    }

    pub fn load_with(dir: &Path, opts: LoadOptions) -> Result<Self> {
        if crate::gguf::is_path(dir) {
            return Self::from_gguf(dir, &crate::gguf::Gguf::open(dir)?, opts);
        }
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("не вдалося прочитати {}/config.json", dir.display()))?;
        let j: Value = serde_json::from_str(&raw)?;
        let mut cfg = HfConfig::from_json(&j)?;
        if !cfg.architecture.is_empty() && !SUPPORTED.contains(&cfg.architecture.as_str()) {
            tracing::warn!(
                "архітектура {} не перевірялась; пробую як {} (перевірені: {})",
                cfg.architecture,
                cfg.family,
                SUPPORTED.join(", ")
            );
        }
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
        Self::from_shards(dir, cfg, Shards::open(dir)?, opts, false)
    }

    pub(crate) fn from_gguf(dir: &Path, gguf: &crate::gguf::Gguf, mut opts: LoadOptions) -> Result<Self> {
        ensure!(matches!(opts.quant, HfQuant::None | HfQuant::Auto),
            "GGUF використовує квантизацію з файлу. Вкажіть --hf-quant none або auto");
        let cfg = gguf_config(gguf)?;
        let interleaved = cfg.family == "llama" || cfg.family == "mistral";
        opts.quant = HfQuant::None;
        let st = Shards::from_gguf(gguf);
        let shape = |name: &str, shape: &[usize]| -> Result<()> {
            let tensor = st.get(name)?;
            ensure!(tensor.shape == shape, "{name}: очікувана форма {shape:?}, отримано {:?}", tensor.shape);
            Ok(())
        };
        shape("model.norm.weight", &[cfg.hidden])?;
        if st.has("lm_head.weight") {
            shape("lm_head.weight", &[cfg.vocab, cfg.hidden])?;
        }
        for i in 0..cfg.layers {
            let prefix = format!("model.layers.{i}");
            let gemma = cfg.family == "gemma3";
            let sandwich: &[_] = if gemma { &["pre_feedforward_layernorm", "post_feedforward_layernorm"] } else { &[] };
            for name in ["input_layernorm", "post_attention_layernorm"].iter().chain(sandwich) {
                shape(&format!("{prefix}.{name}.weight"), &[cfg.hidden])?;
            }
            let q = cfg.heads * cfg.head_dim;
            let kv = cfg.kv_heads * cfg.head_dim;
            for (name, out, input) in [
                ("self_attn.q_proj", q, cfg.hidden),
                ("self_attn.k_proj", kv, cfg.hidden),
                ("self_attn.v_proj", kv, cfg.hidden),
                ("self_attn.o_proj", cfg.hidden, q),
                ("mlp.gate_proj", cfg.intermediate, cfg.hidden),
                ("mlp.up_proj", cfg.intermediate, cfg.hidden),
                ("mlp.down_proj", cfg.hidden, cfg.intermediate),
            ] {
                shape(&format!("{prefix}.{name}.weight"), &[out, input])?;
                let bias = format!("{prefix}.{name}.bias");
                if st.has(&bias) {
                    shape(&bias, &[out])?;
                }
            }
            for name in ["q_norm", "k_norm"] {
                let name = format!("{prefix}.self_attn.{name}.weight");
                if st.has(&name) || gemma || cfg.family == "qwen3" {
                    shape(&name, &[cfg.head_dim])?;
                }
            }
        }
        Self::from_shards(dir, cfg, st, opts, interleaved)
    }

    fn from_shards(dir: &Path, mut cfg: HfConfig, st: Shards, opts: LoadOptions, interleaved_rope: bool) -> Result<Self> {
        let pre = PREFIXES
            .iter()
            .find(|p| st.has(&format!("{p}embed_tokens.weight")))
            .copied()
            .with_context(|| "у чекпойнті немає embed_tokens.weight")?;
        let ename = format!("{pre}embed_tokens.weight");
        let et = st.get(&ename)?;
        ensure!(
            et.shape.len() == 2 && et.shape[1] == cfg.hidden,
            "{ename}: форма {:?}, очікувалось [vocab, {}]",
            et.shape,
            cfg.hidden
        );
        cfg.vocab = et.shape[0];
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let (qd, kvd) = (cfg.heads * hd, cfg.kv_heads * hd);
        let quant = opts.quant.resolve(cfg.param_count(), cfg.bitnet);
        if cfg.embed_scale != 1.0 && et.dtype == Dtype::BF16 {
            // transformers множить на √hidden у типі ваг (bf16).
            cfg.embed_scale = half::bf16::from_f32(cfg.embed_scale).to_f32();
        }
        let head_name = HEADS.iter().find(|n| st.has(n)).copied();
        let tied = cfg.tie_embeddings || head_name.is_none();
        let lm_head = st.float_or_quant(head_name.filter(|_| !tied).unwrap_or(&ename), h, cfg.vocab, quant)?;
        let embed = if tied && (et.gguf_quant.is_some() || (quant.is_some() && lm_head.supports_q8())) {
            Embedding::Head
        } else if et.gguf_quant.is_some() {
            Embedding::MappedLinear(st.float_linear(&ename, h, cfg.vocab)?)
        } else {
            match et.dtype {
                Dtype::BF16 => Embedding::Bf16(st.buf(et)),
                Dtype::F16 => Embedding::F16(st.buf(et)),
                Dtype::F32 => Embedding::F32(st.buf(et)),
                d => bail!("ембедінги типу {d:?} не підтримуються"),
            }
        };
        let off = cfg.norm_offset;
        let norm = |name: &str| -> Result<Vec<f32>> {
            Ok(st.f32_vec(name)?.into_iter().map(|v| v + off).collect())
        };
        let opt_norm = |name: String| -> Result<Option<Vec<f32>>> {
            if st.has(&name) {
                norm(&name).map(Some)
            } else {
                Ok(None)
            }
        };

        let mut resolved = opts.scale;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("{pre}layers.{i}");
            let mut lin = |name: &str, in_dim: usize, out_dim: usize| {
                load_linear(
                    &st,
                    &cfg,
                    &format!("{p}.{name}"),
                    in_dim,
                    out_dim,
                    &mut resolved,
                    quant,
                )
            };
            let q = lin("self_attn.q_proj", h, qd)?;
            let k = lin("self_attn.k_proj", h, kvd)?;
            let v = lin("self_attn.v_proj", h, kvd)?;
            let o = lin("self_attn.o_proj", qd, h)?;
            let gate = lin("mlp.gate_proj", h, cfg.intermediate)?;
            let up = lin("mlp.up_proj", h, cfg.intermediate)?;
            let down = lin("mlp.down_proj", cfg.intermediate, h)?;
            let sandwich = st.has(&format!("{p}.pre_feedforward_layernorm.weight"));
            let post_attn = norm(&format!("{p}.post_attention_layernorm.weight"))?;
            let (attn_out_norm, ffn_in_norm, ffn_out_norm) = if sandwich {
                (
                    Some(post_attn),
                    norm(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                    opt_norm(format!("{p}.post_feedforward_layernorm.weight"))?,
                )
            } else {
                (None, post_attn, None)
            };
            layers.push(Layer {
                in_norm: norm(&format!("{p}.input_layernorm.weight"))?,
                attn_out_norm,
                ffn_in_norm,
                ffn_out_norm,
                q_norm: opt_norm(format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: opt_norm(format!("{p}.self_attn.k_norm.weight"))?,
                attn_sub_norm: opt_norm(format!("{p}.self_attn.attn_sub_norm.weight"))?,
                ffn_sub_norm: opt_norm(format!("{p}.mlp.ffn_sub_norm.weight"))?,
                sliding: cfg.layer_sliding.get(i).copied().unwrap_or(false),
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
            });
            if i == 0 && cfg.bitnet {
                tracing::info!("HF-модель: шар 0 завантажено, масштаб тернарних ваг: {resolved:?}");
            }
        }
        let mut inv_freq = rope_inv_freq(hd, cfg.rope_theta, &cfg.rope_scaling);
        if crate::gguf::is_path(dir) && st.has("rope_freqs.weight") {
            let factors = st.f32_vec("rope_freqs.weight")?;
            ensure!(factors.len() == inv_freq.len() && factors.iter().all(|v| v.is_finite() && *v > 0.0),
                "некоректні RoPE factors у GGUF");
            for (freq, factor) in inv_freq.iter_mut().zip(factors) {
                *freq /= factor;
            }
        }
        let inv_freq_local = match cfg.rope_local_theta {
            Some(t) => rope_inv_freq(hd, t, &RopeScaling::None),
            None => inv_freq.clone(),
        };
        Ok(HfModel {
            interleaved_rope,
            norm: norm(&format!("{pre}norm.weight"))?,
            dir: dir.to_path_buf(),
            embed,
            layers,
            lm_head,
            inv_freq,
            inv_freq_local,
            scale_mode: resolved,
            quant,
            kv_precision: KvPrecision::default(),
            prefix_cache: PrefixCache::default(),
            images: Default::default(),
            cfg,
        })
    }

    pub(crate) fn rotate_for_training(&self, head: &mut [f32], pos: usize, inv: &[f32], sign: f32) {
        if self.interleaved_rope {
            for (pair, &freq) in head.chunks_exact_mut(2).zip(inv) {
                let (sin, cos) = (pos as f32 * freq).sin_cos();
                let (a, b) = (pair[0], pair[1]);
                pair[0] = a * cos - b * sin * sign;
                pair[1] = b * cos + a * sin * sign;
            }
        } else {
            rope_half_dir(head, pos, inv, sign);
        }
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

    fn images(&self) -> std::sync::MutexGuard<'_, Images> {
        self.images.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Зір моделі, якщо він є. Файл шукається за кожного звернення, доки не знайдеться,
    /// тож доданий під час роботи сервера підхопиться без перезапуску.
    pub fn vision(&self) -> Option<Arc<crate::vision::Vision>> {
        if self.cfg.family != "gemma3" {
            return None;
        }
        let mut images = self.images();
        if images.vision.is_none() {
            images.vision = crate::vision::Vision::find(&self.dir, self.cfg.hidden).map(Arc::new);
        }
        images.vision.clone()
    }

    /// Токени зображення з файлу `bytes` для промпту. Повторно те саме зображення не обробляється.
    pub fn image_tokens(&self, bytes: &[u8], check: impl Fn(usize, usize) -> Result<()>) -> Result<Vec<u32>> {
        use sha2::Digest;
        let hash: [u8; 32] = sha2::Sha256::digest(bytes).into();
        let mut images = self.images();
        if let Some(at) = images.known.get(&hash).and_then(|id| images.ready.iter().position(|(known, _)| known == id)) {
            let image = images.ready.remove(at);
            let tokens = numbers(image.0, image.1.len());
            images.ready.push(image);
            return Ok(tokens);
        }
        drop(images);
        let vision = self.vision().context("ця модель не бачить зображень")?;
        let rows = vision.encode(&vision.pixels(&crate::vision::open(bytes)?), check)?;
        Ok(self.keep_image(hash, rows))
    }

    pub(crate) fn keep_image(&self, hash: [u8; 32], rows: Vec<Vec<f32>>) -> Vec<u32> {
        let mut images = self.images();
        let next = images.known.len() as u32;
        let id = *images.known.entry(hash).or_insert(next);
        let tokens = numbers(id, rows.len());
        images.ready.push((id, Arc::new(rows)));
        if images.ready.len() > IMAGES_KEPT {
            images.ready.remove(0);
        }
        tokens
    }

    /// Вектори токенів: зображення — вже готові, решта — з таблиці ембедінгів.
    fn embed_tokens(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let Some(id) = tokens.first().copied().and_then(image_of) else {
            return tokens.iter().map(|&t| self.embed_row(t)).collect();
        };
        let rows = self.images().ready.iter().find(|(known, _)| *known == id).map(|(_, rows)| Arc::clone(rows));
        tokens.iter().map(|t| match &rows {
            Some(rows) => rows[((t - IMAGE_BASE) as usize) % IMAGE_TOKENS].clone(),
            // Draft-модель зображення не бачить: для неї це порожнє місце.
            None => self.embed_row(0),
        }).collect()
    }

    pub(crate) fn embed_row(&self, t: u32) -> Vec<f32> {
        let h = self.cfg.hidden;
        let row = (t as usize).min(self.cfg.vocab - 1);
        let r = row * h;
        let mut e: Vec<f32> = match &self.embed {
            Embedding::Bf16(b) => b[r..r + h]
                .iter()
                .map(|&v| half::bf16::from_bits(v).to_f32())
                .collect(),
            Embedding::F16(b) => b[r..r + h]
                .iter()
                .map(|&v| half::f16::from_bits(v).to_f32())
                .collect(),
            Embedding::F32(b) => b[r..r + h].to_vec(),
            Embedding::Head => self.lm_head.row_f32(row),
            Embedding::MappedLinear(lin) => lin.row_f32(row),
        };
        if self.cfg.embed_scale != 1.0 {
            e.iter_mut().for_each(|v| *v *= self.cfg.embed_scale);
        }
        e
    }

    pub fn weight_bytes(&self) -> usize {
        let emb = match &self.embed {
            Embedding::Bf16(b) | Embedding::F16(b) => b.len() * 2,
            Embedding::F32(b) => b.len() * 4,
            Embedding::Head => 0,
            Embedding::MappedLinear(lin) => lin.bytes(),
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
        let shared_mmap_head = self.cfg.tie_embeddings && !matches!(self.embed, Embedding::Head) && self.quant.is_none();
        emb + layers + if shared_mmap_head { 0 } else { self.lm_head.bytes() }
    }

    pub fn total_params(&self) -> usize {
        self.cfg.param_count()
    }

    /// Логіти виходу з нормованого прихованого стану (з softcap, якщо є).
    pub(crate) fn head(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut out = if self.lm_head.supports_q8() {
            self.lm_head.forward_batch_q8(xs)
        } else {
            self.lm_head.forward_batch(xs)
        };
        if let Some(c) = self.cfg.final_softcap {
            for l in &mut out {
                l.iter_mut().for_each(|v| *v = c * (*v / c).tanh());
            }
        }
        out
    }

    pub(crate) fn inv_freq_for(&self, l: &Layer) -> &[f32] {
        if l.sliding {
            &self.inv_freq_local
        } else {
            &self.inv_freq
        }
    }

    /// Подає весь промпт `ids` у стан: спільний із уже поданими токенами початок береться
    /// з кешу стану (або з [`PrefixCache`] для нового чату), решта — prefill. Повертає логіти
    /// після останнього токена і скільки токенів узято з кешу.
    pub fn prefill(
        &self,
        st: &mut HfState,
        ids: &[u32],
        lora: Option<&HfLora>,
    ) -> (Vec<f32>, usize) {
        self.prefill_checked(st, ids, lora, |_, _| Ok(())).expect("infallible prefill")
    }

    pub(crate) fn prefill_checked(
        &self,
        st: &mut HfState,
        ids: &[u32],
        lora: Option<&HfLora>,
        // Скільки токенів контексту вже прочитано і скільки їх усього.
        check: impl Fn(usize, usize) -> Result<()>,
    ) -> Result<(Vec<f32>, usize)> {
        assert!(!ids.is_empty());
        let mut lcp = common_prefix(&st.tokens, ids).min(ids.len() - 1);
        let fresh = lcp == 0;
        if lora.is_none() && lcp < PrefixCache::MIN_TOKENS {
            if let Some(c) = self.prefix_cache.lookup(ids) {
                let n = c.pos().min(ids.len() - 1);
                if n > lcp {
                    *st = c;
                    lcp = n;
                }
            }
        }
        st.truncate(lcp);
        let mut chunks: Vec<&[u32]> = batches(&ids[lcp..]).collect();
        let last = chunks.pop().expect("останній токен подається завжди");
        for chunk in chunks {
            check(st.pos(), ids.len())?;
            self.forward_chunk(st, chunk, lora, 0);
        }
        check(st.pos(), ids.len())?;
        let logits = self.forward_chunk(st, last, lora, 1).pop().unwrap();
        check(ids.len(), ids.len())?;
        if lora.is_none() && fresh {
            self.prefix_cache.learn(st, ids);
        }
        Ok((logits, lcp))
    }

    /// Подає токени в модель (prefill шматками) і повертає логіти після останнього.
    pub fn feed(&self, st: &mut HfState, tokens: &[u32]) -> Vec<f32> {
        self.feed_lora(st, tokens, None)
    }

    /// Як [`HfModel::feed`], але з LoRA-адаптером користувача (не вливається у ваги).
    pub fn feed_lora(&self, st: &mut HfState, tokens: &[u32], lora: Option<&HfLora>) -> Vec<f32> {
        // Логіти потрібні лише після останнього токена.
        let mut chunks: Vec<&[u32]> = batches(tokens).collect();
        let Some(last) = chunks.pop() else { return Vec::new() };
        for chunk in chunks {
            self.forward_chunk(st, chunk, lora, 0);
        }
        self.forward_chunk(st, last, lora, 1).pop().unwrap()
    }

    pub(crate) fn advance(&self, st: &mut HfState, tokens: &[u32], lora: Option<&HfLora>) {
        for chunk in batches(tokens) {
            self.forward_chunk(st, chunk, lora, 0);
        }
    }

    /// Як [`HfModel::feed_lora`], але логіти після кожного з токенів (перевірка чернетки
    /// в speculative decoding: ваги читаються один раз на всі токени).
    pub fn feed_all(
        &self,
        st: &mut HfState,
        tokens: &[u32],
        lora: Option<&HfLora>,
    ) -> Vec<Vec<f32>> {
        tokens
            .chunks(32)
            .flat_map(|c| self.forward_chunk(st, c, lora, c.len()))
            .collect()
    }

    fn forward_chunk(
        &self,
        st: &mut HfState,
        tokens: &[u32],
        lora: Option<&HfLora>,
        logits_count: usize,
    ) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
        let group = nh / nkv;
        let start = st.pos();
        let t_n = tokens.len();
        let mut xs = self.embed_tokens(tokens);
        let picture = image_of(tokens[0]).is_some();
        let scale = c.query_scale;
        let rotate = if self.interleaved_rope { rope_interleaved } else { rope_cached };
        let angles = rope_table(start, t_n, &self.inv_freq);
        let local_angles = (self.inv_freq_local != self.inv_freq)
            .then(|| rope_table(start, t_n, &self.inv_freq_local));
        for (li, l) in self.layers.iter().enumerate() {
            let hs: Vec<Vec<f32>> = xs.iter().map(|x| rms_norm(x, &l.in_norm, c.eps)).collect();
            let mut qkv = HfLinear::forward_many(&[&l.q, &l.k, &l.v], &hs).into_iter();
            let (mut q, mut k, mut v) = (
                qkv.next().unwrap(),
                qkv.next().unwrap(),
                qkv.next().unwrap(),
            );
            if let Some(lo) = lora {
                lo.apply(li, LoraProj::Q, &hs, &mut q);
                lo.apply(li, LoraProj::V, &hs, &mut v);
            }
            let table = if l.sliding { local_angles.as_ref().unwrap_or(&angles) } else { &angles };
            let half = hd / 2;
            for t in 0..t_n {
                let rotation = &table[t * half..(t + 1) * half];
                for hq in q[t].chunks_mut(hd) {
                    if let Some(w) = &l.q_norm {
                        let n = rms_norm(hq, w, c.eps);
                        hq.copy_from_slice(&n);
                    }
                    rotate(hq, rotation);
                }
                for hk in k[t].chunks_mut(hd) {
                    if let Some(w) = &l.k_norm {
                        let n = rms_norm(hk, w, c.eps);
                        hk.copy_from_slice(&n);
                    }
                    rotate(hk, rotation);
                }
                st.k[li].push(&k[t]);
                st.v[li].push(&v[t]);
            }
            let (kc, vc) = (&st.k[li], &st.v[li]);
            let window = if l.sliding { c.sliding_window } else { None };
            let softcap = c.attn_softcap;
            // Увага: кожна пара (токен, голова K/V) незалежна → паралельно. Голови запитів
            // однієї групи (GQA) читають рядок кешу один раз (f16/int8 → f32).
            // Довгий контекст ділиться на шматки по ATT_BLOCK позицій (як flash-decoding):
            // кожен шматок рахується окремо, потім часткові softmax зводяться разом. Так навіть
            // для одного токена генерації роботи вистачає всім ядрам.
            let spans: Vec<(usize, usize, usize)> = (0..t_n * nkv)
                .flat_map(|idx| {
                    let t = idx / nkv;
                    let seen = start + t + 1;
                    let j0 = window.map_or(0, |w| seen.saturating_sub(w));
                    // Маска каузальна, але токени одного зображення бачать його цілком.
                    let n = if picture { start + t_n } else { seen };
                    (j0..n)
                        .step_by(ATT_BLOCK)
                        .map(move |b| (idx, b, (b + ATT_BLOCK).min(n)))
                })
                .collect();
            let attend = |(idx, b, e): (usize, usize, usize)| {
                let (t, kvh) = (idx / nkv, idx % nkv);
                let qs = &q[t][kvh * group * hd..(kvh + 1) * group * hd];
                let part = ATTENTION_SCRATCH.with_borrow_mut(|scratch| {
                    attend_span(qs, kc, vc, kvh * hd, hd, b..e, scale, softcap, scratch)
                });
                (idx, part)
            };
            let parts: Vec<_> = if spans.len() <= 2 {
                spans.into_iter().map(attend).collect()
            } else {
                spans.into_par_iter().map(attend).collect()
            };
            let mut groups: Vec<Option<AttnPart>> = (0..t_n * nkv).map(|_| None).collect();
            for (idx, p) in parts {
                groups[idx] = Some(match groups[idx].take() {
                    None => p,
                    Some(a) => a.merge(p),
                });
            }
            let groups: Vec<Vec<f32>> = groups.into_iter().map(|p| p.unwrap().finish(hd)).collect();
            // Голови запитів ідуть підряд: голова h належить групі h / group.
            let heads: Vec<Vec<f32>> = groups.chunks(nkv).map(|g| g.concat()).collect();
            let mut att: Vec<Vec<f32>> = heads;
            if let Some(w) = &l.attn_sub_norm {
                att = att.iter().map(|a| rms_norm(a, w, c.eps)).collect();
            }
            let mut o = l.o.forward(&att);
            if let Some(w) = &l.attn_out_norm {
                o = o.iter().map(|a| rms_norm(a, w, c.eps)).collect();
            }
            for (x, o) in xs.iter_mut().zip(o) {
                for (a, b) in x.iter_mut().zip(o) {
                    *a += b;
                }
            }
            let hs: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| rms_norm(x, &l.ffn_in_norm, c.eps))
                .collect();
            let mut gu = HfLinear::forward_many(&[&l.gate, &l.up], &hs).into_iter();
            let (g, u) = (gu.next().unwrap(), gu.next().unwrap());
            let mut mid = g;
            if t_n > 1 {
                mid.par_iter_mut().zip(&u).for_each(|(g, u)| gate(&c.act, g, u));
            } else {
                gate(&c.act, &mut mid[0], &u[0]);
            }
            if let Some(w) = &l.ffn_sub_norm {
                mid = mid.iter().map(|m| rms_norm(m, w, c.eps)).collect();
            }
            let mut d = l.down.forward(&mid);
            if let Some(w) = &l.ffn_out_norm {
                d = d.iter().map(|a| rms_norm(a, w, c.eps)).collect();
            }
            for (x, d) in xs.iter_mut().zip(d) {
                for (a, b) in x.iter_mut().zip(d) {
                    *a += b;
                }
            }
        }
        st.tokens.extend_from_slice(tokens);
        if logits_count == 0 {
            return Vec::new();
        }
        let outs: Vec<Vec<f32>> = xs[xs.len() - logits_count..].iter()
            .map(|x| rms_norm(x, &self.norm, c.eps)).collect();
        self.head(&outs)
    }

    /// Логіти для кожної позиції (лише для тестів і перевірки паритету).
    pub fn logits_all(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = self.new_state();
        tokens
            .iter()
            .map(|&t| {
                self.forward_chunk(&mut st, &[t], None, 1)
                    .pop()
                    .unwrap()
            })
            .collect()
    }
}

/// Завантажує лінійний шар: упакований тернарний (uint8), дійсний з тернаризацією на льоту
/// (BitNet із master-вагами), дійсний квантизований до int8/int4 або як у файлі.
fn load_linear(
    st: &Shards,
    cfg: &HfConfig,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    mode: &mut ScaleMode,
    quant: Option<Precision>,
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
        st.float_or_quant(&wname, in_dim, out_dim, quant)?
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
        if crate::gguf::is_path(dir) {
            return Self::from_gguf(dir, cfg, &crate::gguf::Gguf::open(dir)?);
        }
        Self::load_from_file(&dir.join("tokenizer.json"), dir, cfg)
    }

    pub(crate) fn from_gguf(path: &Path, cfg: &HfConfig, gguf: &crate::gguf::Gguf) -> Result<Self> {
        let meta = &gguf.metadata;
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let companion = path.with_extension("tokenizer.json");
        let from_file = |file: &Path| -> Result<Self> {
            let side = Self::load_from_file(file, dir, cfg)?;
            if let Some(pieces) = meta.get("tokenizer.ggml.tokens").and_then(Value::as_array) {
                let types = meta.get("tokenizer.ggml.token_type").and_then(Value::as_array);
                ensure!(pieces.iter().enumerate().all(|(i, tok)| {
                    let (side, tok) = (side.tok.id_to_token(i as u32), tok.as_str());
                    match types.and_then(|a| a.get(i)).and_then(Value::as_u64) {
                        Some(5) => true,
                        // Пробіли в user-defined токенах GGUF записано і як « », і як «▁».
                        Some(4) => side.map(|s| s.replace('▁', " ")) == tok.map(|s| s.replace('▁', " ")),
                        _ => side.as_deref() == tok,
                    }
                }), "{} не відповідає словнику моделі GGUF", file.display());
            }
            Ok(side)
        };
        // Файл з назвою моделі важливіший за вбудований словник: у GGUF немає порядку злиття BPE,
        // тож для моделей зі зміненим словником (Lapa) він відновлюється лише приблизно.
        let mut tok = if companion.is_file() {
            from_file(&companion)?
        } else {
            match crate::gguf::tokenizer(meta) {
                Ok(tok) => Self::with_stop(tok, None, String::new(), String::new(), cfg),
                Err(error) if dir.join("tokenizer.json").is_file() => from_file(&dir.join("tokenizer.json"))
                    .with_context(|| format!("вбудований токенізатор: {error:#}"))?,
                Err(error) => return Err(error).context("додайте сумісний tokenizer.json поруч з GGUF"),
            }
        };
        ensure!(tok.tok.get_vocab_size(true) <= cfg.vocab, "словник GGUF більший за матрицю ембедінгів");
        if let Some(template) = meta.get("tokenizer.chat_template").and_then(Value::as_str).filter(|t| !t.is_empty()) {
            tok.template = Some(template.to_owned());
        }
        if tok.template.is_some() || meta.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(cfg.family == "llama" || cfg.family == "mistral") {
            tok.bos_token = cfg.bos.and_then(|id| tok.tok.id_to_token(id)).unwrap_or(tok.bos_token);
        } else {
            tok.bos_token.clear();
        }
        tok.eos_token = cfg.eos.first().and_then(|&id| tok.tok.id_to_token(id)).unwrap_or(tok.eos_token);
        Ok(tok)
    }

    fn load_from_file(file: &Path, dir: &Path, cfg: &HfConfig) -> Result<Self> {
        let tok = tokenizers::Tokenizer::from_file(file)
            .map_err(|e| anyhow::anyhow!("{}: {e}", file.display()))?;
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
        Ok(Self::with_stop(tok, template, bos_token, eos_token, cfg))
    }

    fn with_stop(tok: tokenizers::Tokenizer, template: Option<String>, bos_token: String, eos_token: String, cfg: &HfConfig) -> Self {
        let mut stop = cfg.eos.clone();
        for name in [
            eos_token.as_str(),
            "<|eot_id|>",
            "<|end_of_text|>",
            "<|endoftext|>",
            "<|im_end|>",
            "<end_of_turn>",
            "</s>",
        ] {
            if let Some(id) = tok.token_to_id(name) {
                if !name.is_empty() && !stop.contains(&id) {
                    stop.push(id);
                }
            }
        }
        HfTokenizer { tok, template, bos_token, eos_token, stop }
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
    /// Штраф за повтор токенів з останніх 64, один раз на токен (1.0 — вимкнено).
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
        let recent = &recent[recent.len().saturating_sub(64)..];
        for (i, &t) in recent.iter().enumerate() {
            // Один раз на токен, як у transformers: інакше штраф росте з кожною появою, і модель
            // пропускає часті знаки коду (дужки, крапки, відступи).
            if recent[..i].contains(&t) {
                continue;
            }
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
    fn vectorized_gate_matches_scalar_activation() {
        for name in ["gelu_pytorch_tanh", "silu", "gelu", "relu", "relu2"] {
            let x: Vec<f32> = (-3000..=3000).map(|i| i as f32 * 0.01).collect();
            let u: Vec<f32> = x.iter().map(|v| 1.0 - v * 0.1).collect();
            let mut got = x.clone();
            gate(name, &mut got, &u);
            for ((x, u), got) in x.iter().zip(&u).zip(got) {
                let want = act(name, *x) * u;
                assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "{name}({x}): {got} замість {want}");
            }
        }
    }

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
    fn cached_rope_matches_direct_rotation_for_each_position() {
        let inv = [1.0, 0.03125, 0.0001];
        let table = rope_table(4040, 2, &inv);
        for i in 0..2 {
            let mut direct = [0.125, -2.0, 1.0, 2.0, 3.0, -1.0];
            let mut cached = direct;
            rope_half(&mut direct, 4040 + i, &inv);
            rope_cached(&mut cached, &table[i * inv.len()..]);
            assert_eq!(cached, direct);
        }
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
    fn shared_q8_activations_match_individual_projections_with_bias() {
        use crate::quant::Precision;

        let mut rng = Rng::new(13);
        let make = |rng: &mut Rng, out, precision| HfLinear {
            lin: Linear::new(64, out, rng).quantized(precision),
            bias: Some(vec![0.25; out]),
            pre_norm: None,
            act_quant: false,
        };
        let q = make(&mut rng, 32, Precision::Int8);
        let k = make(&mut rng, 16, Precision::Int4);
        let v = make(&mut rng, 16, Precision::F32);
        let xs = vec![vec![1.0; 64], (0..64).map(|i| i as f32 / 64.0).collect()];
        assert_eq!(HfLinear::forward_many(&[&q, &k, &v], &xs), vec![q.forward(&xs), k.forward(&xs), v.forward(&xs)]);
    }

    #[test]
    fn repetition_penalty_does_not_grow_with_repeats() {
        let s = Sampling { temperature: 0.0, repetition_penalty: 1.1, ..Default::default() };
        let mut rng = Rng::new(1);
        for repeats in [1, 5, 64, 100] {
            let mut l = vec![22.0, 15.0, -2.0];
            let recent = [vec![2], vec![0; repeats]].concat();
            assert_eq!(sample(&mut l, &recent, &s, &mut rng), 0);
            assert!((l[0] - 20.0).abs() < 1e-4, "{repeats}: {}", l[0]);
        }
        // Токен за межами вікна з 64 штрафу не має.
        let mut l = vec![22.0, 21.0];
        sample(&mut l, &[vec![0], vec![1; 64]].concat(), &s, &mut rng);
        assert_eq!(l[0], 22.0);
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
