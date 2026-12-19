//! Завантаження навчених ваг (safetensors з `kerno-train`) у серверну модель.
//!
//! Тека чекпойнта:
//!   config.json        — [`Config`]
//!   model.safetensors  — ваги (f32, f16 або bf16) з іменами, як у `train::model`
//!   tokenizer.json     — BPE-токенізатор (необов'язково, інакше байтовий)

use std::path::Path;

use anyhow::{bail, Context, Result};
use safetensors::{Dtype, SafeTensors};

use crate::model::{Config, Mixer, Model};
use crate::quant::Linear;

pub const CONFIG_FILE: &str = "config.json";
pub const WEIGHTS_FILE: &str = "model.safetensors";
pub const TOKENIZER_FILE: &str = "tokenizer.json";

struct Reader<'a>(SafeTensors<'a>);

impl Reader<'_> {
    fn vec(&self, name: &str, numel: usize) -> Result<Vec<f32>> {
        let t = self.0.tensor(name).with_context(|| format!("у чекпойнті немає тензора {name}"))?;
        let data = t.data();
        let v: Vec<f32> = match t.dtype() {
            Dtype::F32 => data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            Dtype::F16 => data.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            Dtype::BF16 => data.chunks_exact(2).map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
            d => bail!("{name}: непідтримуваний тип {d:?}"),
        };
        if v.len() != numel {
            bail!("{name}: очікувалось {numel} значень, у файлі {} (shape {:?})", v.len(), t.shape());
        }
        Ok(v)
    }

    /// Лінійний шар: у safetensors вага має форму [out, in], як і в нас.
    fn linear(&self, name: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
        Ok(Linear::from_weights(in_dim, out_dim, self.vec(&format!("{name}.weight"), in_dim * out_dim)?))
    }
}

pub fn load_config(dir: &Path) -> Result<Config> {
    let p = dir.join(CONFIG_FILE);
    let s = std::fs::read_to_string(&p).with_context(|| format!("не вдалося прочитати {}", p.display()))?;
    Ok(serde_json::from_str(&s)?)
}

pub fn load_model(dir: &Path) -> Result<Model> {
    let cfg = load_config(dir)?;
    let p = dir.join(WEIGHTS_FILE);
    let bytes = std::fs::read(&p).with_context(|| format!("не вдалося прочитати {}", p.display()))?;
    let r = Reader(SafeTensors::deserialize(&bytes)?);
    load_from(&r, cfg)
}

fn load_from(r: &Reader, cfg: Config) -> Result<Model> {
    let mut m = Model::new(cfg.clone(), 0);
    let d = cfg.d_model;
    m.embed = r.vec("embed.weight", cfg.vocab * d)?;
    m.final_norm = r.vec("final_norm", d)?;
    m.lm_head = r.linear("lm_head", d, cfg.vocab)?;
    m.mem_proj = r.linear("mem_proj", cfg.mem_dim, d)?;
    for (i, b) in m.blocks.iter_mut().enumerate() {
        let p = format!("blocks.{i}");
        b.norm1 = r.vec(&format!("{p}.norm1"), d)?;
        b.norm2 = r.vec(&format!("{p}.norm2"), d)?;
        match &mut b.mixer {
            Mixer::Ssm(s) => {
                let (di, ds) = (s.d_inner, s.d_state);
                let q = format!("{p}.ssm");
                s.in_proj = r.linear(&format!("{q}.in_proj"), d, 2 * di)?;
                s.conv_w = r.vec(&format!("{q}.conv_w"), di * crate::ssm::CONV_K)?;
                s.dt_proj = r.linear(&format!("{q}.dt_proj"), di, di)?;
                s.dt_bias = r.vec(&format!("{q}.dt_bias"), di)?;
                s.b_proj = r.linear(&format!("{q}.b_proj"), di, ds)?;
                s.c_proj = r.linear(&format!("{q}.c_proj"), di, ds)?;
                s.a_log = r.vec(&format!("{q}.a_log"), di * ds)?;
                s.d_skip = r.vec(&format!("{q}.d_skip"), di)?;
                s.out_proj = r.linear(&format!("{q}.out_proj"), di, d)?;
                s.refresh();
            }
            Mixer::Attn(a) => {
                let q = format!("{p}.attn");
                let (nh, nkv, hd) = (a.n_heads, a.n_kv_heads, a.head_dim);
                a.wq = r.linear(&format!("{q}.wq"), d, nh * hd)?;
                a.wk = r.linear(&format!("{q}.wk"), d, nkv * hd)?;
                a.wv = r.linear(&format!("{q}.wv"), d, nkv * hd)?;
                a.wo = r.linear(&format!("{q}.wo"), nh * hd, d)?;
            }
        }
        if let Some((norm, ca)) = &mut b.cross {
            let q = format!("{p}.cross");
            *norm = r.vec(&format!("{q}.norm"), d)?;
            ca.wq = r.linear(&format!("{q}.wq"), d, d)?;
            ca.wk = r.linear(&format!("{q}.wk"), d, d)?;
            ca.wv = r.linear(&format!("{q}.wv"), d, d)?;
            ca.wo = r.linear(&format!("{q}.wo"), d, d)?;
            ca.gate = r.vec(&format!("{q}.gate"), 1)?[0];
        }
        let q = format!("{p}.moe");
        b.moe.router = r.linear(&format!("{q}.router"), d, cfg.n_experts)?;
        let ff = cfg.d_ff;
        let load_expert = |e: &mut crate::moe::Expert, name: String| -> Result<()> {
            e.w_gate = r.linear(&format!("{name}.w_gate"), d, ff)?;
            e.w_up = r.linear(&format!("{name}.w_up"), d, ff)?;
            e.w_down = r.linear(&format!("{name}.w_down"), ff, d)?;
            Ok(())
        };
        load_expert(&mut b.moe.shared, format!("{q}.shared"))?;
        for (j, e) in b.moe.experts.iter_mut().enumerate() {
            load_expert(e, format!("{q}.experts.{j}"))?;
        }
    }
    Ok(m)
}
