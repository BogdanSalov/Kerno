//! Завантаження й збереження ваг у safetensors через mmap.
//!
//! Тека чекпойнта:
//!   config.json        — [`Config`]
//!   model.safetensors  — ваги з іменами, як у `train::model`
//!   tokenizer.json     — BPE-токенізатор (необов'язково, інакше байтовий)
//!
//! Файл відображається в пам'ять (mmap): float-ваги (f32/bf16/f16) і вже квантизовані
//! (int8/int4/ternary з `kerno-tools quantize`) використовуються прямо з файлу без копіювання,
//! тож навіть модель на кілька ГБ відкривається за мілісекунди, а ОС підвантажує сторінки
//! за потреби. Якщо потрібна інша точність, шари квантизуються по одному під час завантаження.
//!
//! Формати лінійного шару `<name>` у файлі:
//!   `<name>.weight`                         — F32 / BF16 / F16 / F64, форма [out, in]
//!   `<name>.q8` (I8) + `<name>.q8_scale`    — int8, масштаб на рядок
//!   `<name>.q4` (U8) + `<name>.q4_scale`    — int4 (Q4_0), масштаб на групу з 32
//!   `<name>.t2` (U8) + `<name>.t2_scale`    — тернарні 2-бітні, масштаб на рядок

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use crate::buf::Buf;
use crate::model::{layer_precision, Config, Mixer, Model};
use crate::quant::{Linear, Precision, Weights};

pub const CONFIG_FILE: &str = "config.json";
pub const WEIGHTS_FILE: &str = "model.safetensors";
pub const TOKENIZER_FILE: &str = "tokenizer.json";

struct Reader<'a> {
    map: &'a Arc<Mmap>,
    st: SafeTensors<'a>,
}

impl Reader<'_> {
    fn has(&self, name: &str) -> bool {
        self.st.tensor(name).is_ok()
    }

    fn buf<T: bytemuck::Pod>(&self, name: &str, dtype: Dtype) -> Result<Buf<T>> {
        let t = self
            .st
            .tensor(name)
            .with_context(|| format!("у чекпойнті немає тензора {name}"))?;
        if t.dtype() != dtype {
            bail!("{name}: очікувався тип {dtype:?}, у файлі {:?}", t.dtype());
        }
        let off = t.data().as_ptr() as usize - self.map.as_ptr() as usize;
        Ok(Buf::from_mmap(self.map, off, t.data().len()))
    }

    /// Малі тензори (норми, параметри SSM) — копією у f32.
    fn vec(&self, name: &str, numel: usize) -> Result<Vec<f32>> {
        let t = self
            .st
            .tensor(name)
            .with_context(|| format!("у чекпойнті немає тензора {name}"))?;
        let data = t.data();
        let v: Vec<f32> = match t.dtype() {
            Dtype::F32 => data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            Dtype::F16 => data
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            Dtype::BF16 => data
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            Dtype::F64 => data
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32)
                .collect(),
            d => bail!("{name}: непідтримуваний тип {d:?}"),
        };
        if v.len() != numel {
            bail!(
                "{name}: очікувалось {numel} значень, у файлі {} (shape {:?})",
                v.len(),
                t.shape()
            );
        }
        Ok(v)
    }

    fn linear(&self, name: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
        let w = if self.has(&format!("{name}.q4")) {
            Weights::Int4 {
                q: self.buf(&format!("{name}.q4"), Dtype::U8)?,
                scale: self.buf(&format!("{name}.q4_scale"), Dtype::F32)?,
            }
        } else if self.has(&format!("{name}.q8")) {
            Weights::Int8 {
                q: self.buf(&format!("{name}.q8"), Dtype::I8)?,
                scale: self.buf(&format!("{name}.q8_scale"), Dtype::F32)?,
            }
        } else if self.has(&format!("{name}.t2")) {
            Weights::Ternary {
                q: self.buf(&format!("{name}.t2"), Dtype::U8)?,
                scale: self.buf(&format!("{name}.t2_scale"), Dtype::F32)?,
            }
        } else {
            let wn = format!("{name}.weight");
            let t = self
                .st
                .tensor(&wn)
                .with_context(|| format!("у чекпойнті немає шару {name}"))?;
            match t.dtype() {
                Dtype::F32 => Weights::F32(self.buf(&wn, Dtype::F32)?),
                Dtype::BF16 => Weights::Bf16(self.buf(&wn, Dtype::BF16)?),
                Dtype::F16 => Weights::F16(self.buf(&wn, Dtype::F16)?),
                Dtype::F64 => Weights::F64(self.buf(&wn, Dtype::F64)?),
                d => bail!("{wn}: непідтримуваний тип {d:?}"),
            }
        };
        Linear::from_raw(in_dim, out_dim, w).with_context(|| name.to_string())
    }
}

pub fn load_config(dir: &Path) -> Result<Config> {
    let p = dir.join(CONFIG_FILE);
    let s = std::fs::read_to_string(&p)
        .with_context(|| format!("не вдалося прочитати {}", p.display()))?;
    Ok(serde_json::from_str(&s)?)
}

/// Завантажує модель як є (float-ваги прямо з mmap).
pub fn load_model(dir: &Path) -> Result<Model> {
    load_model_with(dir, None)
}

/// Завантажує модель; якщо задано `bulk`, кожен шар одразу приводиться до точності
/// за політикою [`layer_precision`], тож у RAM ніколи не лежить уся модель у f32.
pub fn load_model_with(dir: &Path, bulk: Option<Precision>) -> Result<Model> {
    let cfg = load_config(dir)?;
    let p = dir.join(WEIGHTS_FILE);
    let file = File::open(&p).with_context(|| format!("не вдалося відкрити {}", p.display()))?;
    // SAFETY: файл не повинен змінюватися, поки модель завантажена.
    let map = Arc::new(unsafe { Mmap::map(&file)? });
    let st = SafeTensors::deserialize(&map[..])?;
    let r = Reader { map: &map, st };

    let mut m = Model::skeleton(cfg.clone());
    let d = cfg.d_model;
    m.embed = match r.st.tensor("embed.weight")?.dtype() {
        Dtype::F32 => r.buf("embed.weight", Dtype::F32)?,
        _ => r.vec("embed.weight", cfg.vocab * d)?.into(),
    };
    anyhow::ensure!(
        m.embed.len() == cfg.vocab * d,
        "embed.weight: неправильний розмір"
    );
    m.final_norm = r.vec("final_norm", d)?;
    for (name, kind) in m.linear_names() {
        let l = m.linear_mut(&name).expect("ім'я з linear_names");
        let (in_dim, out_dim) = (l.in_dim, l.out_dim);
        let mut loaded = r.linear(&name, in_dim, out_dim)?;
        if let Some(b) = bulk {
            let target = layer_precision(kind, b);
            if loaded.precision() != target {
                loaded = loaded.quantized(target);
            }
        }
        *m.linear_mut(&name).unwrap() = loaded;
    }
    for (i, b) in m.blocks.iter_mut().enumerate() {
        let p = format!("blocks.{i}");
        b.norm1 = r.vec(&format!("{p}.norm1"), d)?;
        b.norm2 = r.vec(&format!("{p}.norm2"), d)?;
        if let Mixer::Ssm(s) = &mut b.mixer {
            let (di, ds) = (s.d_inner, s.d_state);
            let q = format!("{p}.ssm");
            s.conv_w = r.vec(&format!("{q}.conv_w"), di * crate::ssm::CONV_K)?;
            s.dt_bias = r.vec(&format!("{q}.dt_bias"), di)?;
            s.a_log = r.vec(&format!("{q}.a_log"), di * ds)?;
            s.d_skip = r.vec(&format!("{q}.d_skip"), di)?;
            s.refresh();
        }
        if let Some((norm, ca)) = &mut b.cross {
            *norm = r.vec(&format!("{p}.cross.norm"), d)?;
            ca.gate = r.vec(&format!("{p}.cross.gate"), 1)?[0];
        }
    }
    Ok(m)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

/// Зберігає модель (у її поточній точності) і config.json у теку.
pub fn save_model(m: &Model, dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let d = m.cfg.d_model;
    tensors.push((
        "embed.weight".into(),
        Dtype::F32,
        vec![m.cfg.vocab, d],
        f32_bytes(&m.embed),
    ));
    tensors.push((
        "final_norm".into(),
        Dtype::F32,
        vec![d],
        f32_bytes(&m.final_norm),
    ));
    for (i, b) in m.blocks.iter().enumerate() {
        let p = format!("blocks.{i}");
        tensors.push((
            format!("{p}.norm1"),
            Dtype::F32,
            vec![d],
            f32_bytes(&b.norm1),
        ));
        tensors.push((
            format!("{p}.norm2"),
            Dtype::F32,
            vec![d],
            f32_bytes(&b.norm2),
        ));
        if let Mixer::Ssm(s) = &b.mixer {
            let q = format!("{p}.ssm");
            tensors.push((
                format!("{q}.conv_w"),
                Dtype::F32,
                vec![s.d_inner, crate::ssm::CONV_K],
                f32_bytes(&s.conv_w),
            ));
            tensors.push((
                format!("{q}.dt_bias"),
                Dtype::F32,
                vec![s.d_inner],
                f32_bytes(&s.dt_bias),
            ));
            tensors.push((
                format!("{q}.a_log"),
                Dtype::F32,
                vec![s.d_inner, s.d_state],
                f32_bytes(&s.a_log),
            ));
            tensors.push((
                format!("{q}.d_skip"),
                Dtype::F32,
                vec![s.d_inner],
                f32_bytes(&s.d_skip),
            ));
        }
        if let Some((norm, ca)) = &b.cross {
            tensors.push((
                format!("{p}.cross.norm"),
                Dtype::F32,
                vec![d],
                f32_bytes(norm),
            ));
            tensors.push((
                format!("{p}.cross.gate"),
                Dtype::F32,
                vec![1],
                f32_bytes(&[ca.gate]),
            ));
        }
    }
    for (name, _) in m.linear_names() {
        let l = m.linear(&name).unwrap();
        let (o, i) = (l.out_dim, l.in_dim);
        match &l.weights {
            Weights::Gguf { .. } => anyhow::bail!("GGUF weights cannot be saved as a Kerno checkpoint"),
            Weights::F64(w) => tensors.push((
                format!("{name}.weight"),
                Dtype::F64,
                vec![o, i],
                bytemuck::cast_slice(&w[..]).to_vec(),
            )),
            Weights::F32(w) => tensors.push((
                format!("{name}.weight"),
                Dtype::F32,
                vec![o, i],
                f32_bytes(w),
            )),
            Weights::Bf16(w) => tensors.push((
                format!("{name}.weight"),
                Dtype::BF16,
                vec![o, i],
                bytemuck::cast_slice(&w[..]).to_vec(),
            )),
            Weights::F16(w) => tensors.push((
                format!("{name}.weight"),
                Dtype::F16,
                vec![o, i],
                bytemuck::cast_slice(&w[..]).to_vec(),
            )),
            Weights::Int8 { q, scale } => {
                tensors.push((
                    format!("{name}.q8"),
                    Dtype::I8,
                    vec![o, i],
                    bytemuck::cast_slice(&q[..]).to_vec(),
                ));
                tensors.push((
                    format!("{name}.q8_scale"),
                    Dtype::F32,
                    vec![scale.len()],
                    f32_bytes(scale),
                ));
            }
            Weights::Int4 { q, scale } => {
                tensors.push((format!("{name}.q4"), Dtype::U8, vec![q.len()], q.to_vec()));
                tensors.push((
                    format!("{name}.q4_scale"),
                    Dtype::F32,
                    vec![scale.len()],
                    f32_bytes(scale),
                ));
            }
            Weights::Ternary { q, scale } => {
                tensors.push((format!("{name}.t2"), Dtype::U8, vec![q.len()], q.to_vec()));
                tensors.push((
                    format!("{name}.t2_scale"),
                    Dtype::F32,
                    vec![scale.len()],
                    f32_bytes(scale),
                ));
            }
        }
    }
    let views: Vec<(String, TensorView)> = tensors
        .iter()
        .map(|(n, dt, sh, b)| Ok((n.clone(), TensorView::new(*dt, sh.clone(), b)?)))
        .collect::<Result<_>>()?;
    let tmp = dir.join("model.safetensors.tmp");
    safetensors::serialize_to_file(views, None, &tmp)?;
    std::fs::rename(&tmp, dir.join(WEIGHTS_FILE))?;
    std::fs::write(dir.join(CONFIG_FILE), serde_json::to_string_pretty(&m.cfg)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::argmax;

    #[test]
    fn save_load_roundtrip_all_precisions() {
        let base = Model::new(Config::preset("tiny", 300, 64).unwrap(), 3);
        for p in [
            Precision::F32,
            Precision::Bf16,
            Precision::Int8,
            Precision::Int4,
            Precision::Ternary,
        ] {
            let q = base.quantized(p);
            let dir = std::env::temp_dir().join(format!("kerno-ckpt-{}-{p:?}", std::process::id()));
            save_model(&q, &dir).unwrap();
            let l = load_model(&dir).unwrap();
            assert!(
                l.linears().iter().any(|(_, x)| x.is_mapped()),
                "{p:?}: ваги мають читатися з mmap"
            );
            let (mut s1, mut s2) = (q.new_state(), l.new_state());
            let mut st = q.new_stats();
            for t in [1u32, 5, 9, 200] {
                let a = q.step(&mut s1, t, false, &mut st).logits;
                let b = l.step(&mut s2, t, false, &mut st).logits;
                assert_eq!(argmax(&a), argmax(&b));
                assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5), "{p:?}");
            }
            std::fs::remove_dir_all(&dir).ok();
        }
    }
}
