//! Гібридне ядро: стек шарів SSM з кількома шарами уваги, MoE у кожному FFN,
//! cross-attention на memory tokens і early exit.

use serde::{Deserialize, Serialize};

use crate::attention::{AttnLayer, CrossAttn, KvCache};
use crate::moe::MoE;
use crate::quant::{Linear, Precision};
use crate::ssm::{SsmLayer, SsmState, CONV_K};
use crate::tensor::{add_inplace, rms_norm, softmax, Rng};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub name: String,
    pub vocab: usize,
    pub d_model: usize,
    pub n_layers: usize,
    /// Кожен `attn_every`-й шар — увага, решта — SSM.
    pub attn_every: usize,
    pub d_inner: usize,
    pub d_state: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub window: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub d_ff: usize,
    /// Розмір ембедінгів зовнішньої пам'яті.
    pub mem_dim: usize,
    /// Після якого шару пробувати early exit.
    pub early_exit_layer: Option<usize>,
    /// Поріг упевненості (max softmax) для early exit.
    pub early_exit_threshold: f32,
}

impl Config {
    /// Основна модель: 12 шарів, увага на кожному 6-му (2 з 12), 8 експертів, top-2 + спільний.
    pub fn target(vocab: usize, mem_dim: usize) -> Self {
        Config {
            name: "target".into(),
            vocab,
            d_model: 64,
            n_layers: 12,
            attn_every: 6,
            d_inner: 128,
            d_state: 16,
            n_heads: 4,
            n_kv_heads: 2,
            window: 256,
            n_experts: 8,
            top_k: 2,
            d_ff: 128,
            mem_dim,
            early_exit_layer: Some(5),
            early_exit_threshold: 0.5,
        }
    }

    /// Мала draft-модель для speculative decoding.
    pub fn draft(vocab: usize, mem_dim: usize) -> Self {
        Config {
            name: "draft".into(),
            vocab,
            d_model: 32,
            n_layers: 4,
            attn_every: 4,
            d_inner: 64,
            d_state: 8,
            n_heads: 2,
            n_kv_heads: 1,
            window: 128,
            n_experts: 4,
            top_k: 1,
            d_ff: 64,
            mem_dim,
            early_exit_layer: None,
            early_exit_threshold: 1.0,
        }
    }

    pub fn is_attn(&self, layer: usize) -> bool {
        (layer + 1) % self.attn_every == 0
    }
}

#[derive(Clone)]
pub enum Mixer {
    Ssm(SsmLayer),
    Attn(AttnLayer),
}

#[derive(Clone)]
pub struct Block {
    pub norm1: Vec<f32>,
    pub mixer: Mixer,
    /// Cross-attention на пам'ять (лише в шарах уваги).
    pub cross: Option<(Vec<f32>, CrossAttn)>,
    pub norm2: Vec<f32>,
    pub moe: MoE,
}

#[derive(Clone)]
pub enum LayerState {
    Ssm(SsmState),
    Attn(KvCache),
}

/// Увесь стан інференсу: «робоча пам'ять» моделі.
#[derive(Clone)]
pub struct State {
    pub layers: Vec<LayerState>,
    pub pos: usize,
    /// Memory tokens (уже спроєктовані в d_model).
    pub memory: Vec<Vec<f32>>,
    /// Кеш K/V memory tokens для кожного шару з cross-attention.
    pub memory_kv: Vec<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>>,
}

impl State {
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Ssm(s) => s.bytes(),
                LayerState::Attn(c) => c.bytes(),
            })
            .sum()
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Stats {
    pub tokens: usize,
    pub early_exits: usize,
    /// expert_counts[шар][експерт]
    pub expert_counts: Vec<Vec<usize>>,
}

pub struct StepOut {
    pub logits: Vec<f32>,
    pub exited_at: Option<usize>,
}

#[derive(Clone)]
pub struct Model {
    pub cfg: Config,
    pub embed: Vec<f32>,
    pub blocks: Vec<Block>,
    pub final_norm: Vec<f32>,
    pub lm_head: Linear,
    pub mem_proj: Linear,
}

impl Model {
    pub fn new(cfg: Config, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.d_model;
        let blocks = (0..cfg.n_layers)
            .map(|i| {
                let (mixer, cross) = if cfg.is_attn(i) {
                    (
                        Mixer::Attn(AttnLayer::new(d, cfg.n_heads, cfg.n_kv_heads, cfg.window, &mut rng)),
                        Some((vec![1.0; d], CrossAttn::new(d, cfg.n_heads, &mut rng))),
                    )
                } else {
                    (Mixer::Ssm(SsmLayer::new(d, cfg.d_inner, cfg.d_state, &mut rng)), None)
                };
                Block {
                    norm1: vec![1.0; d],
                    mixer,
                    cross,
                    norm2: vec![1.0; d],
                    moe: MoE::new(d, cfg.d_ff, cfg.n_experts, cfg.top_k, &mut rng),
                }
            })
            .collect();
        Model {
            embed: rng.normal_vec(cfg.vocab * d, 1.0),
            blocks,
            final_norm: vec![1.0; d],
            // Масштаб голови підібрано так, щоб розподіл не був зовсім пласким.
            lm_head: Linear::from_weights(d, cfg.vocab, rng.normal_vec(d * cfg.vocab, 0.6)),
            mem_proj: Linear::new(cfg.mem_dim, d, &mut rng),
            cfg,
        }
    }

    pub fn new_state(&self) -> State {
        State {
            layers: self
                .blocks
                .iter()
                .map(|b| match &b.mixer {
                    Mixer::Ssm(s) => LayerState::Ssm(s.new_state()),
                    Mixer::Attn(_) => LayerState::Attn(KvCache::default()),
                })
                .collect(),
            pos: 0,
            memory: Vec::new(),
            memory_kv: Vec::new(),
        }
    }

    pub fn new_stats(&self) -> Stats {
        Stats {
            expert_counts: vec![vec![0; self.cfg.n_experts]; self.cfg.n_layers],
            ..Default::default()
        }
    }

    /// Перетворює ембедінги фактів із пам'яті на memory tokens.
    pub fn set_memory(&self, st: &mut State, embeddings: &[Vec<f32>]) {
        st.memory = embeddings.iter().map(|e| self.mem_proj.forward(e)).collect();
        st.memory_kv = self
            .blocks
            .iter()
            .map(|b| b.cross.as_ref().filter(|_| !st.memory.is_empty()).map(|(_, ca)| ca.memory_kv(&st.memory)))
            .collect();
    }

    fn head(&self, x: &[f32]) -> Vec<f32> {
        self.lm_head.forward(&rms_norm(x, &self.final_norm))
    }

    /// Один крок авторегресії: подає токен, оновлює стан, повертає логіти наступного.
    pub fn step(&self, st: &mut State, token: u32, allow_exit: bool, stats: &mut Stats) -> StepOut {
        let d = self.cfg.d_model;
        let t = token as usize;
        let pos = st.pos;
        let mut x = self.embed[t * d..(t + 1) * d].to_vec();
        let mut exit: Option<(usize, Vec<f32>)> = None;

        for (i, b) in self.blocks.iter().enumerate() {
            if exit.is_some() {
                // Шари після виходу пропускаємо. Щоб наступні токени мали що «бачити»,
                // для шарів уваги кладемо в KV-кеш K/V від прихованого стану на виході
                // (state propagation, як у CALM). Стан SSM просто не оновлюється.
                if let (Mixer::Attn(a), LayerState::Attn(c)) = (&b.mixer, &mut st.layers[i]) {
                    a.push_kv(&rms_norm(&x, &b.norm1), c, pos);
                }
                continue;
            }
            let h = rms_norm(&x, &b.norm1);
            let m = match (&b.mixer, &mut st.layers[i]) {
                (Mixer::Ssm(s), LayerState::Ssm(ss)) => s.step(&h, ss),
                (Mixer::Attn(a), LayerState::Attn(c)) => a.step(&h, c, pos),
                _ => unreachable!("стан не відповідає типу шару"),
            };
            add_inplace(&mut x, &m);

            if let Some((norm, ca)) = &b.cross {
                if let Some(Some((ks, vs))) = st.memory_kv.get(i) {
                    let c = ca.forward_kv(&rms_norm(&x, norm), ks, vs);
                    add_inplace(&mut x, &c);
                }
            }

            let (f, chosen) = b.moe.forward(&rms_norm(&x, &b.norm2));
            for e in chosen {
                stats.expert_counts[i][e] += 1;
            }
            add_inplace(&mut x, &f);

            if allow_exit && self.cfg.early_exit_layer == Some(i) {
                let logits = self.head(&x);
                let p = softmax(&logits).into_iter().fold(0f32, f32::max);
                if p >= self.cfg.early_exit_threshold {
                    exit = Some((i, logits));
                    stats.early_exits += 1;
                }
            }
        }
        st.pos += 1;
        stats.tokens += 1;
        match exit {
            Some((i, logits)) => StepOut { logits, exited_at: Some(i) },
            None => StepOut { logits: self.head(&x), exited_at: None },
        }
    }

    /// Лінійний шар за іменем із чекпойнта, наприклад `blocks.3.attn.wq` чи `blocks.0.moe.experts.2.w_up`.
    pub fn linear_mut(&mut self, name: &str) -> Option<&mut Linear> {
        let parts: Vec<&str> = name.split('.').collect();
        match parts.as_slice() {
            ["lm_head"] => return Some(&mut self.lm_head),
            ["mem_proj"] => return Some(&mut self.mem_proj),
            _ => {}
        }
        let ["blocks", i, rest @ ..] = parts.as_slice() else { return None };
        let b = self.blocks.get_mut(i.parse::<usize>().ok()?)?;
        fn expert<'a>(e: &'a mut crate::moe::Expert, w: &str) -> Option<&'a mut Linear> {
            Some(match w {
                "w_gate" => &mut e.w_gate,
                "w_up" => &mut e.w_up,
                "w_down" => &mut e.w_down,
                _ => return None,
            })
        }
        Some(match (rest, &mut b.mixer) {
            (["ssm", w], Mixer::Ssm(s)) => match *w {
                "in_proj" => &mut s.in_proj,
                "dt_proj" => &mut s.dt_proj,
                "b_proj" => &mut s.b_proj,
                "c_proj" => &mut s.c_proj,
                "out_proj" => &mut s.out_proj,
                _ => return None,
            },
            (["attn", w], Mixer::Attn(a)) => match *w {
                "wq" => &mut a.wq,
                "wk" => &mut a.wk,
                "wv" => &mut a.wv,
                "wo" => &mut a.wo,
                _ => return None,
            },
            (["cross", w], _) => {
                let (_, c) = b.cross.as_mut()?;
                match *w {
                    "wq" => &mut c.wq,
                    "wk" => &mut c.wk,
                    "wv" => &mut c.wv,
                    "wo" => &mut c.wo,
                    _ => return None,
                }
            }
            (["moe", "router"], _) => &mut b.moe.router,
            (["moe", "shared", w], _) => expert(&mut b.moe.shared, w)?,
            (["moe", "experts", j, w], _) => expert(b.moe.experts.get_mut(j.parse::<usize>().ok()?)?, w)?,
            _ => return None,
        })
    }

    fn linears_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
        let mut v: Vec<(&'static str, &mut Linear)> = Vec::new();
        for b in self.blocks.iter_mut() {
            match &mut b.mixer {
                Mixer::Ssm(s) => v.extend(s.linears_mut()),
                Mixer::Attn(a) => v.extend(a.linears_mut()),
            }
            if let Some((_, ca)) = &mut b.cross {
                v.extend(ca.linears_mut());
            }
            v.extend(b.moe.linears_mut());
        }
        v.push(("head", &mut self.lm_head));
        v.push(("mem", &mut self.mem_proj));
        v
    }

    /// Зміна точності за політикою з дизайну: великі ваги (SSM, експерти) — `bulk`;
    /// критичні (увага, роутер, голова) — так само для f64/f32/f16/bf16,
    /// а при int8/int4 вони лишаються не нижче int8.
    pub fn quantized(&self, bulk: Precision) -> Model {
        let mut m = self.clone();
        for (kind, l) in m.linears_mut() {
            let p = match kind {
                "ssm" | "expert" => bulk,
                _ => match bulk {
                    Precision::Int8 | Precision::Int4 => Precision::Int8,
                    p => p,
                },
            };
            *l = l.quantized(p);
        }
        m
    }

    pub fn weight_bytes(&self) -> usize {
        let mut m = self.clone();
        let lin: usize = m.linears_mut().iter().map(|(_, l)| l.bytes()).sum();
        lin + (self.embed.len() + self.extra_params()) * 4
    }

    fn extra_params(&self) -> usize {
        self.final_norm.len()
            + self
                .blocks
                .iter()
                .map(|b| {
                    b.norm1.len()
                        + b.norm2.len()
                        + b.cross.as_ref().map_or(0, |(n, _)| n.len() + 1)
                        + match &b.mixer {
                            Mixer::Ssm(s) => s.extra_params(),
                            Mixer::Attn(_) => 0,
                        }
                })
                .sum::<usize>()
    }

    pub fn total_params(&self) -> usize {
        let mut m = self.clone();
        let lin: usize = m.linears_mut().iter().map(|(_, l)| l.params()).sum();
        lin + self.embed.len() + self.extra_params()
    }

    /// Параметри, задіяні на один токен (лише top-k експертів).
    pub fn active_params(&self) -> usize {
        let inactive: usize = self
            .blocks
            .iter()
            .map(|b| b.moe.total_params() - b.moe.active_params())
            .sum();
        self.total_params() - inactive - self.embed.len() + self.cfg.d_model
    }

    /// Аналітичний розмір стану інференсу на контексті `ctx` для цієї моделі
    /// та для «чистого» Transformer такої ж ширини з повним KV-кешем.
    pub fn state_bytes_at(&self, ctx: usize) -> (usize, usize) {
        let c = &self.cfg;
        let kv_per_tok = 2 * c.n_kv_heads * (c.d_model / c.n_heads) * 4;
        let n_attn = (0..c.n_layers).filter(|&i| c.is_attn(i)).count();
        let n_ssm = c.n_layers - n_attn;
        let ssm = n_ssm * (c.d_inner * c.d_state + (CONV_K - 1) * c.d_inner) * 4;
        let hybrid = ssm + n_attn * kv_per_tok * ctx.min(c.window);
        let transformer = c.n_layers * kv_per_tok * ctx;
        (hybrid, transformer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_layout_and_quantization() {
        let m = Model::new(Config::target(260, 64), 1);
        let n_attn = m.blocks.iter().filter(|b| matches!(b.mixer, Mixer::Attn(_))).count();
        assert_eq!(n_attn, 2);
        assert!(m.quantized(Precision::Int4).weight_bytes() * 3 < m.weight_bytes());
        // Невчена мережа хаотична й підсилює похибку з шару в шар, тому порівнюємо з int8.
        let q = m.quantized(Precision::Int8);
        let mut s1 = m.new_state();
        let mut s2 = q.new_state();
        let mut st = m.new_stats();
        let mut agree = 0;
        for t in [1u32, 2, 3, 4, 5, 6, 7, 8] {
            let a = m.step(&mut s1, t, false, &mut st).logits;
            let b = q.step(&mut s2, t, false, &mut st).logits;
            if crate::tensor::argmax(&a) == crate::tensor::argmax(&b) {
                agree += 1;
            }
        }
        assert!(agree >= 5, "int8-модель має здебільшого збігатися з f32: {agree}/8");
    }
}
