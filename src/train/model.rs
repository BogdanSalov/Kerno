//! Гібридна модель на candle для навчання.
//!
//! Математика повторює серверну реалізацію ([`crate::model::Model::step`]) крок у крок,
//! але обробляє всю послідовність одразу:
//! - SSM: каузальна згортка через зсуви, далі послідовний скан по часу
//!   (простий і точний; паралельний scan — можлива оптимізація);
//! - увага: каузальна маска з ковзним вікном, GQA, RoPE (interleaved);
//! - MoE: розріджене виконання експертів через index_select / index_add + aux-loss балансування;
//! - early exit: додаткова голова на проміжному шарі (спільна final_norm + lm_head, як у LayerSkip);
//! - cross-attention на memory tokens, якщо в батчі є факти пам'яті.
//!
//! Імена тензорів збігаються з тими, що читає [`crate::checkpoint`].

use candle_core::{DType, Device, IndexOp, Module, Result, Tensor, D};
use candle_nn::{
    embedding, linear_no_bias, ops::softmax_last_dim, Embedding, Init, Linear, VarBuilder, VarMap,
};

use crate::model::Config;
use crate::ssm::CONV_K;

pub use crate::adapters::LoraSpec as LoraCfg;

/// Контекст побудови: основні ваги + (необов'язково) окремий VarMap для LoRA-адаптерів.
#[derive(Clone)]
struct Ctx<'a> {
    vb: VarBuilder<'a>,
    /// Тернарні ваги (BitNet b1.58) через straight-through estimator.
    ternary: bool,
    lora: Option<(VarBuilder<'a>, &'a LoraCfg)>,
}

impl<'a> Ctx<'a> {
    fn pp(&self, s: impl ToString) -> Ctx<'a> {
        let s = s.to_string();
        Ctx {
            vb: self.vb.pp(&s),
            ternary: self.ternary,
            lora: self.lora.as_ref().map(|(v, c)| (v.pp(&s), *c)),
        }
    }
}

/// Лінійний шар без зсуву з необов'язковим LoRA-адаптером.
struct Lin {
    base: Linear,
    ternary: bool,
    lora: Option<(Tensor, Tensor, f64)>,
}

/// BitNet b1.58: w_q = round(clamp(w / s, -1, 1)) · s, s = середнє |w| рядка.
/// Straight-through estimator: уперед іде w_q, а градієнт проходить так, ніби квантизації немає.
fn ternary_ste(w: &Tensor) -> Result<Tensor> {
    let s = w.abs()?.mean_keepdim(1)?.clamp(1e-8, f64::INFINITY)?;
    let q = w
        .broadcast_div(&s)?
        .round()?
        .clamp(-1.0, 1.0)?
        .broadcast_mul(&s)?;
    w + (q - w)?.detach()
}

impl Module for Lin {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = if self.ternary {
            x.broadcast_matmul(&ternary_ste(self.base.weight())?.t()?)?
        } else {
            self.base.forward(x)?
        };
        match &self.lora {
            Some((a, b, s)) => y + (x.broadcast_matmul(&a.t()?)?.broadcast_matmul(&b.t()?)? * *s)?,
            None => Ok(y),
        }
    }
}

fn lin(ctx: &Ctx, in_dim: usize, out_dim: usize, name: &str, kind: &str) -> Result<Lin> {
    let base = linear_no_bias(in_dim, out_dim, ctx.vb.pp(name))?;
    let lora = match &ctx.lora {
        Some((lv, cfg)) if cfg.targets.iter().any(|t| t == kind) => {
            let lv = lv.pp(name);
            let r = cfg.rank;
            // B = 0 на старті: адаптер спочатку нічого не змінює.
            let a = lv.get_with_hints(
                (r, in_dim),
                "lora_a",
                Init::Randn {
                    mean: 0.0,
                    stdev: 1.0 / (in_dim as f64).sqrt(),
                },
            )?;
            let b = lv.get_with_hints((out_dim, r), "lora_b", Init::Const(0.0))?;
            Some((a, b, cfg.scale()))
        }
        _ => None,
    };
    // Як у BitNet: тернарні всі великі матриці, а роутер, голова й проєкція пам'яті — повної точності.
    let ternary = ctx.ternary && matches!(kind, "ssm" | "expert" | "attn" | "cross");
    Ok(Lin {
        base,
        ternary,
        lora,
    })
}

fn rms_norm(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    x.broadcast_div(&(ms + 1e-6)?.sqrt()?)?.broadcast_mul(w)
}

/// Стабільний softplus: max(x, 0) + ln(1 + e^(-|x|)).
fn softplus(x: &Tensor) -> Result<Tensor> {
    x.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?
}

fn norm_weight(vb: &VarBuilder, name: &str, d: usize) -> Result<Tensor> {
    vb.get_with_hints(d, name, Init::Const(1.0))
}

/// Interleaved RoPE: пари (2i, 2i+1), θ_i = pos / 10000^(2i/hd). x: [B, H, T, hd].
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b, h, t, hd) = x.dims4()?;
    let x = x.reshape((b, h, t, hd / 2, 2))?;
    let x0 = x.narrow(D::Minus1, 0, 1)?;
    let x1 = x.narrow(D::Minus1, 1, 1)?;
    let cos = cos.reshape((1, 1, t, hd / 2, 1))?;
    let sin = sin.reshape((1, 1, t, hd / 2, 1))?;
    let o0 = (x0.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
    let o1 = (x0.broadcast_mul(&sin)? + x1.broadcast_mul(&cos)?)?;
    Tensor::cat(&[o0, o1], D::Minus1)?.reshape((b, h, t, hd))
}

fn rope_tables(t: usize, hd: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let mut cos = Vec::with_capacity(t * hd / 2);
    let mut sin = Vec::with_capacity(t * hd / 2);
    for pos in 0..t {
        for i in 0..hd / 2 {
            let theta = pos as f32 / 10000f32.powf(2.0 * i as f32 / hd as f32);
            cos.push(theta.cos());
            sin.push(theta.sin());
        }
    }
    Ok((
        Tensor::from_vec(cos, (t, hd / 2), dev)?,
        Tensor::from_vec(sin, (t, hd / 2), dev)?,
    ))
}

struct Ssm {
    d_inner: usize,
    d_state: usize,
    in_proj: Lin,
    conv_w: Tensor,
    dt_proj: Lin,
    dt_bias: Tensor,
    b_proj: Lin,
    c_proj: Lin,
    a_log: Tensor,
    d_skip: Tensor,
    out_proj: Lin,
}

impl Ssm {
    fn new(cfg: &Config, ctx: Ctx) -> Result<Self> {
        let vb = &ctx.vb;
        let (d, di, ds) = (cfg.d_model, cfg.d_inner, cfg.d_state);
        Ok(Ssm {
            d_inner: di,
            d_state: ds,
            in_proj: lin(&ctx, d, 2 * di, "in_proj", "ssm")?,
            conv_w: vb.get_with_hints(
                (di, CONV_K),
                "conv_w",
                Init::Randn {
                    mean: 0.0,
                    stdev: 0.5,
                },
            )?,
            dt_proj: lin(&ctx, di, di, "dt_proj", "ssm")?,
            // dt_bias і a_log перезаписуються S4D/Mamba-ініціалізацією в [`HybridLm::new`].
            dt_bias: vb.get_with_hints(di, "dt_bias", Init::Const(0.0))?,
            b_proj: lin(&ctx, di, ds, "b_proj", "ssm")?,
            c_proj: lin(&ctx, di, ds, "c_proj", "ssm")?,
            a_log: vb.get_with_hints((di, ds), "a_log", Init::Const(0.0))?,
            d_skip: vb.get_with_hints(di, "d_skip", Init::Const(1.0))?,
            out_proj: lin(&ctx, di, d, "out_proj", "ssm")?,
        })
    }

    /// x: [B, T, d] → [B, T, d]
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let (di, ds) = (self.d_inner, self.d_state);
        let uz = self.in_proj.forward(x)?;
        let u_raw = uz.narrow(D::Minus1, 0, di)?;
        let z = uz.narrow(D::Minus1, di, di)?;

        // Каузальна згортка: u[t] = Σ_j w[:, j] · u_raw[t - (K-1) + j]
        let padded = u_raw
            .transpose(1, 2)?
            .pad_with_zeros(D::Minus1, CONV_K - 1, 0)?; // [B, di, T+K-1]
        let mut acc: Option<Tensor> = None;
        for j in 0..CONV_K {
            let w = self.conv_w.narrow(1, j, 1)?.reshape((1, di, 1))?;
            let term = padded.narrow(D::Minus1, j, t)?.broadcast_mul(&w)?;
            acc = Some(match acc {
                Some(a) => (a + term)?,
                None => term,
            });
        }
        let u = acc.unwrap().transpose(1, 2)?.silu()?; // [B, T, di]

        let dt = softplus(&self.dt_proj.forward(&u)?.broadcast_add(&self.dt_bias)?)?; // [B, T, di]
        let bm = self.b_proj.forward(&u)?; // [B, T, ds]
        let cm = self.c_proj.forward(&u)?; // [B, T, ds]
        let a = self.a_log.exp()?.neg()?; // [di, ds]

        // Дискретизація для всіх кроків одразу.
        let da = dt
            .unsqueeze(3)?
            .broadcast_mul(&a.reshape((1, 1, di, ds))?)?
            .exp()?; // [B, T, di, ds]
        let dbu = (&dt * &u)?.unsqueeze(3)?.broadcast_mul(&bm.unsqueeze(2)?)?; // [B, T, di, ds]

        // Скан h_t = dA_t ⊙ h_{t-1} + dBu_t,  y_t = h_t · C_t: на CPU злитий (лінійний і в
        // зворотному проході), на GPU — операціями candle крок за кроком.
        let y = match super::scan::selective_scan(&da, &dbu, &cm)? {
            Some(y) => y,
            None => {
                let mut h = Tensor::zeros((b, di, ds), x.dtype(), x.device())?;
                let mut ys = Vec::with_capacity(t);
                for s in 0..t {
                    h = ((da.i((.., s))? * &h)? + dbu.i((.., s))?)?;
                    ys.push(
                        h.broadcast_mul(&cm.i((.., s))?.unsqueeze(1)?)?
                            .sum(D::Minus1)?,
                    ); // [B, di]
                }
                Tensor::stack(&ys, 1)? // [B, T, di]
            }
        };
        let y = (y + u.broadcast_mul(&self.d_skip)?)?.mul(&z.silu()?)?;
        self.out_proj.forward(&y)
    }
}

struct Attn {
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    window: usize,
    wq: Lin,
    wk: Lin,
    wv: Lin,
    wo: Lin,
}

impl Attn {
    fn new(cfg: &Config, ctx: Ctx) -> Result<Self> {
        let d = cfg.d_model;
        let hd = d / cfg.n_heads;
        Ok(Attn {
            n_heads: cfg.n_heads,
            n_kv: cfg.n_kv_heads,
            hd,
            window: cfg.window,
            wq: lin(&ctx, d, cfg.n_heads * hd, "wq", "attn")?,
            wk: lin(&ctx, d, cfg.n_kv_heads * hd, "wk", "attn")?,
            wv: lin(&ctx, d, cfg.n_kv_heads * hd, "wv", "attn")?,
            wo: lin(&ctx, cfg.n_heads * hd, d, "wo", "attn")?,
        })
    }

    fn mask(&self, t: usize, dev: &Device) -> Result<Tensor> {
        let m: Vec<f32> = (0..t)
            .flat_map(|i| {
                (0..t).map(move |j| {
                    if j <= i && i - j < self.window {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        Tensor::from_vec(m, (t, t), dev)
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let (nh, nkv, hd) = (self.n_heads, self.n_kv, self.hd);
        let heads = |y: Tensor, n: usize| y.reshape((b, t, n, hd))?.transpose(1, 2)?.contiguous();
        let q = rope(&heads(self.wq.forward(x)?, nh)?, cos, sin)?;
        let k = rope(&heads(self.wk.forward(x)?, nkv)?, cos, sin)?;
        let v = heads(self.wv.forward(x)?, nkv)?;
        // GQA: голова h читає kv-голову h / group.
        let g = nh / nkv;
        let expand = |y: Tensor| {
            y.unsqueeze(2)?
                .expand((b, nkv, g, t, hd))?
                .reshape((b, nh, t, hd))
        };
        let (k, v) = (expand(k)?, expand(v)?);
        let att = (q.matmul(&k.t()?)? / (hd as f64).sqrt())?;
        let att = softmax_last_dim(&att.broadcast_add(&self.mask(t, x.device())?)?)?;
        let o = att.matmul(&v)?.transpose(1, 2)?.reshape((b, t, nh * hd))?;
        self.wo.forward(&o)
    }
}

struct Cross {
    norm: Tensor,
    n_heads: usize,
    wq: Lin,
    wk: Lin,
    wv: Lin,
    wo: Lin,
    gate: Tensor,
}

impl Cross {
    fn new(cfg: &Config, ctx: Ctx) -> Result<Self> {
        let vb = &ctx.vb;
        let d = cfg.d_model;
        Ok(Cross {
            norm: norm_weight(vb, "norm", d)?,
            n_heads: cfg.n_heads,
            wq: lin(&ctx, d, d, "wq", "cross")?,
            wk: lin(&ctx, d, d, "wk", "cross")?,
            wv: lin(&ctx, d, d, "wv", "cross")?,
            wo: lin(&ctx, d, d, "wo", "cross")?,
            // Як у Flamingo: gate = 0 на старті, пам'ять вмикається поступово.
            gate: vb.get_with_hints(1, "gate", Init::Const(0.0))?,
        })
    }

    /// x: [B, T, d], mem: [B, M, d] (memory tokens), bias: [B, M] (0 або -1e9 для порожніх)
    fn forward(&self, x: &Tensor, mem: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let m = mem.dim(1)?;
        let (nh, hd) = (self.n_heads, d / self.n_heads);
        let xn = rms_norm(x, &self.norm)?;
        let q = self
            .wq
            .forward(&xn)?
            .reshape((b, t, nh, hd))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .wk
            .forward(mem)?
            .reshape((b, m, nh, hd))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .wv
            .forward(mem)?
            .reshape((b, m, nh, hd))?
            .transpose(1, 2)?
            .contiguous()?;
        let s = (q.matmul(&k.t()?)? / (hd as f64).sqrt())?;
        let s = softmax_last_dim(&s.broadcast_add(&bias.reshape((b, 1, 1, m))?)?)?;
        let o = s.matmul(&v)?.transpose(1, 2)?.reshape((b, t, d))?;
        self.wo.forward(&o)?.broadcast_mul(&self.gate.tanh()?)
    }
}

struct Expert {
    w_gate: Lin,
    w_up: Lin,
    w_down: Lin,
}

impl Expert {
    fn new(cfg: &Config, ctx: Ctx) -> Result<Self> {
        Ok(Expert {
            w_gate: lin(&ctx, cfg.d_model, cfg.d_ff, "w_gate", "expert")?,
            w_up: lin(&ctx, cfg.d_model, cfg.d_ff, "w_up", "expert")?,
            w_down: lin(&ctx, cfg.d_ff, cfg.d_model, "w_down", "expert")?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.w_down
            .forward(&(self.w_gate.forward(x)?.silu()? * self.w_up.forward(x)?)?)
    }
}

struct Moe {
    router: Lin,
    experts: Vec<Expert>,
    shared: Expert,
    top_k: usize,
}

impl Moe {
    fn new(cfg: &Config, ctx: Ctx) -> Result<Self> {
        Ok(Moe {
            router: lin(&ctx, cfg.d_model, cfg.n_experts, "router", "router")?,
            experts: (0..cfg.n_experts)
                .map(|j| Expert::new(cfg, ctx.pp(format!("experts.{j}"))))
                .collect::<Result<_>>()?,
            shared: Expert::new(cfg, ctx.pp("shared"))?,
            top_k: cfg.top_k,
        })
    }

    /// x: [N, d] → (вихід [N, d], aux-loss балансування навантаження)
    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let n = x.dim(0)?;
        let ne = self.experts.len();
        let logits = self.router.forward(x)?; // [N, ne]
        let idx = logits
            .arg_sort_last_dim(false)?
            .narrow(1, 0, self.top_k)?
            .contiguous()?; // [N, k]
        let gates = softmax_last_dim(&logits.gather(&idx, 1)?)?.flatten_all()?; // [N*k]

        let mut out = self.shared.forward(x)?;
        let routes: Vec<Vec<u32>> = idx.to_vec2()?;
        let mut counts = vec![0f32; ne];
        for e in 0..ne {
            let (mut rows, mut slots) = (Vec::new(), Vec::new());
            for (tok, r) in routes.iter().enumerate() {
                for (s, &ex) in r.iter().enumerate() {
                    if ex as usize == e {
                        rows.push(tok as u32);
                        slots.push((tok * self.top_k + s) as u32);
                    }
                }
            }
            counts[e] = rows.len() as f32;
            if rows.is_empty() {
                continue;
            }
            let rows_t = Tensor::new(rows.as_slice(), x.device())?;
            let slots_t = Tensor::new(slots.as_slice(), x.device())?;
            let y = self.experts[e].forward(&x.index_select(&rows_t, 0)?)?;
            let g = gates.index_select(&slots_t, 0)?.unsqueeze(1)?;
            out = out.index_add(&rows_t, &y.broadcast_mul(&g)?, 0)?;
        }
        // Switch-Transformer aux loss: ne · Σ_e f_e · P_e
        let f: Vec<f32> = counts.iter().map(|c| c / (n * self.top_k) as f32).collect();
        let f = Tensor::from_vec(f, ne, x.device())?.to_dtype(x.dtype())?;
        let p = softmax_last_dim(&logits)?.mean(0)?;
        let aux = ((f * p)?.sum_all()? * ne as f64)?;
        Ok((out, aux))
    }
}

enum Mixer {
    Ssm(Ssm),
    Attn(Attn),
}

struct Block {
    norm1: Tensor,
    mixer: Mixer,
    cross: Option<Cross>,
    norm2: Tensor,
    moe: Moe,
}

pub struct HybridLm {
    pub cfg: Config,
    embed: Embedding,
    blocks: Vec<Block>,
    final_norm: Tensor,
    lm_head: Lin,
    mem_proj: Lin,
}

/// Пам'ять для батчу: ембедінги фактів [B, M, mem_dim] і маска [B, M] (1 — є факт).
pub struct MemoryBatch {
    pub emb: Tensor,
    pub mask: Tensor,
}

pub struct ForwardOut {
    /// [B, T, vocab]
    pub logits: Tensor,
    /// Логіти early-exit голови [B, T, vocab], якщо в конфігу задано early_exit_layer.
    pub exit_logits: Option<Tensor>,
    /// Середній aux-loss MoE по шарах.
    pub aux_loss: Tensor,
}

impl HybridLm {
    /// Створює модель; нові змінні реєструються у `varmap`.
    pub fn new(cfg: &Config, varmap: &VarMap, dtype: DType, dev: &Device) -> Result<Self> {
        Self::build(cfg, varmap, None, dtype, dev)
    }

    /// Модель з LoRA-адаптерами: основні ваги — у `varmap` (їх не навчають),
    /// адаптери — в окремому `lora_map`.
    pub fn with_lora(
        cfg: &Config,
        varmap: &VarMap,
        lora_map: &VarMap,
        lora: &LoraCfg,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        Self::build(cfg, varmap, Some((lora_map, lora)), dtype, dev)
    }

    fn build(
        cfg: &Config,
        varmap: &VarMap,
        lora: Option<(&VarMap, &LoraCfg)>,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let root = Ctx {
            vb: VarBuilder::from_varmap(varmap, dtype, dev),
            ternary: cfg.ternary,
            lora: lora.map(|(m, c)| (VarBuilder::from_varmap(m, dtype, dev), c)),
        };
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let bc = root.pp(format!("blocks.{i}"));
            let (mixer, cross) = if cfg.is_attn(i) {
                (
                    Mixer::Attn(Attn::new(cfg, bc.pp("attn"))?),
                    Some(Cross::new(cfg, bc.pp("cross"))?),
                )
            } else {
                (Mixer::Ssm(Ssm::new(cfg, bc.pp("ssm"))?), None)
            };
            blocks.push(Block {
                norm1: norm_weight(&bc.vb, "norm1", cfg.d_model)?,
                mixer,
                cross,
                norm2: norm_weight(&bc.vb, "norm2", cfg.d_model)?,
                moe: Moe::new(cfg, bc.pp("moe"))?,
            });
        }
        let ctx = root.clone();
        let m = HybridLm {
            cfg: cfg.clone(),
            embed: embedding(cfg.vocab, cfg.d_model, root.vb.pp("embed"))?,
            blocks,
            final_norm: norm_weight(&root.vb, "final_norm", cfg.d_model)?,
            lm_head: lin(&ctx, cfg.d_model, cfg.vocab, "lm_head", "head")?,
            mem_proj: lin(&ctx, cfg.mem_dim, cfg.d_model, "mem_proj", "mem")?,
        };
        m.init_ssm(varmap, dtype, dev)?;
        Ok(m)
    }

    /// Ініціалізація як у Mamba: A_n = -(n+1) (S4D-real), Δ на старті в [0.001, 0.1].
    fn init_ssm(&self, varmap: &VarMap, dtype: DType, dev: &Device) -> Result<()> {
        let (di, ds) = (self.cfg.d_inner, self.cfg.d_state);
        let a_log: Vec<f32> = (0..di * ds).map(|i| ((i % ds) as f32 + 1.0).ln()).collect();
        let mut seed = 0x2545_F491u64;
        let dt_bias: Vec<f32> = (0..di)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = (seed >> 40) as f32 / (1u64 << 24) as f32;
                let dt = (0.001f32.ln() + r * (0.1f32.ln() - 0.001f32.ln())).exp();
                dt + (-(-dt).exp_m1()).ln()
            })
            .collect();
        let a_log = Tensor::from_vec(a_log, (di, ds), dev)?.to_dtype(dtype)?;
        let dt_bias = Tensor::from_vec(dt_bias, di, dev)?.to_dtype(dtype)?;
        let vars = varmap.data().lock().unwrap();
        for (i, b) in self.blocks.iter().enumerate() {
            if matches!(b.mixer, Mixer::Ssm(_)) {
                let p = format!("blocks.{i}.ssm");
                vars[&format!("{p}.a_log")].set(&a_log)?;
                vars[&format!("{p}.dt_bias")].set(&dt_bias)?;
            }
        }
        Ok(())
    }

    fn head(&self, x: &Tensor) -> Result<Tensor> {
        self.lm_head.forward(&rms_norm(x, &self.final_norm)?)
    }

    /// tokens: [B, T] (u32)
    pub fn forward(&self, tokens: &Tensor, memory: Option<&MemoryBatch>) -> Result<ForwardOut> {
        let (b, t) = tokens.dims2()?;
        let dev = tokens.device();
        let mut x = self.embed.forward(tokens)?;
        let hd = self.cfg.d_model / self.cfg.n_heads;
        let (cos, sin) = rope_tables(t, hd, dev)?;
        let (cos, sin) = (cos.to_dtype(x.dtype())?, sin.to_dtype(x.dtype())?);

        let mem = match memory {
            Some(m) => {
                let toks = self.mem_proj.forward(&m.emb)?;
                let bias = ((m.mask.to_dtype(x.dtype())? - 1.0)? * 1e9)?;
                Some((toks, bias))
            }
            None => None,
        };

        let mut aux = Tensor::zeros((), x.dtype(), dev)?;
        let mut exit_logits = None;
        for (i, blk) in self.blocks.iter().enumerate() {
            let h = rms_norm(&x, &blk.norm1)?;
            let m = match &blk.mixer {
                Mixer::Ssm(s) => s.forward(&h)?,
                Mixer::Attn(a) => a.forward(&h, &cos, &sin)?,
            };
            x = (x + m)?;
            if let (Some(c), Some((toks, bias))) = (&blk.cross, &mem) {
                x = (&x + c.forward(&x, toks, bias)?)?;
            }
            let h = rms_norm(&x, &blk.norm2)?.reshape((b * t, self.cfg.d_model))?;
            let (f, a) = blk.moe.forward(&h)?;
            aux = (aux + a)?;
            x = (x + f.reshape((b, t, self.cfg.d_model))?)?;
            if self.cfg.early_exit_layer == Some(i) {
                exit_logits = Some(self.head(&x)?);
            }
        }
        Ok(ForwardOut {
            logits: self.head(&x)?,
            exit_logits,
            aux_loss: (aux / self.cfg.n_layers as f64)?,
        })
    }
}
