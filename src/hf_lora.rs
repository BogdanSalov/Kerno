//! LoRA для готових моделей з Hugging Face (Llama, Qwen, Gemma, BitNet, Falcon3) без candle.
//!
//! Основні ваги (тернарні, int4, int8, bf16) заморожені й не змінюються. Поруч із проєкціями
//! уваги `q_proj` і `v_proj` додаються маленькі матриці у f32: y = W·x + (alpha / r)·B·(A·x),
//! A: [r, in], B: [out, r]. Вчаться лише вони, тож градієнт за тернарними вагами не потрібен
//! (так само роблять QLoRA і BitNet-LoRA).
//!
//! Щоб навчання на CPU було посильним, адаптери ставляться лише в останні N шарів
//! ([`LoraSpec::layers`]): нижні шари рахуються один раз уперед без збереження активацій,
//! а зворотний прохід іде лише крізь верхні шари. Зворотний прохід написано вручну:
//! RMSNorm, FFN, увага (softmax, softcap, ковзне вікно, GQA), RoPE, qk-norm.
//!
//! Захист від псування моделі такий самий, як у гібрида ([`crate::train`]): фільтр якості
//! (👍/👎, виправлення, перевірка тексту), адаптер приймається, лише якщо втрати на сесії
//! зменшились, а на контрольному наборі зросли не більше ніж на `max_control_increase`;
//! кожна версія зберігається окремо й відкочується ([`AdapterStore::rollback`]).

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::adapters::{AdapterMeta, AdapterStore, LoraOutcome, LoraSpec};
use crate::hf::{act, act_grad, rms_norm, rms_norm_backward, HfModel, HfTokenizer};
use crate::sessions::{now_ms, select_training_pairs, SessionLog, TrainPair};
use crate::tensor::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraProj {
    Q,
    V,
}

/// Пара матриць адаптера одного шару.
#[derive(Clone, Debug)]
pub struct LoraPair {
    pub in_dim: usize,
    pub out_dim: usize,
    /// [r, in]
    pub a: Vec<f32>,
    /// [out, r]
    pub b: Vec<f32>,
}

impl LoraPair {
    fn rank(&self) -> usize {
        self.a.len() / self.in_dim
    }

    /// u = A·x
    fn down(&self, x: &[f32]) -> Vec<f32> {
        self.a
            .chunks(self.in_dim)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }
}

/// LoRA-адаптер HF-моделі: для кожного шару — необов'язкові пари для q і v.
#[derive(Clone, Debug)]
pub struct HfLora {
    pub rank: usize,
    pub scale: f32,
    pub layers: Vec<[Option<LoraPair>; 2]>,
}

fn pidx(p: LoraProj) -> usize {
    match p {
        LoraProj::Q => 0,
        LoraProj::V => 1,
    }
}

fn tensor_name(layer: usize, p: LoraProj) -> String {
    let proj = match p {
        LoraProj::Q => "q_proj",
        LoraProj::V => "v_proj",
    };
    format!("model.layers.{layer}.self_attn.{proj}")
}

impl HfLora {
    /// Новий адаптер: A — малі випадкові, B — нулі (на старті модель не змінюється).
    pub fn new(model: &HfModel, spec: &LoraSpec, seed: u64) -> Self {
        let c = &model.cfg;
        let n = c.layers;
        let first = first_layer(n, spec.layers);
        let mut rng = Rng::new(seed);
        let r = spec.rank;
        let layers = (0..n)
            .map(|li| {
                let mk = |out_dim: usize, rng: &mut Rng| LoraPair {
                    in_dim: c.hidden,
                    out_dim,
                    a: rng.normal_vec(r * c.hidden, 1.0 / (c.hidden as f32).sqrt()),
                    b: vec![0.0; out_dim * r],
                };
                if li < first {
                    return [None, None];
                }
                let q = targets_has(spec, "q").then(|| mk(c.heads * c.head_dim, &mut rng));
                let v = targets_has(spec, "v").then(|| mk(c.kv_heads * c.head_dim, &mut rng));
                [q, v]
            })
            .collect();
        HfLora {
            rank: r,
            scale: spec.scale() as f32,
            layers,
        }
    }

    pub fn pair(&self, layer: usize, p: LoraProj) -> Option<&LoraPair> {
        self.layers.get(layer).and_then(|l| l[pidx(p)].as_ref())
    }

    /// ys += scale · B·(A·x) для кожного входу.
    pub fn apply(&self, layer: usize, p: LoraProj, xs: &[Vec<f32>], ys: &mut [Vec<f32>]) {
        let Some(lp) = self.pair(layer, p) else {
            return;
        };
        let r = lp.rank();
        for (x, y) in xs.iter().zip(ys.iter_mut()) {
            let u = lp.down(x);
            for (o, yo) in y.iter_mut().enumerate() {
                let brow = &lp.b[o * r..(o + 1) * r];
                *yo += self.scale * brow.iter().zip(&u).map(|(b, u)| b * u).sum::<f32>();
            }
        }
    }

    fn params_mut(&mut self) -> Vec<&mut Vec<f32>> {
        let mut v = Vec::new();
        for l in &mut self.layers {
            for lp in l.iter_mut().flatten() {
                v.push(&mut lp.a);
                v.push(&mut lp.b);
            }
        }
        v
    }

    fn zeros_like(&self) -> HfLora {
        let mut z = self.clone();
        for p in z.params_mut() {
            p.iter_mut().for_each(|v| *v = 0.0);
        }
        z
    }

    /// Зберігає у safetensors: `<шар>.lora_a` [r, in], `<шар>.lora_b` [out, r] (як у гібрида).
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut tensors: Vec<(String, Vec<u8>, Vec<usize>)> = Vec::new();
        for (li, l) in self.layers.iter().enumerate() {
            for p in [LoraProj::Q, LoraProj::V] {
                if let Some(lp) = &l[pidx(p)] {
                    let n = tensor_name(li, p);
                    let r = lp.rank();
                    tensors.push((format!("{n}.lora_a"), bytemuck::cast_slice(&lp.a).to_vec(), vec![r, lp.in_dim]));
                    tensors.push((format!("{n}.lora_b"), bytemuck::cast_slice(&lp.b).to_vec(), vec![lp.out_dim, r]));
                }
            }
        }
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
            .iter()
            .map(|(n, d, s)| Ok((n.clone(), safetensors::tensor::TensorView::new(Dtype::F32, s.clone(), d)?)))
            .collect::<Result<_>>()?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        safetensors::serialize_to_file(views, None, path)?;
        Ok(())
    }

    /// Завантажує адаптер і перевіряє, що розміри збігаються з моделлю.
    pub fn load(path: &Path, model: &HfModel, scale: f32) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("адаптер {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes)?;
        let read = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let t = st.tensor(name)?;
            ensure!(t.dtype() == Dtype::F32, "{name}: очікувався f32");
            Ok((
                t.data()
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
                t.shape().to_vec(),
            ))
        };
        let c = &model.cfg;
        let mut layers: Vec<[Option<LoraPair>; 2]> = (0..c.layers).map(|_| [None, None]).collect();
        let mut rank = 0;
        for (li, l) in layers.iter_mut().enumerate() {
            for p in [LoraProj::Q, LoraProj::V] {
                let n = tensor_name(li, p);
                if st.tensor(&format!("{n}.lora_a")).is_err() {
                    continue;
                }
                let (a, sa) = read(&format!("{n}.lora_a"))?;
                let (b, sb) = read(&format!("{n}.lora_b"))?;
                let out_dim = match p {
                    LoraProj::Q => c.heads * c.head_dim,
                    LoraProj::V => c.kv_heads * c.head_dim,
                };
                ensure!(
                    sa.len() == 2 && sb.len() == 2 && sa[1] == c.hidden && sb[0] == out_dim && sa[0] == sb[1],
                    "{n}: розміри адаптера {sa:?}/{sb:?} не збігаються з моделлю"
                );
                rank = sa[0];
                l[pidx(p)] = Some(LoraPair { in_dim: c.hidden, out_dim, a, b });
            }
        }
        ensure!(rank > 0, "{}: у файлі немає адаптерів q_proj/v_proj", path.display());
        Ok(HfLora { rank, scale, layers })
    }

    /// Активний адаптер користувача для цієї моделі (None — немає).
    pub fn load_active(store: &AdapterStore, user: &str, model: &HfModel) -> Result<Option<(u32, HfLora)>> {
        let Some(meta) = store.active_meta(user) else {
            return Ok(None);
        };
        let l = HfLora::load(&store.weights_path(user, meta.version), model, meta.lora.scale() as f32)?;
        Ok(Some((meta.version, l)))
    }
}

fn targets_has(spec: &LoraSpec, what: &str) -> bool {
    spec.targets.iter().any(|t| {
        let t = t.trim().to_ascii_lowercase();
        t == what || t == format!("{what}_proj") || t == "attn"
    })
}

fn first_layer(n: usize, last: usize) -> usize {
    if last == 0 || last >= n {
        0
    } else {
        n - last
    }
}

// ---------------------------------------------------------------- прохід уперед із кешем

/// Активації шару, потрібні для зворотного проходу.
struct LayerCache {
    x_in: Vec<Vec<f32>>,
    h1: Vec<Vec<f32>>,
    uq: Vec<Vec<f32>>,
    uv: Vec<Vec<f32>>,
    q_pre: Vec<Vec<f32>>,
    k_pre: Vec<Vec<f32>>,
    q: Vec<Vec<f32>>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Ймовірності уваги для (t, голова): ключі j0(t)..=t.
    probs: Vec<Vec<f32>>,
    /// Оцінки після softcap (лише якщо він є).
    capped: Vec<Vec<f32>>,
    att: Vec<Vec<f32>>,
    att_n: Vec<Vec<f32>>,
    o_raw: Vec<Vec<f32>>,
    x_mid: Vec<Vec<f32>>,
    h2: Vec<Vec<f32>>,
    g: Vec<Vec<f32>>,
    u: Vec<Vec<f32>>,
    mid: Vec<Vec<f32>>,
    mid_n: Vec<Vec<f32>>,
    d_raw: Vec<Vec<f32>>,
}

fn add_into(dst: &mut [Vec<f32>], src: &[Vec<f32>]) {
    for (d, s) in dst.iter_mut().zip(src) {
        for (a, b) in d.iter_mut().zip(s) {
            *a += b;
        }
    }
}

fn norm_all(xs: &[Vec<f32>], w: &[f32], eps: f32) -> Vec<Vec<f32>> {
    xs.iter().map(|x| rms_norm(x, w, eps)).collect()
}

fn norm_back_all(xs: &[Vec<f32>], w: &[f32], eps: f32, dys: &[Vec<f32>]) -> Vec<Vec<f32>> {
    xs.iter()
        .zip(dys)
        .map(|(x, d)| rms_norm_backward(x, w, eps, d))
        .collect()
}

/// Прохід шару по всій послідовності (з позиції 0, без кешу K/V). Повертає вихід і, якщо треба, кеш.
fn layer_forward(
    m: &HfModel,
    li: usize,
    xs: Vec<Vec<f32>>,
    lora: Option<&HfLora>,
    keep: bool,
) -> (Vec<Vec<f32>>, Option<LayerCache>) {
    let c = &m.cfg;
    let l = &m.layers[li];
    let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
    let group = nh / nkv;
    let t_n = xs.len();
    let h1 = norm_all(&xs, &l.in_norm, c.eps);
    let mut q = l.q.forward(&h1);
    let k0 = l.k.forward(&h1);
    let mut v = l.v.forward(&h1);
    let lq = lora.and_then(|lo| lo.pair(li, LoraProj::Q));
    let lv = lora.and_then(|lo| lo.pair(li, LoraProj::V));
    let scale_l = lora.map_or(0.0, |lo| lo.scale);
    let lora_add = |lp: Option<&LoraPair>, ys: &mut [Vec<f32>]| -> Vec<Vec<f32>> {
        let Some(lp) = lp else { return vec![] };
        let r = lp.rank();
        let us: Vec<Vec<f32>> = h1.iter().map(|x| lp.down(x)).collect();
        for (y, u) in ys.iter_mut().zip(&us) {
            for (o, yo) in y.iter_mut().enumerate() {
                *yo += scale_l * lp.b[o * r..(o + 1) * r].iter().zip(u).map(|(b, u)| b * u).sum::<f32>();
            }
        }
        us
    };
    let uq = lora_add(lq, &mut q);
    let uv = lora_add(lv, &mut v);
    let q_pre = q.clone();
    let k_pre = k0.clone();
    let mut k = k0;
    let inv = m.inv_freq_for(l);
    for t in 0..t_n {
        for hq in q[t].chunks_mut(hd) {
            if let Some(w) = &l.q_norm {
                let n = rms_norm(hq, w, c.eps);
                hq.copy_from_slice(&n);
            }
            m.rotate_for_training(hq, t, inv, 1.0);
        }
        for hk in k[t].chunks_mut(hd) {
            if let Some(w) = &l.k_norm {
                let n = rms_norm(hk, w, c.eps);
                hk.copy_from_slice(&n);
            }
            m.rotate_for_training(hk, t, inv, 1.0);
        }
    }
    let window = if l.sliding { c.sliding_window } else { None };
    let softcap = c.attn_softcap;
    let scale = c.query_scale;
    let per: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..t_n * nh)
        .into_par_iter()
        .with_min_len(4)
        .map(|idx| {
            let (t, h) = (idx / nh, idx % nh);
            let kvh = h / group;
            let qh = &q[t][h * hd..(h + 1) * hd];
            let n = t + 1;
            let j0 = window.map_or(0, |w| n.saturating_sub(w));
            let capped: Vec<f32> = (j0..n)
                .map(|j| {
                    let kj = &k[j][kvh * hd..(kvh + 1) * hd];
                    let s = qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                    match softcap {
                        Some(cap) => cap * (s / cap).tanh(),
                        None => s,
                    }
                })
                .collect();
            let mx = capped.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut p: Vec<f32> = capped.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = p.iter().sum();
            p.iter_mut().for_each(|v| *v /= sum);
            let mut out = vec![0f32; hd];
            for (jj, w) in p.iter().enumerate() {
                let vj = &v[j0 + jj][kvh * hd..(kvh + 1) * hd];
                for (o, vv) in out.iter_mut().zip(vj) {
                    *o += w * vv;
                }
            }
            (out, p, if softcap.is_some() { capped } else { vec![] })
        })
        .collect();
    let mut att: Vec<Vec<f32>> = vec![Vec::with_capacity(nh * hd); t_n];
    let mut probs = Vec::with_capacity(t_n * nh);
    let mut capped = Vec::new();
    for (idx, (o, p, cp)) in per.into_iter().enumerate() {
        att[idx / nh].extend_from_slice(&o);
        probs.push(p);
        if softcap.is_some() {
            capped.push(cp);
        }
    }
    let att_n = match &l.attn_sub_norm {
        Some(w) => norm_all(&att, w, c.eps),
        None => att.clone(),
    };
    let o_raw = l.o.forward(&att_n);
    let o = match &l.attn_out_norm {
        Some(w) => norm_all(&o_raw, w, c.eps),
        None => o_raw.clone(),
    };
    let mut x_mid = xs.clone();
    add_into(&mut x_mid, &o);
    let h2 = norm_all(&x_mid, &l.ffn_in_norm, c.eps);
    let g = l.gate.forward(&h2);
    let u = l.up.forward(&h2);
    let mid: Vec<Vec<f32>> = g
        .iter()
        .zip(&u)
        .map(|(g, u)| g.iter().zip(u).map(|(a, b)| act(&c.act, *a) * b).collect())
        .collect();
    let mid_n = match &l.ffn_sub_norm {
        Some(w) => norm_all(&mid, w, c.eps),
        None => mid.clone(),
    };
    let d_raw = l.down.forward(&mid_n);
    let d = match &l.ffn_out_norm {
        Some(w) => norm_all(&d_raw, w, c.eps),
        None => d_raw.clone(),
    };
    let mut out = x_mid.clone();
    add_into(&mut out, &d);
    let cache = keep.then(|| LayerCache {
        x_in: xs,
        h1,
        uq,
        uv,
        q_pre,
        k_pre,
        q,
        k,
        v,
        probs,
        capped,
        att,
        att_n,
        o_raw,
        x_mid,
        h2,
        g,
        u,
        mid,
        mid_n,
        d_raw,
    });
    (out, cache)
}

/// Градієнти шару: повертає dL/dx_in (якщо `need_dx`) і накопичує градієнти адаптера в `grad`.
fn layer_backward(
    m: &HfModel,
    li: usize,
    cache: &LayerCache,
    dx_out: Vec<Vec<f32>>,
    lora: &HfLora,
    grad: &mut HfLora,
    need_dx: bool,
) -> Option<Vec<Vec<f32>>> {
    let c = &m.cfg;
    let l = &m.layers[li];
    let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
    let group = nh / nkv;
    let t_n = dx_out.len();
    // FFN
    let dd = match &l.ffn_out_norm {
        Some(w) => norm_back_all(&cache.d_raw, w, c.eps, &dx_out),
        None => dx_out.clone(),
    };
    let dmid_n = l.down.backward_input(&cache.mid_n, &dd);
    let dmid = match &l.ffn_sub_norm {
        Some(w) => norm_back_all(&cache.mid, w, c.eps, &dmid_n),
        None => dmid_n,
    };
    let mut dg = Vec::with_capacity(t_n);
    let mut du = Vec::with_capacity(t_n);
    for t in 0..t_n {
        dg.push(
            (0..dmid[t].len())
                .map(|i| dmid[t][i] * cache.u[t][i] * act_grad(&c.act, cache.g[t][i]))
                .collect::<Vec<f32>>(),
        );
        du.push(
            (0..dmid[t].len())
                .map(|i| dmid[t][i] * act(&c.act, cache.g[t][i]))
                .collect::<Vec<f32>>(),
        );
    }
    let mut dh2 = l.gate.backward_input(&cache.h2, &dg);
    add_into(&mut dh2, &l.up.backward_input(&cache.h2, &du));
    let mut dx_mid = dx_out;
    add_into(&mut dx_mid, &norm_back_all(&cache.x_mid, &l.ffn_in_norm, c.eps, &dh2));
    // Увага
    let do_ = match &l.attn_out_norm {
        Some(w) => norm_back_all(&cache.o_raw, w, c.eps, &dx_mid),
        None => dx_mid.clone(),
    };
    let datt_n = l.o.backward_input(&cache.att_n, &do_);
    let datt = match &l.attn_sub_norm {
        Some(w) => norm_back_all(&cache.att, w, c.eps, &datt_n),
        None => datt_n,
    };
    let window = if l.sliding { c.sliding_window } else { None };
    let scale = c.query_scale;
    let softcap = c.attn_softcap;
    // Паралельно за kv-головами: кожна має свої dk, dv і dq своїх голів запиту.
    #[allow(clippy::type_complexity)]
    let per_kv: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<(usize, Vec<Vec<f32>>)>)> = (0..nkv)
        .into_par_iter()
        .map(|kvh| {
            let mut dk = vec![vec![0f32; hd]; t_n];
            let mut dv = vec![vec![0f32; hd]; t_n];
            let mut dqs = Vec::new();
            for h in kvh * group..(kvh + 1) * group {
                let mut dq = vec![vec![0f32; hd]; t_n];
                for t in 0..t_n {
                    let idx = t * nh + h;
                    let p = &cache.probs[idx];
                    let n = t + 1;
                    let j0 = window.map_or(0, |w| n.saturating_sub(w));
                    let dout = &datt[t][h * hd..(h + 1) * hd];
                    let qh = &cache.q[t][h * hd..(h + 1) * hd];
                    let dp: Vec<f32> = (j0..n)
                        .map(|j| {
                            let vj = &cache.v[j][kvh * hd..(kvh + 1) * hd];
                            dout.iter().zip(vj).map(|(a, b)| a * b).sum()
                        })
                        .collect();
                    let dot: f32 = p.iter().zip(&dp).map(|(a, b)| a * b).sum();
                    for (jj, j) in (j0..n).enumerate() {
                        let pj = p[jj];
                        for (d, o) in dv[j].iter_mut().zip(dout) {
                            *d += pj * o;
                        }
                        let mut ds = pj * (dp[jj] - dot);
                        if let Some(cap) = softcap {
                            let s = cache.capped[idx][jj] / cap;
                            ds *= 1.0 - s * s;
                        }
                        let ds = ds * scale;
                        let kj = &cache.k[j][kvh * hd..(kvh + 1) * hd];
                        for (d, kv) in dq[t].iter_mut().zip(kj) {
                            *d += ds * kv;
                        }
                        for (d, qv) in dk[j].iter_mut().zip(qh) {
                            *d += ds * qv;
                        }
                    }
                }
                dqs.push((h, dq));
            }
            (dk, dv, dqs)
        })
        .collect();
    let qd = nh * hd;
    let kvd = nkv * hd;
    let mut dq = vec![vec![0f32; qd]; t_n];
    let mut dk = vec![vec![0f32; kvd]; t_n];
    let mut dv = vec![vec![0f32; kvd]; t_n];
    for (kvh, (k_, v_, qs)) in per_kv.into_iter().enumerate() {
        for t in 0..t_n {
            dk[t][kvh * hd..(kvh + 1) * hd].copy_from_slice(&k_[t]);
            dv[t][kvh * hd..(kvh + 1) * hd].copy_from_slice(&v_[t]);
        }
        for (h, q_) in qs {
            for t in 0..t_n {
                dq[t][h * hd..(h + 1) * hd].copy_from_slice(&q_[t]);
            }
        }
    }
    // RoPE (ортогональний поворот: градієнт — обернений поворот) і qk-norm.
    let inv = m.inv_freq_for(l);
    for t in 0..t_n {
        for (hi, hq) in dq[t].chunks_mut(hd).enumerate() {
            m.rotate_for_training(hq, t, inv, -1.0);
            if let Some(w) = &l.q_norm {
                let x = &cache.q_pre[t][hi * hd..(hi + 1) * hd];
                let g = rms_norm_backward(x, w, c.eps, hq);
                hq.copy_from_slice(&g);
            }
        }
        for (hi, hk) in dk[t].chunks_mut(hd).enumerate() {
            m.rotate_for_training(hk, t, inv, -1.0);
            if let Some(w) = &l.k_norm {
                let x = &cache.k_pre[t][hi * hd..(hi + 1) * hd];
                let g = rms_norm_backward(x, w, c.eps, hk);
                hk.copy_from_slice(&g);
            }
        }
    }
    // Градієнти адаптера: y += s·B·u, u = A·h1.
    let mut dh1_lora = vec![vec![0f32; c.hidden]; t_n];
    for (p, dy, us) in [(LoraProj::Q, &dq, &cache.uq), (LoraProj::V, &dv, &cache.uv)] {
        let (Some(lp), Some(gp)) = (lora.pair(li, p), grad.layers[li][pidx(p)].as_mut()) else {
            continue;
        };
        let r = lp.rank();
        let s = lora.scale;
        for t in 0..t_n {
            let u = &us[t];
            let mut du = vec![0f32; r];
            for (o, &g) in dy[t].iter().enumerate() {
                if g == 0.0 {
                    continue;
                }
                let brow = &lp.b[o * r..(o + 1) * r];
                let gbrow = &mut gp.b[o * r..(o + 1) * r];
                for k in 0..r {
                    gbrow[k] += s * g * u[k];
                    du[k] += s * g * brow[k];
                }
            }
            let x = &cache.h1[t];
            for k in 0..r {
                let ga = &mut gp.a[k * lp.in_dim..(k + 1) * lp.in_dim];
                for (gi, xi) in ga.iter_mut().zip(x) {
                    *gi += du[k] * xi;
                }
                if need_dx {
                    let arow = &lp.a[k * lp.in_dim..(k + 1) * lp.in_dim];
                    for (d, a) in dh1_lora[t].iter_mut().zip(arow) {
                        *d += du[k] * a;
                    }
                }
            }
        }
    }
    if !need_dx {
        return None;
    }
    let mut dh1 = l.q.backward_input(&cache.h1, &dq);
    add_into(&mut dh1, &l.k.backward_input(&cache.h1, &dk));
    add_into(&mut dh1, &l.v.backward_input(&cache.h1, &dv));
    add_into(&mut dh1, &dh1_lora);
    let mut dx_in = dx_mid;
    add_into(&mut dx_in, &norm_back_all(&cache.x_in, &l.in_norm, c.eps, &dh1));
    Some(dx_in)
}

/// Приклад: токени й маска (true — токен відповіді, входить у втрати).
#[derive(Clone, Debug)]
pub struct Example {
    pub ids: Vec<u32>,
    pub mask: Vec<bool>,
}

/// Втрати (середня перехресна ентропія на токенах відповіді) і, якщо `grad` задано, градієнти адаптера.
pub fn loss_and_grad(m: &HfModel, lora: &HfLora, ex: &Example, mut grad: Option<&mut HfLora>) -> f32 {
    let c = &m.cfg;
    let n = c.layers;
    let first = lora
        .layers
        .iter()
        .position(|l| l.iter().any(|p| p.is_some()))
        .unwrap_or(n);
    let train = grad.is_some();
    let mut xs: Vec<Vec<f32>> = ex.ids.iter().map(|&t| m.embed_row(t)).collect();
    let mut caches: Vec<LayerCache> = Vec::new();
    for li in 0..n {
        let (o, cache) = layer_forward(m, li, xs, Some(lora), train && li >= first);
        xs = o;
        if let Some(cc) = cache {
            caches.push(cc);
        }
    }
    // Позиції, що передбачають токени відповіді.
    let pos: Vec<usize> = (0..ex.ids.len().saturating_sub(1)).filter(|&p| ex.mask[p + 1]).collect();
    if pos.is_empty() {
        return 0.0;
    }
    let count = pos.len() as f32;
    let mut total = 0f32;
    let mut dxf = vec![vec![0f32; c.hidden]; ex.ids.len()];
    for chunk in pos.chunks(8) {
        let hs: Vec<Vec<f32>> = chunk.iter().map(|&p| rms_norm(&xs[p], &m.norm, c.eps)).collect();
        let logits = m.head(&hs);
        let mut dls = Vec::with_capacity(chunk.len());
        for (&p, lg) in chunk.iter().zip(&logits) {
            let target = ex.ids[p + 1] as usize;
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = lg.iter().map(|v| (v - mx).exp()).sum();
            let lse = mx + sum.ln();
            total += lse - lg[target.min(lg.len() - 1)];
            if train {
                let mut d: Vec<f32> = lg.iter().map(|v| (v - lse).exp() / count).collect();
                let ti = target.min(d.len() - 1);
                d[ti] -= 1.0 / count;
                if let Some(cap) = c.final_softcap {
                    for (dv, lv) in d.iter_mut().zip(lg) {
                        let s = lv / cap;
                        *dv *= 1.0 - s * s;
                    }
                }
                dls.push(d);
            }
        }
        if train {
            let dh = m.lm_head.backward_input(&dls);
            for (&p, d) in chunk.iter().zip(&dh) {
                dxf[p] = rms_norm_backward(&xs[p], &m.norm, c.eps, d);
            }
        }
    }
    if let Some(g) = grad.as_deref_mut() {
        let mut dx = dxf;
        for li in (first..n).rev() {
            let cache = &caches[li - first];
            match layer_backward(m, li, cache, dx, lora, g, li > first) {
                Some(d) => dx = d,
                None => break,
            }
        }
    }
    total / count
}

// ---------------------------------------------------------------- дані

/// Кінцевий токен репліки асистента (кінець ходу, а не всього тексту, якщо модель його має).
fn end_token(tok: &HfTokenizer) -> Option<u32> {
    for name in ["<end_of_turn>", "<|im_end|>", "<|eot_id|>"] {
        if let Some(id) = tok.tok.token_to_id(name) {
            return Some(id);
        }
    }
    tok.stop.first().copied()
}

/// Запит у тому вигляді, в якому його бачила модель у чаті (з фактами пам'яті).
pub fn user_turn_text(user: &str, memory: &[String]) -> String {
    if memory.is_empty() {
        return user.to_string();
    }
    let mut s = String::from("Що відомо про користувача:\n");
    for f in memory {
        s.push_str(&format!("- {f}\n"));
    }
    format!("{s}\nЗапит: {user}")
}

/// Токенізує діалог шаблоном моделі: втрати рахуються лише на останній відповіді асистента.
pub fn encode_example(
    tok: &HfTokenizer,
    system: Option<&str>,
    history: &[(String, String)],
    target: &str,
    seq_len: usize,
) -> Result<Example> {
    let mut msgs = Vec::new();
    if let Some(s) = system {
        msgs.push(("system".to_string(), s.to_string()));
    }
    msgs.extend(history.iter().cloned());
    let mut prompt = tok.encode(&tok.render(&msgs)?)?;
    let mut ans = tok.encode(target.trim())?;
    if let Some(e) = end_token(tok) {
        ans.push(e);
    }
    ans.truncate(seq_len / 2);
    let keep = seq_len.saturating_sub(ans.len()).max(1);
    if prompt.len() > keep {
        prompt.drain(..prompt.len() - keep);
    }
    let mut mask = vec![false; prompt.len()];
    mask.extend(std::iter::repeat_n(true, ans.len()));
    prompt.extend(ans);
    Ok(Example { ids: prompt, mask })
}

#[derive(Deserialize)]
struct CtlMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct CtlDialog {
    messages: Vec<CtlMessage>,
    #[serde(default)]
    memory: Vec<String>,
}

/// Контрольний набір у форматі SFT (JSONL: {"messages": [{"role", "content"}], "memory": [...]}).
pub fn load_control(path: &Path, tok: &HfTokenizer, system: Option<&str>, seq_len: usize) -> Result<Vec<Example>> {
    let raw = std::fs::read_to_string(path).with_context(|| format!("контрольний набір {}", path.display()))?;
    let mut out = Vec::new();
    for (n, line) in raw.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let d: CtlDialog = serde_json::from_str(line).with_context(|| format!("{}:{}", path.display(), n + 1))?;
        let Some(last) = d.messages.iter().rposition(|m| m.role == "assistant") else {
            continue;
        };
        let mut hist: Vec<(String, String)> = d.messages[..last]
            .iter()
            .map(|m| (m.role.clone(), m.content.clone()))
            .collect();
        if let Some(u) = hist.iter_mut().rev().find(|m| m.0 == "user") {
            u.1 = user_turn_text(&u.1, &d.memory);
        }
        out.push(encode_example(tok, system, &hist, &d.messages[last].content, seq_len)?);
    }
    Ok(out)
}

// ---------------------------------------------------------------- навчання

#[derive(Clone, Debug)]
pub struct HfLoraJob {
    pub user: String,
    /// Ім'я моделі: беруться лише репліки, на які відповідала вона (і старі без позначки).
    pub model_name: String,
    pub sessions_dir: PathBuf,
    /// Тека адаптерів цієї моделі (`<adapters>/<модель>`).
    pub adapters_dir: PathBuf,
    pub control: Option<PathBuf>,
    pub system: Option<String>,
    pub lora: LoraSpec,
    pub steps: usize,
    pub lr: f32,
    pub seq_len: usize,
    pub max_control_increase: f32,
    pub include_unrated: bool,
    pub min_examples: usize,
    pub seed: u64,
}

impl HfLoraJob {
    pub fn defaults(user: String, model_name: String, sessions_dir: PathBuf, adapters_dir: PathBuf) -> Self {
        HfLoraJob {
            user,
            model_name,
            sessions_dir,
            adapters_dir,
            control: None,
            system: None,
            lora: LoraSpec {
                rank: 8,
                alpha: 16.0,
                targets: vec!["q_proj".into(), "v_proj".into()],
                layers: 8,
            },
            steps: 40,
            lr: 2e-4,
            seq_len: 384,
            max_control_increase: 0.02,
            include_unrated: false,
            min_examples: 4,
            seed: 0,
        }
    }
}

fn mean_loss(m: &HfModel, lora: &HfLora, exs: &[Example]) -> f32 {
    exs.iter().map(|e| loss_and_grad(m, lora, e, None)).sum::<f32>() / exs.len().max(1) as f32
}

/// AdamW лише для параметрів адаптера.
struct Adam {
    m: HfLora,
    v: HfLora,
    t: i32,
}

impl Adam {
    fn step(&mut self, p: &mut HfLora, g: &mut HfLora, lr: f32) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        self.t += 1;
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        // Обрізання норми градієнта до 1.
        let norm: f32 = g.params_mut().iter().map(|v| v.iter().map(|x| x * x).sum::<f32>()).sum::<f32>().sqrt();
        let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        for (((pp, gg), mm), vv) in p
            .params_mut()
            .into_iter()
            .zip(g.params_mut())
            .zip(self.m.params_mut())
            .zip(self.v.params_mut())
        {
            for i in 0..pp.len() {
                let gi = gg[i] * clip;
                mm[i] = b1 * mm[i] + (1.0 - b1) * gi;
                vv[i] = b2 * vv[i] + (1.0 - b2) * gi * gi;
                pp[i] -= lr * (mm[i] / c1) / ((vv[i] / c2).sqrt() + eps);
            }
            gg.iter_mut().for_each(|x| *x = 0.0);
        }
    }
}

/// Донавчає адаптер на якісних репліках користувача; рішення про прийняття — як у гібрида.
pub fn train_hf_adapter(m: &HfModel, tok: &HfTokenizer, job: &HfLoraJob) -> Result<LoraOutcome> {
    ensure!(job.lora.rank > 0, "ранг LoRA має бути > 0");
    let store = AdapterStore { root: job.adapters_dir.clone() };
    let log = SessionLog { dir: job.sessions_dir.clone() };
    let mut state = store.state(&job.user);
    let turns: Vec<_> = log
        .load(&job.user)
        .into_iter()
        .filter(|t| t.model.as_deref().is_none_or(|n| n == job.model_name))
        .collect();
    let (pairs, filter) = select_training_pairs(&turns, state.trained_until_ms, job.include_unrated);
    let newest = turns.iter().map(|t| t.ts).max().unwrap_or(state.trained_until_ms);
    if pairs.len() < job.min_examples {
        return Ok(LoraOutcome::Skipped {
            reason: format!(
                "якісних прикладів {} з {} (потрібно щонайменше {}); 👎 без виправлення: {}, без оцінки: {}, сміття: {}",
                pairs.len(),
                filter.total,
                job.min_examples,
                filter.skipped_negative,
                filter.skipped_unrated,
                filter.skipped_quality
            ),
        });
    }
    let encode = |p: &TrainPair| {
        encode_example(
            tok,
            job.system.as_deref(),
            &[("user".to_string(), user_turn_text(&p.user, &p.memory))],
            &p.target,
            job.seq_len,
        )
    };
    let session: Vec<Example> = pairs.iter().map(encode).collect::<Result<_>>()?;
    let control = match &job.control {
        Some(p) => Some(load_control(p, tok, job.system.as_deref(), job.seq_len)?),
        None => None,
    };
    // Продовжуємо з активного адаптера, якщо він з тими самими налаштуваннями.
    let mut lora = match store.active_meta(&job.user) {
        Some(meta) if meta.lora == job.lora => {
            HfLora::load(&store.weights_path(&job.user, meta.version), m, meta.lora.scale() as f32)?
        }
        _ => HfLora::new(m, &job.lora, job.seed ^ 0x10a),
    };
    let t0 = std::time::Instant::now();
    let session_before = mean_loss(m, &lora, &session);
    let control_before = control.as_ref().map(|c| mean_loss(m, &lora, c));
    let mut grad = lora.zeros_like();
    let mut opt = Adam { m: lora.zeros_like(), v: lora.zeros_like(), t: 0 };
    let mut rng = Rng::new(job.seed ^ 0x5eed);
    let mut order: Vec<usize> = (0..session.len()).collect();
    for step in 0..job.steps {
        if step % session.len() == 0 {
            for i in (1..order.len()).rev() {
                let j = (rng.uniform() * (i + 1) as f32) as usize % (i + 1);
                order.swap(i, j);
            }
        }
        let ex = &session[order[step % session.len()]];
        let loss = loss_and_grad(m, &lora, ex, Some(&mut grad));
        opt.step(&mut lora, &mut grad, job.lr);
        if step % 10 == 0 {
            tracing::info!("LoRA {}: крок {step}/{}, втрати {loss:.4}", job.user, job.steps);
        }
    }
    let session_after = mean_loss(m, &lora, &session);
    let control_after = control.as_ref().map(|c| mean_loss(m, &lora, c));
    tracing::info!("LoRA {}: навчання за {:.0} с", job.user, t0.elapsed().as_secs_f32());
    let (accepted, reason) = decide(session_before, session_after, control_before, control_after, job.max_control_increase);
    let version = store.next_version(&job.user);
    lora.save(&store.weights_path(&job.user, version))?;
    let meta = AdapterMeta {
        version,
        created_ms: now_ms(),
        lora: job.lora.clone(),
        steps: job.steps,
        filter,
        session_loss_before: session_before,
        session_loss_after: session_after,
        control_loss_before: control_before,
        control_loss_after: control_after,
        accepted,
        reason,
    };
    store.save_meta(&job.user, &meta)?;
    if accepted {
        state.active = Some(version);
    }
    state.trained_until_ms = newest;
    store.save_state(&job.user, &state)?;
    Ok(LoraOutcome::Trained(meta))
}

pub(crate) fn decide(
    session_before: f32,
    session_after: f32,
    control_before: Option<f32>,
    control_after: Option<f32>,
    max_increase: f32,
) -> (bool, String) {
    match (control_before, control_after) {
        _ if !(session_after < session_before) => (
            false,
            format!("втрати на сесії не зменшились ({session_before:.4} → {session_after:.4})"),
        ),
        (Some(b), Some(a)) if a > b * (1.0 + max_increase) => (
            false,
            format!(
                "модель почала забувати загальне: контроль {b:.4} → {a:.4} (> +{:.0}%)",
                max_increase * 100.0
            ),
        ),
        (Some(b), Some(a)) => (
            true,
            format!("сесія {session_before:.4} → {session_after:.4}, контроль {b:.4} → {a:.4}"),
        ),
        _ => (
            true,
            format!("сесія {session_before:.4} → {session_after:.4} (контрольного набору немає)"),
        ),
    }
}
