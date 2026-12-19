//! Шари уваги: self-attention (GQA + sliding window + RoPE) і cross-attention
//! на memory tokens із зовнішньої пам'яті.

use std::collections::VecDeque;

use crate::quant::Linear;
use crate::tensor::{dot, rope, softmax_inplace, Rng};

/// Grouped-Query Attention: кілька голів запитів ділять одну голову ключів/значень.
#[derive(Clone)]
pub struct AttnLayer {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub window: usize,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
}

/// KV-кеш, обмежений вікном: старі позиції викидаються.
#[derive(Clone, Default)]
pub struct KvCache {
    pub k: VecDeque<Vec<f32>>,
    pub v: VecDeque<Vec<f32>>,
}

impl KvCache {
    pub fn len(&self) -> usize {
        self.k.len()
    }
    pub fn is_empty(&self) -> bool {
        self.k.is_empty()
    }
    pub fn bytes(&self) -> usize {
        self.k.iter().chain(self.v.iter()).map(|x| x.len() * 4).sum()
    }
}

impl AttnLayer {
    pub fn new(d_model: usize, n_heads: usize, n_kv_heads: usize, window: usize, rng: &mut Rng) -> Self {
        assert_eq!(d_model % n_heads, 0);
        assert_eq!(n_heads % n_kv_heads, 0);
        let head_dim = d_model / n_heads;
        AttnLayer {
            n_heads,
            n_kv_heads,
            head_dim,
            window,
            wq: Linear::new(d_model, n_heads * head_dim, rng),
            wk: Linear::new(d_model, n_kv_heads * head_dim, rng),
            wv: Linear::new(d_model, n_kv_heads * head_dim, rng),
            wo: Linear::new(n_heads * head_dim, d_model, rng),
        }
    }

    /// Обчислює K/V для позиції й кладе в кеш (з урахуванням вікна).
    pub fn push_kv(&self, x: &[f32], cache: &mut KvCache, pos: usize) {
        let hd = self.head_dim;
        let mut k = self.wk.forward(x);
        for h in 0..self.n_kv_heads {
            rope(&mut k[h * hd..(h + 1) * hd], pos);
        }
        let v = self.wv.forward(x);
        cache.k.push_back(k);
        cache.v.push_back(v);
        while cache.k.len() > self.window {
            cache.k.pop_front();
            cache.v.pop_front();
        }
    }

    pub fn step(&self, x: &[f32], cache: &mut KvCache, pos: usize) -> Vec<f32> {
        let hd = self.head_dim;
        self.push_kv(x, cache, pos);
        let mut q = self.wq.forward(x);
        let group = self.n_heads / self.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0; self.n_heads * hd];
        let mut scores = vec![0.0; cache.len()];
        for h in 0..self.n_heads {
            let qh = &mut q[h * hd..(h + 1) * hd];
            rope(qh, pos);
            let kvh = h / group;
            for (j, k) in cache.k.iter().enumerate() {
                scores[j] = dot(qh, &k[kvh * hd..(kvh + 1) * hd]) * scale;
            }
            softmax_inplace(&mut scores);
            let oh = &mut out[h * hd..(h + 1) * hd];
            for (j, v) in cache.v.iter().enumerate() {
                for d in 0..hd {
                    oh[d] += scores[j] * v[kvh * hd + d];
                }
            }
        }
        self.wo.forward(&out)
    }

    pub fn linears_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
        vec![
            ("attn", &mut self.wq),
            ("attn", &mut self.wk),
            ("attn", &mut self.wv),
            ("attn", &mut self.wo),
        ]
    }
}

/// Cross-attention з токена на короткий набір memory tokens (як у Flamingo/RETRO).
/// Вихід множиться на tanh(gate), щоб модель могла «приглушити» пам'ять.
#[derive(Clone)]
pub struct CrossAttn {
    pub n_heads: usize,
    pub head_dim: usize,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub gate: f32,
}

impl CrossAttn {
    pub fn new(d_model: usize, n_heads: usize, rng: &mut Rng) -> Self {
        CrossAttn {
            n_heads,
            head_dim: d_model / n_heads,
            wq: Linear::new(d_model, d_model, rng),
            wk: Linear::new(d_model, d_model, rng),
            wv: Linear::new(d_model, d_model, rng),
            wo: Linear::new(d_model, d_model, rng),
            gate: 0.5,
        }
    }

    pub fn forward(&self, x: &[f32], memory: &[Vec<f32>]) -> Vec<f32> {
        if memory.is_empty() {
            return vec![0.0; x.len()];
        }
        let hd = self.head_dim;
        let q = self.wq.forward(x);
        let ks: Vec<Vec<f32>> = memory.iter().map(|m| self.wk.forward(m)).collect();
        let vs: Vec<Vec<f32>> = memory.iter().map(|m| self.wv.forward(m)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0; self.n_heads * hd];
        for h in 0..self.n_heads {
            let r = h * hd..(h + 1) * hd;
            let mut s: Vec<f32> = ks.iter().map(|k| dot(&q[r.clone()], &k[r.clone()]) * scale).collect();
            softmax_inplace(&mut s);
            for (j, v) in vs.iter().enumerate() {
                for d in r.clone() {
                    out[d] += s[j] * v[d];
                }
            }
        }
        let g = self.gate.tanh();
        self.wo.forward(&out).into_iter().map(|v| v * g).collect()
    }

    pub fn linears_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
        vec![
            ("attn", &mut self.wq),
            ("attn", &mut self.wk),
            ("attn", &mut self.wv),
            ("attn", &mut self.wo),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_window_caps_kv_cache() {
        let mut rng = Rng::new(5);
        let a = AttnLayer::new(32, 4, 2, 16, &mut rng);
        let mut c = KvCache::default();
        for pos in 0..100 {
            let x = rng.normal_vec(32, 1.0);
            let y = a.step(&x, &mut c, pos);
            assert!(y.iter().all(|v| v.is_finite()));
        }
        assert_eq!(c.len(), 16);
        // GQA: кеш зберігає лише n_kv_heads голів.
        assert_eq!(c.k[0].len(), 2 * 8);
    }
}
