//! Mixture-of-Experts FFN: top-k маршрутизація + завжди активний спільний експерт.

use crate::quant::Linear;
use crate::tensor::{silu, softmax_inplace, Rng};

/// SwiGLU-експерт: down(silu(gate(x)) ⊙ up(x)).
#[derive(Clone)]
pub struct Expert {
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
}

impl Expert {
    pub fn new(d_model: usize, d_ff: usize, rng: &mut Rng) -> Self {
        Expert {
            w_gate: Linear::new(d_model, d_ff, rng),
            w_up: Linear::new(d_model, d_ff, rng),
            w_down: Linear::new(d_ff, d_model, rng),
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let g = self.w_gate.forward(x);
        let u = self.w_up.forward(x);
        let h: Vec<f32> = g.iter().zip(&u).map(|(a, b)| silu(*a) * b).collect();
        self.w_down.forward(&h)
    }

    pub fn params(&self) -> usize {
        self.w_gate.params() + self.w_up.params() + self.w_down.params()
    }

    fn linears_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
        vec![
            ("expert", &mut self.w_gate),
            ("expert", &mut self.w_up),
            ("expert", &mut self.w_down),
        ]
    }

    fn linears(&self) -> Vec<(&'static str, &Linear)> {
        vec![
            ("expert", &self.w_gate),
            ("expert", &self.w_up),
            ("expert", &self.w_down),
        ]
    }
}

#[derive(Clone)]
pub struct MoE {
    pub router: Linear,
    pub experts: Vec<Expert>,
    pub shared: Expert,
    pub top_k: usize,
}

impl MoE {
    pub fn new(d_model: usize, d_ff: usize, n_experts: usize, top_k: usize, rng: &mut Rng) -> Self {
        assert!(top_k <= n_experts);
        MoE {
            router: Linear::new(d_model, n_experts, rng),
            experts: (0..n_experts)
                .map(|_| Expert::new(d_model, d_ff, rng))
                .collect(),
            shared: Expert::new(d_model, d_ff, rng),
            top_k,
        }
    }

    /// Повертає вихід і номери обраних експертів.
    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<usize>) {
        let logits = self.router.forward(x);
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        idx.truncate(self.top_k);
        // Ваги — softmax лише серед обраних (як у Mixtral).
        let mut w: Vec<f32> = idx.iter().map(|&i| logits[i]).collect();
        softmax_inplace(&mut w);

        let mut out = self.shared.forward(x);
        for (&e, &wi) in idx.iter().zip(&w) {
            for (o, v) in out.iter_mut().zip(self.experts[e].forward(x)) {
                *o += wi * v;
            }
        }
        (out, idx)
    }

    pub fn total_params(&self) -> usize {
        self.router.params()
            + self.shared.params()
            + self.experts.iter().map(|e| e.params()).sum::<usize>()
    }

    /// Параметри, що реально працюють на один токен.
    pub fn active_params(&self) -> usize {
        self.router.params() + self.shared.params() + self.top_k * self.experts[0].params()
    }

    pub fn linears_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
        let mut v: Vec<(&'static str, &mut Linear)> = vec![("router", &mut self.router)];
        v.extend(self.shared.linears_mut());
        for e in self.experts.iter_mut() {
            v.extend(e.linears_mut());
        }
        v
    }

    pub fn linears(&self) -> Vec<(&'static str, &Linear)> {
        let mut v: Vec<(&'static str, &Linear)> = vec![("router", &self.router)];
        v.extend(self.shared.linears());
        for e in self.experts.iter() {
            v.extend(e.linears());
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_to_top_k_distinct_experts() {
        let mut rng = Rng::new(9);
        let m = MoE::new(16, 32, 8, 2, &mut rng);
        let mut used = vec![0; 8];
        for _ in 0..200 {
            let (y, idx) = m.forward(&rng.normal_vec(16, 1.0));
            assert_eq!(y.len(), 16);
            assert_eq!(idx.len(), 2);
            assert_ne!(idx[0], idx[1]);
            for i in idx {
                used[i] += 1;
            }
        }
        // Різні входи мають потрапляти до різних експертів.
        assert!(used.iter().filter(|&&c| c > 0).count() >= 4);
        assert!(m.active_params() * 2 < m.total_params());
    }
}
