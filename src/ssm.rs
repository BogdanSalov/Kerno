//! Селективний state-space шар у стилі Mamba.
//!
//! На кожному кроці:
//!   [u, z] = in_proj(x)
//!   u      = silu(causal_conv1d(u))
//!   Δ      = softplus(dt_proj(u) + dt_bias)     (селективність: крок залежить від входу)
//!   B, C   = b_proj(u), c_proj(u)
//!   h      = exp(Δ·A) ⊙ h + Δ·B·u              (A < 0, діагональна)
//!   y      = C·h + D ⊙ u
//!   out    = out_proj(y ⊙ silu(z))
//!
//! Стан `h` має фіксований розмір d_inner × d_state незалежно від довжини
//! контексту, тож один крок коштує O(1), а вся послідовність — O(n).

use crate::quant::Linear;
use crate::tensor::{silu, softplus, Rng};

pub const CONV_K: usize = 4;

#[derive(Clone)]
pub struct SsmLayer {
    pub d_model: usize,
    pub d_inner: usize,
    pub d_state: usize,
    pub in_proj: Linear,
    pub conv_w: Vec<f32>, // [d_inner, CONV_K]
    pub dt_proj: Linear,
    pub dt_bias: Vec<f32>,
    pub b_proj: Linear,
    pub c_proj: Linear,
    pub a_log: Vec<f32>, // [d_inner, d_state]
    /// Кеш A = -exp(a_log), щоб не рахувати exp на кожному кроці. Оновлюється [`SsmLayer::refresh`].
    pub a: Vec<f32>,
    pub d_skip: Vec<f32>,
    pub out_proj: Linear,
}

/// Робоча пам'ять шару: стан SSM + буфер згортки. Розмір сталий.
#[derive(Clone)]
pub struct SsmState {
    pub h: Vec<f32>,
    pub conv: Vec<f32>, // [CONV_K - 1, d_inner], найстаріший спочатку
}

impl SsmState {
    pub fn bytes(&self) -> usize {
        (self.h.len() + self.conv.len()) * 4
    }
}

impl SsmLayer {
    pub fn new(d_model: usize, d_inner: usize, d_state: usize, rng: &mut Rng) -> Self {
        // S4D-real ініціалізація: A_n = -(n+1).
        let a_log = (0..d_inner * d_state)
            .map(|i| ((i % d_state) as f32 + 1.0).ln())
            .collect();
        // Зсув так, щоб початковий Δ був приблизно в [0.001, 0.1].
        let dt_bias = (0..d_inner)
            .map(|_| {
                let dt = (0.001f32.ln() + rng.uniform() * (0.1f32.ln() - 0.001f32.ln())).exp();
                dt + (-(-dt).exp_m1()).ln() // обернений softplus
            })
            .collect();
        let mut layer = SsmLayer {
            d_model,
            d_inner,
            d_state,
            in_proj: Linear::new(d_model, 2 * d_inner, rng),
            conv_w: rng.normal_vec(d_inner * CONV_K, 0.5),
            dt_proj: Linear::new(d_inner, d_inner, rng),
            dt_bias,
            b_proj: Linear::new(d_inner, d_state, rng),
            c_proj: Linear::new(d_inner, d_state, rng),
            a: Vec::new(),
            a_log,
            d_skip: vec![1.0; d_inner],
            out_proj: Linear::new(d_inner, d_model, rng),
        };
        layer.refresh();
        layer
    }

    /// Перераховує кеші після зміни параметрів (наприклад, після завантаження ваг).
    pub fn refresh(&mut self) {
        self.a = self.a_log.iter().map(|v| -v.exp()).collect();
    }

    pub fn new_state(&self) -> SsmState {
        SsmState {
            h: vec![0.0; self.d_inner * self.d_state],
            conv: vec![0.0; (CONV_K - 1) * self.d_inner],
        }
    }

    pub fn step(&self, x: &[f32], st: &mut SsmState) -> Vec<f32> {
        let di = self.d_inner;
        let ds = self.d_state;
        let uz = self.in_proj.forward(x);
        let (u_raw, z) = uz.split_at(di);

        // Каузальна згортка по часу (ядро 4).
        let mut u = vec![0.0; di];
        for i in 0..di {
            let mut acc = self.conv_w[i * CONV_K + CONV_K - 1] * u_raw[i];
            for t in 0..CONV_K - 1 {
                acc += self.conv_w[i * CONV_K + t] * st.conv[t * di + i];
            }
            u[i] = silu(acc);
        }
        st.conv.drain(..di);
        st.conv.extend_from_slice(u_raw);

        let dt_lin = self.dt_proj.forward(&u);
        let b = self.b_proj.forward(&u);
        let c = self.c_proj.forward(&u);

        let mut y = vec![0.0; di];
        for i in 0..di {
            let dt = softplus(dt_lin[i] + self.dt_bias[i]);
            let mut acc = 0.0;
            for n in 0..ds {
                let a = self.a[i * ds + n];
                let h = &mut st.h[i * ds + n];
                *h = (dt * a).exp() * *h + dt * b[n] * u[i];
                acc += c[n] * *h;
            }
            y[i] = (acc + self.d_skip[i] * u[i]) * silu(z[i]);
        }
        self.out_proj.forward(&y)
    }

    pub fn linears_mut(&mut self) -> Vec<(&'static str, &mut Linear)> {
        vec![
            ("ssm", &mut self.in_proj),
            ("ssm", &mut self.dt_proj),
            ("ssm", &mut self.b_proj),
            ("ssm", &mut self.c_proj),
            ("ssm", &mut self.out_proj),
        ]
    }

    pub fn linears(&self) -> Vec<(&'static str, &Linear)> {
        vec![
            ("ssm", &self.in_proj),
            ("ssm", &self.dt_proj),
            ("ssm", &self.b_proj),
            ("ssm", &self.c_proj),
            ("ssm", &self.out_proj),
        ]
    }

    pub fn extra_params(&self) -> usize {
        self.conv_w.len() + self.dt_bias.len() + self.a_log.len() + self.d_skip.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_size_is_constant() {
        let mut rng = Rng::new(3);
        let l = SsmLayer::new(16, 32, 8, &mut rng);
        let mut st = l.new_state();
        let before = st.bytes();
        for _ in 0..500 {
            let x = rng.normal_vec(16, 1.0);
            let y = l.step(&x, &mut st);
            assert!(y.iter().all(|v| v.is_finite()));
        }
        assert_eq!(before, st.bytes());
    }
}
