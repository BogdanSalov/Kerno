//! Злитий селективний скан SSM для CPU: прямий і зворотний прохід за один лінійний прохід.
//!
//! h_t = dA_t ⊙ h_{t-1} + dBu_t,   y_t = Σ_s h_t[:, s] · C_t[s]
//!
//! Скан, складений зі звичайних операцій candle, бере зріз `[.., t]` на кожному кроці, а зворотний
//! прохід кожного зрізу доповнює градієнт нулями до повного тензора [B, T, d_inner, d_state].
//! Тож навчання росло квадратично з довжиною прикладу: на seq_len 256 крихітна модель робила
//! ~160 токенів/с і займала 1.5 ГБ. Тут градієнт рахується прямо, зворотним сканом.

use candle_core::{CpuStorage, CustomOp3, DType, Layout, Result, Shape, Tensor};
use rayon::prelude::*;

pub struct SelectiveScan;

fn dims(l: &Layout) -> Result<(usize, usize, usize, usize)> {
    l.shape().dims4()
}

fn slice<'a>(s: &'a CpuStorage, l: &Layout) -> Result<&'a [f32]> {
    let (a, b) = l.contiguous_offsets().ok_or_else(|| {
        candle_core::Error::Msg("selective-scan: потрібні неперервні тензори".into())
    })?;
    Ok(&s.as_slice::<f32>()?[a..b])
}

/// Прямий прохід для одного прикладу батча. `hs` (за потреби) отримує стан на кожному кроці.
fn forward_one(
    da: &[f32],
    dbu: &[f32],
    c: &[f32],
    (t, di, ds): (usize, usize, usize),
    y: &mut [f32],
    mut hs: Option<&mut [f32]>,
) {
    let mut h = vec![0f32; di * ds];
    for s in 0..t {
        let base = s * di * ds;
        let cs = &c[s * ds..(s + 1) * ds];
        for i in 0..di {
            let hi = &mut h[i * ds..(i + 1) * ds];
            let o = base + i * ds;
            let mut acc = 0f32;
            for k in 0..ds {
                hi[k] = da[o + k] * hi[k] + dbu[o + k];
                acc += hi[k] * cs[k];
            }
            y[s * di + i] = acc;
        }
        if let Some(hs) = hs.as_deref_mut() {
            hs[base..base + di * ds].copy_from_slice(&h);
        }
    }
}

impl CustomOp3 for SelectiveScan {
    fn name(&self) -> &'static str {
        "selective-scan"
    }

    /// da, dbu: [B, T, di, ds]; c: [B, T, ds] → y: [B, T, di]
    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (b, t, di, ds) = dims(l1)?;
        let (da, dbu, c) = (slice(s1, l1)?, slice(s2, l2)?, slice(s3, l3)?);
        let mut y = vec![0f32; b * t * di];
        y.par_chunks_mut(t * di).enumerate().for_each(|(bi, yb)| {
            let n = t * di * ds;
            forward_one(
                &da[bi * n..(bi + 1) * n],
                &dbu[bi * n..(bi + 1) * n],
                &c[bi * t * ds..(bi + 1) * t * ds],
                (t, di, ds),
                yb,
                None,
            );
        });
        Ok((CpuStorage::F32(y), Shape::from((b, t, di))))
    }

    fn bwd(
        &self,
        da: &Tensor,
        dbu: &Tensor,
        c: &Tensor,
        _y: &Tensor,
        gy: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let (b, t, di, ds) = da.dims4()?;
        let v = |x: &Tensor| x.contiguous()?.flatten_all()?.to_vec1::<f32>();
        let (da_v, dbu_v, c_v, gy_v) = (v(da)?, v(dbu)?, v(c)?, v(gy)?);
        let n = t * di * ds;
        let mut g_da = vec![0f32; b * n];
        let mut g_dbu = vec![0f32; b * n];
        let mut g_c = vec![0f32; b * t * ds];
        g_da.par_chunks_mut(n)
            .zip(g_dbu.par_chunks_mut(n))
            .zip(g_c.par_chunks_mut(t * ds))
            .enumerate()
            .for_each(|(bi, ((g_da, g_dbu), g_c))| {
                let (da, dbu) = (&da_v[bi * n..(bi + 1) * n], &dbu_v[bi * n..(bi + 1) * n]);
                let c = &c_v[bi * t * ds..(bi + 1) * t * ds];
                let gy = &gy_v[bi * t * di..(bi + 1) * t * di];
                // Стани h_t заново: пам'ять лише на час зворотного проходу цього шару.
                let mut hs = vec![0f32; n];
                let mut y = vec![0f32; t * di];
                forward_one(da, dbu, c, (t, di, ds), &mut y, Some(&mut hs));
                // gh — градієнт за h_t, що приходить з майбутніх кроків.
                let mut gh = vec![0f32; di * ds];
                for s in (0..t).rev() {
                    let base = s * di * ds;
                    let cs = &c[s * ds..(s + 1) * ds];
                    let gcs = &mut g_c[s * ds..(s + 1) * ds];
                    for i in 0..di {
                        let g = gy[s * di + i];
                        let o = base + i * ds;
                        for k in 0..ds {
                            let h = hs[o + k];
                            let h_prev = if s > 0 { hs[o - di * ds + k] } else { 0.0 };
                            let ghk = gh[i * ds + k] + g * cs[k];
                            gcs[k] += g * h;
                            g_dbu[o + k] = ghk;
                            g_da[o + k] = ghk * h_prev;
                            gh[i * ds + k] = ghk * da[o + k];
                        }
                    }
                }
            });
        let dev = da.device();
        Ok((
            Some(Tensor::from_vec(g_da, (b, t, di, ds), dev)?),
            Some(Tensor::from_vec(g_dbu, (b, t, di, ds), dev)?),
            Some(Tensor::from_vec(g_c, (b, t, ds), dev)?),
        ))
    }
}

/// Скан на CPU (у f32, хоч би яким був dtype моделі). `None` — інший пристрій: тоді рахуємо операціями candle.
pub fn selective_scan(da: &Tensor, dbu: &Tensor, c: &Tensor) -> Result<Option<Tensor>> {
    if !da.device().is_cpu() {
        return Ok(None);
    }
    let dt = da.dtype();
    let f = |x: &Tensor| x.to_dtype(DType::F32)?.contiguous();
    let y = f(da)?.apply_op3(&f(dbu)?, &f(c)?, SelectiveScan)?;
    Ok(Some(y.to_dtype(dt)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, IndexOp, Var, D};

    /// Той самий скан звичайними операціями candle (еталон).
    fn reference(da: &Tensor, dbu: &Tensor, c: &Tensor) -> Result<Tensor> {
        let (b, t, di, ds) = da.dims4()?;
        let mut h = Tensor::zeros((b, di, ds), DType::F32, da.device())?;
        let mut ys = Vec::new();
        for s in 0..t {
            h = ((da.i((.., s))? * &h)? + dbu.i((.., s))?)?;
            ys.push(
                h.broadcast_mul(&c.i((.., s))?.unsqueeze(1)?)?
                    .sum(D::Minus1)?,
            );
        }
        Tensor::stack(&ys, 1)
    }

    #[test]
    fn matches_reference_forward_and_gradients() -> Result<()> {
        let dev = Device::Cpu;
        let (b, t, di, ds) = (2, 7, 3, 4);
        // dA у (0, 1), як після exp(dt·A) з A < 0.
        let da = Var::from_tensor(&Tensor::rand(0.2f32, 0.99, (b, t, di, ds), &dev)?)?;
        let dbu = Var::from_tensor(&Tensor::randn(0f32, 1.0, (b, t, di, ds), &dev)?)?;
        let c = Var::from_tensor(&Tensor::randn(0f32, 1.0, (b, t, ds), &dev)?)?;
        let w = Tensor::randn(0f32, 1.0, (b, t, di), &dev)?;

        let fast = selective_scan(&da, &dbu, &c)?.unwrap();
        let slow = reference(&da, &dbu, &c)?;
        let diff = (&fast - &slow)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "прямий прохід розходиться на {diff}");

        let gf = (fast * &w)?.sum_all()?.backward()?;
        let gs = (slow * &w)?.sum_all()?.backward()?;
        for (name, v) in [("dA", &da), ("dBu", &dbu), ("C", &c)] {
            let d = (gf.get(v).unwrap() - gs.get(v).unwrap())?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(d < 1e-4, "градієнт {name} розходиться на {d}");
        }
        Ok(())
    }
}
