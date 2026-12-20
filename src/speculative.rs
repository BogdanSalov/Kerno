//! Speculative decoding: мала draft-модель пропонує k токенів, велика перевіряє.
//!
//! Жадібний варіант гарантує, що результат **ідентичний** звичайній жадібній
//! генерації великої моделі; змінюється лише кількість проходів великої моделі.
//!
//! Відкат стану тут дешевий: стан SSM має сталий розмір, тож знімок — це просто `clone()`.
//! У цьому CPU-прототипі перевірка йде токен за токеном; на GPU всі k позицій
//! перевіряються одним паралельним проходом, звідси й прискорення.

use serde::Serialize;

use crate::model::{Model, State, Stats};
use crate::tensor::argmax;

#[derive(Clone, Debug, Default, Serialize)]
pub struct SpecResult {
    pub tokens: Vec<u32>,
    pub proposed: usize,
    pub accepted: usize,
    /// Скільки разів велика модель робила перевірку (на GPU — паралельний прохід).
    pub verify_passes: usize,
}

impl SpecResult {
    pub fn acceptance_rate(&self) -> f32 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f32 / self.proposed as f32
        }
    }
    /// Токенів на один прохід великої моделі (без speculative було б 1.0).
    pub fn tokens_per_pass(&self) -> f32 {
        if self.verify_passes == 0 {
            0.0
        } else {
            self.tokens.len() as f32 / self.verify_passes as f32
        }
    }
}

/// Звичайна жадібна генерація (еталон).
/// Стан має містити весь контекст, крім `last`, який ще треба подати.
pub fn greedy_generate(
    model: &Model,
    st: &mut State,
    mut last: u32,
    max_new: usize,
    allow_exit: bool,
    eos: u32,
    stats: &mut Stats,
) -> Vec<u32> {
    let mut out = Vec::new();
    while out.len() < max_new {
        let t = argmax(&model.step(st, last, allow_exit, stats).logits) as u32;
        out.push(t);
        crate::progress::tokens(&out);
        last = t;
        if t == eos {
            break;
        }
    }
    out
}

/// Після виклику обидва стани містять увесь контекст, окрім останнього токена `tokens`.
#[allow(clippy::too_many_arguments)]
pub fn speculative_generate(
    target: &Model,
    draft: &Model,
    ts: &mut State,
    ds: &mut State,
    mut last: u32,
    max_new: usize,
    k: usize,
    allow_exit: bool,
    eos: u32,
    tstats: &mut Stats,
    dstats: &mut Stats,
) -> SpecResult {
    let mut res = SpecResult::default();
    while res.tokens.len() < max_new {
        // 1. Draft пропонує k токенів; зберігаємо знімки стану після кожного кроку.
        let mut snaps: Vec<State> = Vec::with_capacity(k);
        let mut proposals = Vec::with_capacity(k);
        let mut cur = last;
        for _ in 0..k {
            let t = argmax(&draft.step(ds, cur, false, dstats).logits) as u32;
            snaps.push(ds.clone()); // snaps[j] = стан після last, d1..d_j
            proposals.push(t);
            cur = t;
        }

        // 2. Велика модель перевіряє пропозиції.
        res.verify_passes += 1;
        let mut accepted = 0;
        let mut cur = last;
        let mut correction = None;
        for &p in &proposals {
            let t = argmax(&target.step(ts, cur, allow_exit, tstats).logits) as u32;
            if t == p {
                accepted += 1;
                cur = p;
                if p == eos {
                    break;
                }
            } else {
                correction = Some(t);
                break;
            }
        }
        let all_ok = correction.is_none() && accepted == k;
        let next = match correction {
            Some(t) => Some(t),
            // Усі прийняті: великий прохід дає ще один «бонусний» токен.
            None if all_ok && proposals[k - 1] != eos => {
                Some(argmax(&target.step(ts, cur, allow_exit, tstats).logits) as u32)
            }
            None => None,
        };

        // 3. Відкат draft до прийнятого префікса.
        if accepted < k && correction.is_none() {
            // Прийнято <eos> посеред блоку: велика модель подала last, d1..d_{accepted-1}.
            *ds = snaps[accepted - 1].clone();
        } else if accepted < k {
            // Розбіжність: велика модель подала last, d1..d_accepted.
            // snaps[j] — стан draft після входів last, d1..d_j.
            *ds = snaps[accepted].clone();
        } else if next.is_some() {
            // Draft ще не бачив d_k як вхід.
            draft.step(ds, proposals[k - 1], false, dstats);
        }

        res.proposed += k;
        res.accepted += accepted;
        res.tokens.extend_from_slice(&proposals[..accepted]);
        match next {
            Some(t) => {
                res.tokens.push(t);
                crate::progress::tokens(&res.tokens);
                last = t;
                if t == eos {
                    break;
                }
            }
            None => break, // прийнято eos
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Config;
    use crate::quant::Precision;
    use crate::tokenizer::{encode, EOS, VOCAB};

    fn prefill(m: &Model, st: &mut State, toks: &[u32], stats: &mut Stats) {
        for &t in toks {
            m.step(st, t, false, stats);
        }
    }

    #[test]
    fn speculative_equals_greedy() {
        let target = Model::new(Config::target(VOCAB, 64), 7);
        for draft in [
            Model::new(Config::draft(VOCAB, 64), 8),
            target.quantized(Precision::Int4),
        ] {
            let prompt = encode("Привіт, як справи?");
            let (ctx, last) = prompt.split_at(prompt.len() - 1);
            let mut s = target.new_stats();
            let mut ds_stats = draft.new_stats();

            let mut g = target.new_state();
            prefill(&target, &mut g, ctx, &mut s);
            let reference = greedy_generate(&target, &mut g, last[0], 40, true, EOS, &mut s);

            let mut ts = target.new_state();
            let mut ds = draft.new_state();
            prefill(&target, &mut ts, ctx, &mut s);
            prefill(&draft, &mut ds, ctx, &mut ds_stats);
            let r = speculative_generate(
                &target,
                &draft,
                &mut ts,
                &mut ds,
                last[0],
                40,
                4,
                true,
                EOS,
                &mut s,
                &mut ds_stats,
            );

            let n = reference.len().min(r.tokens.len());
            assert_eq!(&reference[..n], &r.tokens[..n]);
            assert_eq!(ts.pos, ds.pos, "стани мають бути синхронні");
        }
    }
}
