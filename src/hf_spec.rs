//! Speculative decoding для готових HF-моделей: мала draft-модель з тим самим токенізатором
//! (Falcon3-1B-1.58bit для Falcon3-7B-1.58bit, Qwen2.5-0.5B для Qwen2.5-7B) жадібно пропонує
//! k токенів, а велика перевіряє їх одним проходом: ваги читаються з пам'яті раз на k + 1
//! токенів, а не на кожен.
//!
//! Перевірка точна: на кожній позиції велика модель сама семплює токен зі свого розподілу
//! (з тими самими температурою, top-p/top-k і штрафом за повтори), і чернетка приймається,
//! поки її токени збігаються з семплованими. На першому розходженні береться токен великої
//! моделі, решта чернетки відкидається. Тож текст розподілений так само, як без draft-моделі,
//! а з `temperature = 0` він ідентичний.

use serde::Serialize;

use crate::hf::{common_prefix, sample, HfModel, HfState, Sampling};
use crate::hf_lora::HfLora;
use crate::tensor::Rng;
use std::time::Instant;

/// Статистика speculative decoding за одну відповідь.
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq)]
pub struct SpecStats {
    /// Токенів запропоновано draft-моделлю.
    pub proposed: usize,
    /// З них прийнято.
    pub accepted: usize,
    /// Проходів великої моделі.
    pub passes: usize,
    /// Модель сама закінчила відповідь стоп-токеном або її зупинив користувач; false — обірвав ліміт.
    pub finished: bool,
}

impl SpecStats {
    pub fn acceptance(&self) -> f32 {
        self.accepted as f32 / self.proposed.max(1) as f32
    }
}

/// Велика модель (з необов'язковим LoRA) і її стан.
pub struct Target<'a> {
    pub model: &'a HfModel,
    pub state: &'a mut HfState,
    pub lora: Option<&'a HfLora>,
}

/// Draft-модель і її стан (синхронізується з великою моделлю сам).
pub struct Draft<'a> {
    pub model: &'a HfModel,
    pub state: &'a mut HfState,
}

/// Параметри генерації.
pub struct GenParams<'a> {
    pub sampling: &'a Sampling,
    pub stop: &'a [u32],
    pub max_new: usize,
    pub max_ctx: usize,
    /// Скільки токенів пропонує draft-модель за раз (підлаштовується під частку прийнятих).
    pub k: usize,
    /// Вимикати draft-модель, якщо з нею повільніше, ніж без неї (заміряється на ходу).
    pub adaptive: bool,
    /// Чи вистачить уже написаного: модель зупиняється, ніби сама закінчила відповідь.
    pub enough: Option<&'a dyn Fn(&[u32]) -> bool>,
}

impl GenParams<'_> {
    fn enough(&self, out: &[u32]) -> bool {
        self.enough.is_some_and(|enough| enough(out))
    }
}

const MAX_K: usize = 6;

/// Генерує відповідь після промпту, який уже поданий у `target.state` (`logits` — логіти після
/// нього). Без draft-моделі — звичайна генерація по токену.
pub fn generate(
    target: Target,
    draft: Option<Draft>,
    mut logits: Vec<f32>,
    p: &GenParams,
    rng: &mut Rng,
) -> (Vec<u32>, SpecStats) {
    let Target { model, state, lora } = target;
    let mut out: Vec<u32> = Vec::new();
    let mut stats = SpecStats::default();
    fn recent(st: &HfState) -> &[u32] { recent_upto(st, st.pos()) }
    let Some(Draft {
        model: dm,
        state: ds,
    }) = draft
    else {
        while out.len() < p.max_new {
            if stopped(&out, &mut stats) {
                break;
            }
            let t = sample(&mut logits, recent(state), p.sampling, rng);
            stats.finished = p.stop.contains(&t);
            if stats.finished || state.pos() >= p.max_ctx {
                break;
            }
            out.push(t);
            crate::progress::tokens(&out);
            stats.finished = p.enough(&out);
            if stats.finished {
                break;
            }
            logits = model.feed_lora(state, &[t], lora);
            stats.passes += 1;
        }
        return (out, stats);
    };

    let dvocab = dm.cfg.vocab.min(model.cfg.vocab) as u32;
    let mut k = p.k.clamp(1, MAX_K);
    let greedy = Sampling {
        temperature: 0.0,
        ..p.sampling.clone()
    };
    // Перший токен — з логітів промпту, другий — звичайним кроком: так заміряється, скільки
    // коштує один прохід без draft-моделі.
    let first = sample(&mut logits, recent(state), p.sampling, rng);
    stats.finished = p.stop.contains(&first);
    if stats.finished || state.pos() >= p.max_ctx || p.max_new == 0 {
        return (out, stats);
    }
    out.push(first);
    crate::progress::tokens(&out);
    let t0 = Instant::now();
    logits = model.feed_lora(state, &[first], lora);
    let single = t0.elapsed().as_secs_f64();
    stats.passes += 1;
    let mut pending = sample(&mut logits, recent(state), p.sampling, rng);
    stats.finished = p.stop.contains(&pending);
    if stats.finished || state.pos() >= p.max_ctx || out.len() >= p.max_new {
        return (out, stats);
    }
    out.push(pending);
    crate::progress::tokens(&out);
    // Підряд проходів, у яких чернетку відкинуто повністю, і час/токени speculative-проходів:
    // якщо draft-модель не прискорює (рідко вгадує або перевірка дорога), далі без неї.
    let mut misses = 0;
    let (mut spec_time, mut spec_tokens, mut spec_passes) = (0f64, 0usize, 0usize);
    let mut synchronized = false;
    'gen: while out.len() < p.max_new {
        if stopped(&out, &mut stats) {
            break;
        }
        if p.adaptive && spec_passes >= 3 && (spec_tokens as f64 / spec_time) < 0.95 / single {
            misses = usize::MAX;
        }
        if misses >= 4 {
            // Далі без draft-моделі.
            logits = model.feed_lora(state, &[pending], lora);
            stats.passes += 1;
            while out.len() < p.max_new {
                if stopped(&out, &mut stats) {
                    break;
                }
                let t = sample(&mut logits, recent(state), p.sampling, rng);
                stats.finished = p.stop.contains(&t);
                if stats.finished || state.pos() >= p.max_ctx {
                    break;
                }
                out.push(t);
                crate::progress::tokens(&out);
                stats.finished = p.enough(&out);
                if stats.finished {
                    break;
                }
                logits = model.feed_lora(state, &[t], lora);
                stats.passes += 1;
            }
            break;
        }
        let t_pass = Instant::now();
        let room = p.max_ctx.saturating_sub(state.pos() + 1);
        let k_now = k.min(p.max_new - out.len()).min(room);
        // Чернетка: draft-модель наздоганяє контекст (спільний префікс береться з її кешу).
        if !synchronized {
            let shared = common_prefix(&state.tokens, &ds.tokens);
            ds.truncate(shared);
            synchronized = true;
        }
        dm.advance(ds, &state.tokens[ds.pos()..], None);
        let mut dl = dm.feed(ds, &[pending]);
        let mut batch = [0; MAX_K + 1];
        batch[0] = pending;
        let mut proposed = 0;
        for i in 0..k_now {
            // Жадібно, але з тим самим штрафом за повтори, що й у великої моделі.
            // (Стан draft-моделі вже містить pending і попередні токени чернетки.)
            let t = sample(&mut dl, recent(ds), &greedy, rng);
            if t >= dvocab || p.stop.contains(&t) {
                break;
            }
            proposed += 1;
            batch[proposed] = t;
            if i + 1 < k_now {
                dl = dm.feed(ds, &[t]);
            }
        }
        // Перевірка: pending і чернетка одним проходом великої моделі.
        let base = state.pos();
        let mut all = model.feed_all(state, &batch[..=proposed], lora);
        stats.passes += 1;
        stats.proposed += proposed;
        let mut acc = 0;
        let mut next = None;
        for (i, l) in all.iter_mut().enumerate() {
            let ctx = recent_upto(state, base + 1 + i);
            let t = sample(l, ctx, p.sampling, rng);
            if i < proposed && t == batch[i + 1] {
                acc += 1;
                out.push(t);
                crate::progress::tokens(&out);
                stats.finished = p.enough(&out);
                if stats.finished || out.len() >= p.max_new {
                    stats.accepted += acc;
                    state.truncate(base + 1 + acc);
                    break 'gen;
                }
                continue;
            }
            next = Some(t);
            break;
        }
        stats.accepted += acc;
        misses = if acc == 0 { misses + 1 } else { 0 };
        spec_time += t_pass.elapsed().as_secs_f64();
        spec_tokens += acc + 1;
        spec_passes += 1;
        // У кеші лишаються pending і прийняті токени чернетки.
        state.truncate(base + 1 + acc);
        ds.truncate(state.pos());
        k = if acc == proposed && proposed > 0 {
            (k + 1).min(MAX_K)
        } else if acc == 0 {
            k.saturating_sub(1).max(1)
        } else {
            k
        };
        let Some(t) = next else { break };
        stats.finished = p.stop.contains(&t);
        if stats.finished || state.pos() >= p.max_ctx {
            break;
        }
        out.push(t);
        crate::progress::tokens(&out);
        stats.finished = p.enough(&out);
        if stats.finished {
            break;
        }
        pending = t;
    }
    (out, stats)
}

/// Користувач зупинив відповідь: написане лишається, і попереджати про обрив не треба.
fn stopped(out: &[u32], stats: &mut SpecStats) -> bool {
    let stop = !out.is_empty() && crate::progress::cancelled();
    stats.finished |= stop;
    stop
}

/// Останні 64 токени стану до позиції `n` (контекст штрафу за повтори).
fn recent_upto(st: &HfState, n: usize) -> &[u32] {
    let n = n.min(st.tokens.len());
    &st.tokens[n.saturating_sub(64)..n]
}
