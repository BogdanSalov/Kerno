//! Speculative decoding HF-моделей: з будь-якою draft-моделлю жадібна відповідь така сама,
//! як без неї; з тією самою моделлю як draft приймаються всі токени.

use std::path::Path;

use kerno::hf::{HfModel, Sampling, ScaleMode};
use kerno::hf_spec::{generate, Draft, GenParams, Target};
use kerno::tensor::Rng;

fn load(kind: &str) -> HfModel {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(kind);
    HfModel::load(&dir, ScaleMode::Auto).unwrap()
}

fn run(
    target: &HfModel,
    draft: Option<&HfModel>,
    sampling: &Sampling,
    seed: u64,
) -> (Vec<u32>, kerno::hf_spec::SpecStats) {
    let prompt: Vec<u32> = (0..20).map(|i| (i * 7 % 90 + 3) as u32).collect();
    let mut st = target.new_state();
    let (logits, _) = target.prefill(&mut st, &prompt, None);
    let mut ds = draft.map(|d| d.new_state());
    let p = GenParams {
        sampling,
        stop: &[],
        max_new: 40,
        max_ctx: 128,
        k: 4,
        adaptive: false,
        enough: None,
    };
    let mut rng = Rng::new(seed);
    let r = generate(
        Target {
            model: target,
            state: &mut st,
            lora: None,
        },
        draft
            .zip(ds.as_mut())
            .map(|(model, state)| Draft { model, state }),
        logits,
        &p,
        &mut rng,
    );
    // Стан містить промпт і всю відповідь, крім, можливо, останнього токена.
    assert!(
        st.pos() >= prompt.len() + r.0.len() - 1,
        "{} {}",
        st.pos(),
        r.0.len()
    );
    assert_eq!(&st.tokens[prompt.len()..], &r.0[..st.pos() - prompt.len()]);
    r
}

#[test]
fn greedy_output_is_identical_with_any_draft() {
    let target = load("hf-llama");
    let greedy = Sampling {
        temperature: 0.0,
        repetition_penalty: 1.1,
        ..Default::default()
    };
    let (plain, _) = run(&target, None, &greedy, 1);
    assert_eq!(plain.len(), 40);
    // Та сама модель як draft: усе приймається, проходів великої моделі в рази менше.
    let same = load("hf-llama");
    let (a, s) = run(&target, Some(&same), &greedy, 1);
    assert_eq!(a, plain);
    eprintln!("та сама модель: {s:?}");
    assert!(s.acceptance() > 0.95, "{s:?}");
    assert!(s.passes * 3 < plain.len(), "{s:?}");
    // Інша модель (інші ваги, той самий словник): відповідь та сама, приймається менше.
    let other = load("hf-falcon");
    let (b, s) = run(&target, Some(&other), &greedy, 1);
    eprintln!("інша модель: {s:?}");
    assert_eq!(b, plain);
}

#[test]
fn sampling_with_draft_produces_valid_tokens() {
    let target = load("hf-llama");
    let same = load("hf-llama");
    let s = Sampling::default();
    let (a, st) = run(&target, Some(&same), &s, 7);
    assert_eq!(a.len(), 40);
    assert!(a.iter().all(|&t| (t as usize) < target.cfg.vocab));
    // Draft і велика модель — та сама модель, але токени семплюються, тож частина чернеток
    // відкидається; прийнятих має бути помітно більше за нуль.
    assert!(st.accepted > 0, "{st:?}");
}

#[test]
fn draft_resynchronizes_after_prompt_changes() {
    let target = load("hf-llama");
    let draft = load("hf-falcon");
    let sampling = Sampling { temperature: 0.0, ..Sampling::default() };
    let params = GenParams {
        sampling: &sampling, stop: &[], max_new: 17, max_ctx: 128, k: 4, adaptive: false, enough: None,
    };
    let mut target_state = target.new_state();
    let mut draft_state = draft.new_state();
    let mut plain_state = target.new_state();
    for prompt in [vec![1, 9, 8, 7], vec![1, 9, 6, 7, 12], vec![1, 9]] {
        let (logits, _) = target.prefill(&mut target_state, &prompt, None);
        let (plain, _) = target.prefill(&mut plain_state, &prompt, None);
        let (want, _) = generate(
            Target { model: &target, state: &mut plain_state, lora: None },
            None, plain, &params, &mut Rng::new(1),
        );
        let (actual, _) = generate(
            Target { model: &target, state: &mut target_state, lora: None },
            Some(Draft { model: &draft, state: &mut draft_state }),
            logits, &params, &mut Rng::new(1),
        );
        assert_eq!(actual, want);
    }
}

#[test]
fn finished_tells_a_stop_token_from_a_limit() {
    let m = load("hf-llama");
    let sampling = Sampling { temperature: 0.0, repetition_penalty: 1.0, ..Default::default() };
    let prompt: Vec<u32> = (0..20).map(|i| (i * 7 % 90 + 3) as u32).collect();
    let gen_until = |stop: &[u32], enough: Option<&dyn Fn(&[u32]) -> bool>, with_draft: bool| {
        let (mut st, mut ds) = (m.new_state(), m.new_state());
        let (logits, _) = m.prefill(&mut st, &prompt, None);
        generate(
            Target { model: &m, state: &mut st, lora: None },
            with_draft.then_some(Draft { model: &m, state: &mut ds }),
            logits,
            &GenParams { sampling: &sampling, stop, max_new: 12, max_ctx: 128, k: 4, adaptive: false, enough },
            &mut Rng::new(1),
        )
    };
    let gen = |stop: &[u32], with_draft: bool| gen_until(stop, None, with_draft);
    for with_draft in [false, true] {
        let (all, stats) = gen(&[], with_draft);
        assert!(all.len() == 12 && !stats.finished);
        for &stop in &all {
            let (cut, stats) = gen(&[stop], with_draft);
            assert!(cut.len() < 12 && stats.finished, "{stop}");
        }
        // Відповідь зупиняє й той, хто читає її на ходу.
        let (cut, stats) = gen_until(&[], Some(&|out: &[u32]| out.len() >= 5), with_draft);
        assert!(cut == all[..5] && stats.finished, "{cut:?}");
    }
}
