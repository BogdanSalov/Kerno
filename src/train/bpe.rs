//! Крок 1: BPE-токенізатор (бібліотека Hugging Face `tokenizers`) і підготовка корпусу.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{
    AddedToken, DecoderWrapper, NormalizerWrapper, PostProcessorWrapper, PreTokenizerWrapper,
    TokenizerBuilder,
};

use crate::tokenizer::{Tokenizer, SPECIAL_TOKENS};

/// Навчає byte-level BPE (як у GPT-2/Llama 3): будь-який текст кодується без <unk>.
/// Службові токени отримують id 0..6 у порядку [`SPECIAL_TOKENS`].
pub fn train_tokenizer(
    files: &[PathBuf],
    vocab_size: usize,
    min_frequency: u64,
    out: &Path,
) -> Result<()> {
    let mut trainer = BpeTrainerBuilder::new()
        .show_progress(true)
        .vocab_size(vocab_size)
        .min_frequency(min_frequency)
        .special_tokens(
            SPECIAL_TOKENS
                .iter()
                .map(|s| AddedToken::from(*s, true))
                .collect(),
        )
        .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
        .build();
    let byte_level = ByteLevel::default().add_prefix_space(false);
    let mut tok = TokenizerBuilder::<
        BPE,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    >::new()
    .with_model(BPE::default())
    .with_normalizer(Some(NFC.into()))
    .with_pre_tokenizer(Some(byte_level.into()))
    .with_post_processor(Some(byte_level.into()))
    .with_decoder(Some(byte_level.into()))
    .build()
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let files: Vec<String> = files
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    tok.train_from_files(&mut trainer, files)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    tok.save(out, false).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(())
}

/// Документи з файлу: `.jsonl` — поле "text" кожного рядка; інакше — текст, розділений порожніми рядками.
fn for_each_doc(path: &Path, mut f: impl FnMut(&str)) -> Result<()> {
    let reader = BufReader::new(
        File::open(path).with_context(|| format!("не вдалося відкрити {}", path.display()))?,
    );
    if path.extension().is_some_and(|e| e == "jsonl") {
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(&line)?;
            if let Some(t) = v.get("text").and_then(|t| t.as_str()) {
                f(t);
            }
        }
    } else {
        let mut doc = String::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                if !doc.trim().is_empty() {
                    f(&doc);
                }
                doc.clear();
            } else {
                doc.push_str(&line);
                doc.push('\n');
            }
        }
        if !doc.trim().is_empty() {
            f(&doc);
        }
    }
    Ok(())
}

pub struct PrepareStats {
    pub docs: usize,
    pub train_tokens: usize,
    pub val_tokens: usize,
}

/// Токенізує корпус і пише токени як u32 little-endian; після кожного документа — `<eos>`.
/// Приблизно `val_fraction` документів іде у валідаційний файл.
pub fn prepare_corpus(
    tok: &Tokenizer,
    inputs: &[PathBuf],
    out_train: &Path,
    out_val: &Path,
    val_fraction: f64,
) -> Result<PrepareStats> {
    for p in [out_train, out_val] {
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
    }
    let mut train = BufWriter::new(File::create(out_train)?);
    let mut val = BufWriter::new(File::create(out_val)?);
    let eos = tok.specials().eos;
    let mut st = PrepareStats {
        docs: 0,
        train_tokens: 0,
        val_tokens: 0,
    };
    let mut err: Option<std::io::Error> = None;
    for path in inputs {
        for_each_doc(path, |doc| {
            st.docs += 1;
            // Детермінований розподіл train/val за номером документа.
            let h = (st.docs as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11;
            let to_val = (h as f64 / (1u64 << 53) as f64) < val_fraction;
            let mut ids = tok.encode(doc);
            ids.push(eos);
            let (w, n) = if to_val {
                (&mut val, &mut st.val_tokens)
            } else {
                (&mut train, &mut st.train_tokens)
            };
            *n += ids.len();
            for id in ids {
                if let Err(e) = w.write_all(&id.to_le_bytes()) {
                    err.get_or_insert(e);
                }
            }
            if st.docs.is_multiple_of(10_000) {
                eprintln!(
                    "  оброблено документів: {}, токенів: {}",
                    st.docs,
                    st.train_tokens + st.val_tokens
                );
            }
        })?;
    }
    if let Some(e) = err {
        return Err(e.into());
    }
    train.flush()?;
    val.flush()?;
    Ok(st)
}
