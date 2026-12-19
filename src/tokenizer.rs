//! Токенізатори.
//!
//! - [`Tokenizer::Bytes`]: байтовий (256 байтів UTF-8 + службові токени), працює без навчання.
//! - [`Tokenizer::Bpe`]: BPE, навчений бібліотекою Hugging Face `tokenizers`
//!   (див. `kerno-train tokenizer`), завантажується з `tokenizer.json`.
//!
//! Формат діалогу однаковий для навчання (SFT) і сервера:
//! `<bos> <|user|> питання <|assistant|> [<think>] відповідь <eos> <|user|> …`

use std::path::Path;

/// Службові токени BPE-словника; порядок задає їхні id (0..6).
pub const SPECIAL_TOKENS: [&str; 6] = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<|user|>",
    "<|assistant|>",
    "<think>",
];

// Байтовий словник: 0..=255 — байти, далі службові.
pub const BOS: u32 = 256;
/// Початок відповіді асистента.
pub const SEP: u32 = 257;
pub const THINK: u32 = 258;
pub const EOS: u32 = 259;
pub const USER: u32 = 260;
pub const PAD: u32 = 261;
pub const VOCAB: usize = 262;

/// Id службових токенів конкретного токенізатора.
#[derive(Clone, Copy, Debug)]
pub struct Specials {
    pub pad: u32,
    pub bos: u32,
    pub eos: u32,
    pub user: u32,
    pub assistant: u32,
    pub think: u32,
}

pub enum Tokenizer {
    Bytes,
    Bpe(Box<tokenizers::Tokenizer>, Specials),
}

/// Байтове кодування (без службових токенів).
pub fn encode(text: &str) -> Vec<u32> {
    text.bytes().map(|b| b as u32).collect()
}

/// Байтове декодування, пропускає службові токени; некоректний UTF-8 замінюється на �.
pub fn decode(tokens: &[u32]) -> String {
    let bytes: Vec<u8> = tokens
        .iter()
        .filter(|&&t| t < 256)
        .map(|&t| t as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let tok = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let id = |s: &str| {
            tok.token_to_id(s)
                .ok_or_else(|| anyhow::anyhow!("у токенізаторі немає службового токена {s}"))
        };
        let sp = Specials {
            pad: id("<pad>")?,
            bos: id("<bos>")?,
            eos: id("<eos>")?,
            user: id("<|user|>")?,
            assistant: id("<|assistant|>")?,
            think: id("<think>")?,
        };
        Ok(Tokenizer::Bpe(Box::new(tok), sp))
    }

    pub fn specials(&self) -> Specials {
        match self {
            Tokenizer::Bytes => Specials {
                pad: PAD,
                bos: BOS,
                eos: EOS,
                user: USER,
                assistant: SEP,
                think: THINK,
            },
            Tokenizer::Bpe(_, sp) => *sp,
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Tokenizer::Bytes => VOCAB,
            Tokenizer::Bpe(t, _) => t.get_vocab_size(true),
        }
    }

    /// Кодує звичайний текст (службові токени в ньому не розпізнаються як службові).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Tokenizer::Bytes => encode(text),
            Tokenizer::Bpe(t, _) => t
                .encode(text, false)
                .map(|e| e.get_ids().to_vec())
                .unwrap_or_default(),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        match self {
            Tokenizer::Bytes => decode(ids),
            Tokenizer::Bpe(t, _) => t.decode(ids, true).unwrap_or_default(),
        }
    }
}
