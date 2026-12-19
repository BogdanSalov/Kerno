//! Навчання Kerno (feature `train`).
//!
//! - [`bpe`]: навчання BPE-токенізатора й підготовка корпусу в бінарний файл токенів;
//! - [`model`]: та сама архітектура на candle (з autograd), імена ваг збігаються з серверними;
//! - [`data`]: вибірка батчів для претрейну і SFT;
//! - [`trainer`]: цикл навчання (AdamW, warmup + cosine, clip), дистиляція, SFT, чекпойнти.

pub mod bpe;
pub mod data;
pub mod model;
pub mod trainer;
