//! Навчання Kerno (feature `train`).
//!
//! - [`bpe`]: навчання BPE-токенізатора й підготовка корпусу в бінарний файл токенів;
//! - [`model`]: та сама архітектура на candle (з autograd), імена ваг збігаються з серверними;
//! - [`scan`]: злитий селективний скан SSM для CPU (лінійний і в зворотному проході);
//! - [`data`]: вибірка батчів для претрейну і SFT;
//! - [`lora`]: онлайн-донавчання LoRA-адаптерів за сесіями;
//! - [`trainer`]: цикл навчання (AdamW, warmup + cosine, clip), дистиляція, SFT, чекпойнти.

pub mod bpe;
pub mod data;
pub mod lora;
pub mod model;
pub mod scan;
pub mod trainer;
