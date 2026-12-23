//! Kerno: локальний чат і агент на Rust. Сервер (`src/main.rs`) відповідає готовою моделлю
//! з Hugging Face або власною гібридною архітектурою «SSM + увага + MoE + зовнішня пам'ять».
//!
//! Чат і агент:
//! - [`pipeline`]: повний цикл обробки запиту, сесії користувачів;
//! - [`agent`]: агент ReAct з інструментами й constrained decoding;
//! - [`router`]: складність запиту, роль моделі й потреба в інтернеті;
//! - [`memory`]: довготривала пам'ять (запис, пошук, консолідація, забування);
//! - [`sessions`]: журнал реплік і відбір прикладів для донавчання;
//! - [`web`], [`searxng`], `sources`: пошук в інтернеті й відбір речень із джерел;
//! - [`projects`], [`repos`]: проєкти агента й репозиторії GitHub;
//! - [`about`]: відповіді Kerno на питання про себе;
//! - [`progress`]: перебіг роботи, зупинка й ліміт часу.
//!
//! Готові моделі:
//! - [`hf`]: Transformer для Llama, BitNet, Falcon3, Qwen, Gemma; формат GGUF у `gguf`;
//! - [`vision`]: зір Gemma 3; [`photos`]: фото в чаті; `ocr`: розпізнавання тексту;
//! - [`hf_spec`]: speculative decoding з draft-моделлю;
//! - [`hf_lora`]: донавчання LoRA без candle;
//! - [`models`], [`pool`]: каталог моделей з kerno.toml і моделі, завантажені в пам'ять.
//!
//! Гібридна архітектура:
//! - [`model`]: гібридне ядро й early exit; [`ssm`], [`attention`], [`moe`]: його шари;
//! - [`speculative`]: speculative decoding; [`checkpoint`]: завантаження навчених ваг;
//! - `train` (feature `train`): BPE, модель на candle, претрейн, дистиляція, SFT, LoRA.
//!
//! Спільне: [`quant`] (точність і множення ваг), [`adapters`] (версії LoRA), [`tokenizer`],
//! [`tensor`], [`buf`] (ваги з mmap), [`cpu`].

pub mod about;
pub mod adapters;
pub mod agent;
pub mod attention;
pub mod buf;
pub mod checkpoint;
pub mod cpu;
mod gguf;
mod gguf_quant;
pub mod hf;
pub mod hf_lora;
pub mod hf_spec;
pub mod memory;
pub mod model;
pub mod models;
pub mod moe;
mod ocr;
pub mod pipeline;
pub mod pool;
pub mod progress;
pub mod projects;
pub mod photos;
mod prompts;
pub mod quant;
mod rank;
pub mod repos;
pub mod router;
pub mod searxng;
pub mod sessions;
mod sources;
pub mod speculative;
pub mod ssm;
mod storage;
pub mod tensor;
pub mod tokenizer;
#[cfg(feature = "train")]
pub mod train;
pub mod vision;
pub mod web;
