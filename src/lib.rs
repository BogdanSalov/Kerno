//! Навчальний прототип архітектури «Гібрид + зовнішня пам'ять».
//!
//! Усе написано на чистому Rust без залежностей, щоб було видно кожен алгоритм:
//! - [`ssm`]: селективний state-space шар (у стилі Mamba), O(n), сталий стан;
//! - [`attention`]: GQA + sliding window + RoPE, а також cross-attention на memory tokens;
//! - [`moe`]: Mixture-of-Experts із top-k роутером і спільним експертом;
//! - [`memory`]: зовнішня векторна пам'ять (запис, retrieval, консолідація, забування);
//! - [`model`]: збирає все в гібридне ядро, плюс early exit;
//! - [`speculative`]: speculative decoding з draft-моделлю;
//! - [`router`]: роутер складності запиту;
//! - [`quant`]: квантизація ваг до int8 / int4;
//! - [`pipeline`]: повний цикл обробки запиту;
//! - [`agent`]: агент ReAct з інструментами й constrained decoding;
//! - [`checkpoint`]: завантаження навчених ваг;
//! - `sources`: відбір речень із вебджерел і перелік джерел без моделі;
//! - [`about`]: відповіді Kerno на питання про себе;
//! - [`models`]: каталог моделей з kerno.toml і перемикання на льоту;
//! - [`projects`]: проєкти агента за назвою, теки для них створює сервер;
//! - [`repos`]: репозиторії GitHub за посиланням: завантаження в теку проєктів і оновлення;
//! - `train` (feature `train`): BPE, модель на candle, претрейн, дистиляція, SFT.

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
pub mod pipeline;
pub mod pool;
pub mod projects;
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
pub mod web;

pub mod progress;
