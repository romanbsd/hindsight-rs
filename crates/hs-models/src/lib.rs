//! Model providers for Hindsight.

pub mod dates;
pub mod decide;
pub mod embed;
pub mod http;
pub mod knowledge;
pub mod llm;
#[cfg(feature = "local-models")]
mod local;
mod preview;
pub mod rerank;
