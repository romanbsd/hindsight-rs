//! Model providers for Hindsight.

pub mod dates;
pub mod decide;
pub mod embed;
mod http;
pub mod llm;
#[cfg(feature = "local-models")]
mod local;
pub mod rerank;
