//! HTTP transport for Hindsight.

mod banks;
mod contract;
mod dry_run;
mod error;
mod extract;
mod http;
mod local;
pub mod mcp;
mod memory;
mod metrics;
mod models;
mod operations;
mod preview;
mod query;

pub use error::{ApiError, ApiResult};
pub use http::{AppState, openapi, router};
