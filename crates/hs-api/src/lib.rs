//! HTTP transport for Hindsight.

mod audit;
mod banks;
mod contract;
mod dry_run;
mod error;
mod extract;
mod files;
mod http;
mod knowledge;
mod local;
pub mod mcp;
mod memory;
mod metrics;
mod models;
mod observability;
mod operations;
mod preview;
mod query;
mod sessions;
mod transfer;

pub use error::{ApiError, ApiResult};
pub use http::{AppState, openapi, router};
