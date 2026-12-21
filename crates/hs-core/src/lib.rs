//! Shared configuration, domain types, and utilities for Hindsight.

pub mod config;
pub mod cpu;
pub mod defense;
pub mod error;
pub mod prompt;
pub mod scopes;
pub mod telemetry;
pub mod time;
pub mod tokens;
pub mod types;

mod context;

pub use context::{
    ClaimStamp, QueuedAuthorization, RequestContext, ResolvedAccess, Transport, WorkerClaim,
};
pub use error::{Error, Result};
