//! Errors shared by the storage, engine, and transport layers.

use serde_json::Value;

/// A failure that can be propagated across Hindsight's layers.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("not found: {0}")]
    NotFound(String),
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    Validation(Value),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("gone: {0}")]
    Gone(String),
    #[error("unauthorized: {0}")]
    Unauthorized(String, Vec<(String, String)>),
    #[error("forbidden: {0}")]
    Forbidden(String),
    #[error("rejected ({status}): {reason}")]
    Rejected { status: u16, reason: String },
    #[error("overloaded: {0}")]
    Overloaded(String),
    #[error("upstream: {0}")]
    Upstream(String),
    #[error("cancelled")]
    Cancelled,
    /// The state used to plan a write changed before its transaction (D-030).
    #[error("write inputs changed; replan required")]
    Replan,
    #[error("{0}")]
    Db(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::{error::Error as _, io};

    #[test]
    fn database_errors_keep_the_typed_source() {
        let error = Error::Db(Box::new(io::Error::other("database unavailable")));
        assert_eq!(error.to_string(), "database unavailable");
        assert!(error.source().unwrap().is::<io::Error>());
    }
}
