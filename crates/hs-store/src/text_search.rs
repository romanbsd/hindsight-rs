//! Native PostgreSQL text search configuration.

use hs_core::{Error, Result};
use std::str::FromStr;

/// PostgreSQL text search backends recognized by the reference configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextSearchBackend {
    Native,
    VectorChord,
    PgTextSearch,
    Pgroonga,
    PgSearch,
}

impl FromStr for TextSearchBackend {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Ok(match value {
            "native" => Self::Native,
            "vchord" => Self::VectorChord,
            "pg_textsearch" => Self::PgTextSearch,
            "pgroonga" => Self::Pgroonga,
            "pg_search" => Self::PgSearch,
            _ => {
                return Err(Error::BadRequest(
                    "Unknown PostgreSQL text search backend".into(),
                ));
            }
        })
    }
}

impl TextSearchBackend {
    /// Reject backends outside the native P0 path (D-008).
    ///
    /// # Errors
    ///
    /// Returns a config error for unsupported backends.
    pub fn require_supported(self) -> Result<()> {
        if self == Self::Native {
            Ok(())
        } else {
            Err(Error::BadRequest(
                "PostgreSQL text search backend is not supported".into(),
            ))
        }
    }
}
