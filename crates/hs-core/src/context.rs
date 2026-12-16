use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::{Error, Result, types::OperationId};

/// The origin of an operation, for audit logging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transport {
    #[default]
    Http,
    Mcp,
    System,
}

/// Credentials, tenant scope, and cooperative cancellation for an operation.
// These are independent protocol flags, including for background user requests.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Default)]
pub struct RequestContext {
    pub api_key: Option<String>,
    pub api_key_id: Option<String>,
    pub tenant_id: Option<String>,
    /// PostgreSQL schema. An unset value uses the default schema.
    pub schema: Option<String>,
    pub internal: bool,
    pub mcp_authenticated: bool,
    pub transport: Transport,
    /// Forwarded headers keyed by lowercase header name.
    pub extra_headers: BTreeMap<String, String>,
    pub cancel: CancellationToken,
    pub user_agent: Option<String>,
    pub user_initiated: bool,
    pub sub_operation: bool,
    pub retry_count: u32,
    pub operation_id: Option<OperationId>,
}

impl fmt::Debug for RequestContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RequestContext")
            .field("transport", &self.transport)
            .field("internal", &self.internal)
            .field("operation_id", &self.operation_id)
            .field("retry_count", &self.retry_count)
            .finish_non_exhaustive()
    }
}

impl RequestContext {
    /// Copy the context, sharing its cancellation signal, and apply changes.
    #[must_use]
    pub fn derive(&self, update: impl FnOnce(&mut Self)) -> Self {
        let mut derived = self.clone();
        update(&mut derived);
        derived
    }

    /// Check whether the caller has cancelled the operation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] once the token has been cancelled.
    pub fn check_cancelled(&self) -> Result<()> {
        if self.cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_context_shares_cancellation_and_hides_credentials() {
        let original = RequestContext {
            api_key: Some("sensitive-value".into()),
            ..RequestContext::default()
        };
        let derived = original.derive(|context| context.sub_operation = true);
        assert!(!original.sub_operation);
        assert!(derived.sub_operation);
        assert!(derived.check_cancelled().is_ok());
        original.cancel.cancel();
        assert!(matches!(derived.check_cancelled(), Err(Error::Cancelled)));
        assert!(!format!("{derived:?}").contains("sensitive-value"));
    }
}
