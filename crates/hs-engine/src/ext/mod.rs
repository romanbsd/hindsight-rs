//! Compiled extension interfaces and built-in implementations.
mod defense;
mod tenant;
mod validator;
pub use defense::{
    DefenseDecision, DefenseHit, DefenseInput, MemoryDefense, RegexDefense, ScreenedText,
};
pub(crate) use tenant::{ConfigProvider, TenantRuntime};
pub use tenant::{TenantContext, TenantExtension, built_in_tenant};
pub use validator::{
    BankAccess, MemoryReview, MentalModelCandidate, NoopValidator, OperationValidator, Precheck,
    ReviewedAction, ReviewedFact, Validation, check_write_tags, scoped_filter,
};

use hs_core::Error;
pub(super) fn unsupported(setting: &str) -> Error {
    Error::BadRequest(format!(
        "Python extension configured in HINDSIGHT_API_{setting} is not supported by the Rust server (D-006)"
    ))
}

/// Reject unsupported dynamic extension selectors before startup.
/// # Errors
/// Returns an invalid-extension configuration error.
pub fn validate_extension_settings(
    config: &hs_core::config::HindsightConfig,
) -> hs_core::Result<()> {
    for (name, value) in [
        ("LLM_REQUEST_EXTENSION", &config.llm_request_extension),
        ("MODEL_CALL_EXTENSION", &config.model_call_extension),
        ("HTTP_EXTENSION", &config.http_extension),
        ("MCP_EXTENSION", &config.mcp_extension),
    ] {
        if value.as_deref().is_some_and(|value| !value.is_empty()) {
            return Err(unsupported(name));
        }
    }
    if config
        .operation_validator_extension
        .as_deref()
        .is_some_and(|name| !matches!(name, "" | "noop"))
    {
        return Err(unsupported("OPERATION_VALIDATOR_EXTENSION"));
    }
    if let Some(value) = config.memory_defense_extension.as_deref()
        && !matches!(
            value,
            "" | "regex"
                | "hindsight_api.extensions.builtin.memory_defense_regex:MemoryDefenseRegexExtension"
        )
    {
        return Err(unsupported("MEMORY_DEFENSE_EXTENSION"));
    }
    Ok(())
}

/// Compile-time extension set supplied by a custom Hindsight binary.
#[derive(Default)]
pub struct ExtensionSet {
    pub tenant: Option<std::sync::Arc<dyn TenantExtension>>,
    pub validator: Option<std::sync::Arc<dyn OperationValidator>>,
    pub memory_defense: Option<std::sync::Arc<dyn MemoryDefense>>,
}
