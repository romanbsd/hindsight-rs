//! Shared storage initialization for the server and worker entry points.

use hs_core::{
    Error, Result,
    config::{DEFAULT_EMBEDDING_DIMENSION, HindsightConfig},
};
use hs_store::{PgStore, Schema};

/// Initialize PostgreSQL using the configured embedding dimension or reference default.
///
/// # Errors
///
/// Propagates configuration and storage startup errors.
pub async fn initialize_storage() -> Result<PgStore> {
    let config = HindsightConfig::from_env()?;
    let configured = match config.embeddings_provider.as_str() {
        "openai" | "openrouter" | "requesty" => config.embeddings_openai_dimensions,
        "gemini" => config.embeddings_gemini_output_dimensionality,
        "cohere" => config.embeddings_cohere_output_dimensions,
        "local" => config.embeddings_onnx_dimensions,
        _ => None,
    };
    let dimensions = configured
        .map(usize::try_from)
        .transpose()
        .map_err(|_| Error::BadRequest("Invalid embedding dimension".into()))?
        .unwrap_or(DEFAULT_EMBEDDING_DIMENSION);
    PgStore::start(&config, &Schema::public(), dimensions).await
}
