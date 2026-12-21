//! Avoid extraction spend while the shared document embedding backend is unavailable.

use hs_core::{Error, Result};

use crate::MemoryEngine;

impl MemoryEngine {
    pub(crate) async fn ensure_embeddings_reachable(&self) -> Result<()> {
        self.embedder.ensure_documents_reachable().await
    }

    pub(crate) async fn retain_embeddings(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        self.embedder
            .embed_documents_owned(texts)
            .await
            .map_err(|error| match error {
                // The failed upstream request belongs to the service. Its HTTP
                // status must not be mistaken for the caller's API input error.
                Error::Rejected { .. } => Error::Other(anyhow::Error::new(error)),
                error => error,
            })
    }
}
