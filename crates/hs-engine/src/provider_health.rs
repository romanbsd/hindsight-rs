//! Avoid extraction spend while the document embedding backend is unavailable.

use std::{sync::atomic::Ordering, time::Duration};

use hs_core::{Error, Result};

use crate::MemoryEngine;

const EMBEDDINGS_DOWN_DELAY: Duration = Duration::from_secs(60);

impl MemoryEngine {
    /// Before paid extraction, probe only if a real embedding call failed
    /// transiently. A healthy backend incurs no additional requests.
    pub(crate) async fn ensure_embeddings_reachable(&self) -> Result<()> {
        if !self.embeddings_degraded.load(Ordering::Relaxed) {
            return Ok(());
        }
        let result = self
            .embedder
            .embed_documents_owned(vec!["ping".into()])
            .await;
        self.note_embedding_result(&result);
        match result {
            Err(error) if transient_embedding_error(&error) => Err(Error::ProviderDeferred {
                retry_after: EMBEDDINGS_DOWN_DELAY,
                reason: "Embeddings backend is temporarily unavailable".into(),
                source: anyhow::Error::new(error),
            }),
            // A non-transient reply means the backend is reachable. The normal
            // retain surfaces the specific error if its actual inputs fail.
            _ => Ok(()),
        }
    }

    pub(crate) async fn retain_embeddings(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let result = self.embedder.embed_documents_owned(texts).await;
        self.note_embedding_result(&result);
        result.map_err(|error| match error {
            // The failed upstream request belongs to the service. Its HTTP
            // status must not be mistaken for the caller's API input error.
            Error::Rejected { .. } => Error::Other(anyhow::Error::new(error)),
            error => error,
        })
    }

    fn note_embedding_result<T>(&self, result: &Result<T>) {
        self.embeddings_degraded.store(
            result.as_ref().is_err_and(transient_embedding_error),
            Ordering::Relaxed,
        );
    }
}

fn transient_embedding_error(error: &Error) -> bool {
    match error {
        Error::Rejected { status, .. } => *status == 429 || (500..600).contains(status),
        Error::Overloaded(_) | Error::ProviderDeferred { .. } => true,
        Error::Other(error) => error.chain().any(|source| {
            source
                .downcast_ref::<reqwest::Error>()
                .is_some_and(|error| {
                    error.is_connect()
                        || error.is_timeout()
                        || error.is_status()
                            && error.status().is_some_and(|status| {
                                status.is_server_error() || status.as_u16() == 429
                            })
                })
        }),
        _ => false,
    }
}
