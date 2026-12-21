//! Document and query embeddings with a validated vector dimension.

mod coalesce;
mod remote;

use std::sync::Arc;

use async_trait::async_trait;
use hs_core::telemetry::ModelUsage;
use hs_core::{Error, Result, config::HindsightConfig};

pub use coalesce::{CoalescingEmbedder, embedding_call};
pub use remote::decode_indexed_vectors;

/// Document embedding model used to identify a stored vector space.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProviderInfo {
    pub provider: &'static str,
    pub model: String,
    pub dimension: usize,
}

/// Embeddings together with counts reported by the provider.
pub struct EmbeddingBatch {
    pub vectors: Vec<Vec<f32>>,
    pub usage: ModelUsage,
}
impl EmbeddingBatch {
    pub(crate) fn unmetered(vectors: Vec<Vec<f32>>) -> Self {
        Self {
            vectors,
            usage: ModelUsage::default(),
        }
    }
}

impl ProviderInfo {
    /// Stable identity of the passage model, matching Python's re-embed guard.
    #[must_use]
    pub fn storage_model_id(&self) -> String {
        format!("{}:{}:{}", self.provider, self.model, self.dimension)
    }
}

/// A single vector space shared by indexed documents and search queries.
#[async_trait]
pub trait Embedder: Send + Sync {
    fn dimension(&self) -> usize;
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Check a known document-provider outage before starting paid extraction.
    /// # Errors
    /// Returns a deferral when a previously degraded provider is still unavailable.
    async fn ensure_documents_reachable(&self) -> Result<()> {
        Ok(())
    }

    /// Embed an owned batch so a backend can move it into a worker.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::embed_documents`].
    async fn embed_documents_owned(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        self.embed_documents(&texts).await
    }

    /// Preserve provider usage when available without requiring it from custom backends.
    /// # Errors
    /// Propagates embedding failures.
    async fn embed_documents_metered(&self, texts: Vec<String>) -> Result<EmbeddingBatch> {
        self.embed_documents_owned(texts)
            .await
            .map(EmbeddingBatch::unmetered)
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>>;

    /// Single metered query; custom providers can keep their existing implementation.
    /// # Errors
    /// Propagates embedding failures.
    async fn embed_query_metered(&self, text: &str) -> Result<EmbeddingBatch> {
        self.embed_query(text)
            .await
            .map(|vector| EmbeddingBatch::unmetered(vec![vector]))
    }

    /// Embed a batch using the query role, preserving input order.
    /// # Errors
    /// Propagates provider and vector validation failures.
    async fn embed_queries(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        use futures_util::{StreamExt, stream::FuturesOrdered};
        let mut vectors = Vec::with_capacity(texts.len());
        let mut texts = texts.iter();
        let mut pending = FuturesOrdered::new();
        for text in texts.by_ref().take(4) {
            pending.push_back(self.embed_query(text));
        }
        while let Some(vector) = pending.next().await {
            vectors.push(vector?);
            if let Some(text) = texts.next() {
                pending.push_back(self.embed_query(text));
            }
        }
        Ok(vectors)
    }

    /// Metered query batch, including provider-reported usage where available.
    /// # Errors
    /// Propagates embedding failures.
    async fn embed_queries_metered(&self, texts: &[String]) -> Result<EmbeddingBatch> {
        self.embed_queries(texts)
            .await
            .map(EmbeddingBatch::unmetered)
    }

    fn describe(&self) -> ProviderInfo;
    fn describe_query(&self) -> ProviderInfo {
        self.describe()
    }
}

/// L2-normalize a finite vector in place, preserving a zero vector.
pub fn normalize_vector(vector: &mut [f32]) {
    let norm = vector
        .iter()
        .map(|&coordinate| f64::from(coordinate).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        for coordinate in vector {
            // The magnitude of a normalized finite coordinate is at most one.
            #[allow(clippy::cast_possible_truncation)]
            let normalized = (f64::from(*coordinate) / norm) as f32;
            *coordinate = normalized;
        }
    }
}

/// Open a configured embedding provider and verify its dimension at startup.
///
/// # Errors
///
/// Returns configuration, initialization or upstream validation errors.
pub async fn from_config(config: &HindsightConfig) -> Result<Arc<dyn Embedder>> {
    let provider = config.embeddings_provider.trim();
    if matches!(provider, "local" | "onnx") {
        #[cfg(feature = "local-models")]
        return crate::local::embedder(config).await;
        #[cfg(not(feature = "local-models"))]
        return Err(Error::BadRequest(
            "Local embeddings require the hs-models/local-models feature".into(),
        ));
    }
    Ok(Arc::new(
        remote::RemoteEmbedder::open(config, provider).await?,
    ))
}

/// Validate the count, dimension and finite coordinates of an embedding response.
///
/// # Errors
/// Returns an upstream error if the response cannot represent the requested inputs.
pub fn check_vectors(vectors: &[Vec<f32>], inputs: usize, dimension: usize) -> Result<()> {
    if vectors.len() != inputs {
        return Err(Error::Upstream(format!(
            "Embedding response contained {} vectors for {inputs} inputs",
            vectors.len()
        )));
    }
    for vector in vectors {
        if dimension == 0 || vector.len() != dimension {
            return Err(Error::Upstream(format!(
                "Embedding width mismatch. Expected {dimension}, received {}",
                vector.len()
            )));
        }
        if !vector.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(Error::Upstream(
                "Embedding vector contains a non-finite coordinate".into(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn single_vector(vectors: Vec<Vec<f32>>) -> Result<Vec<f32>> {
    if vectors.len() != 1 {
        return Err(Error::Upstream("Expected one embedding vector".into()));
    }
    vectors
        .into_iter()
        .next()
        .ok_or_else(|| Error::Upstream("Missing embedding vector".into()))
}
