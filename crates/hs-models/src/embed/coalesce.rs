use std::{borrow::Cow, num::NonZeroUsize, sync::Arc, time::Duration};

use async_trait::async_trait;
use hs_core::{
    Error, Result,
    telemetry::{ModelCall, ModelUsage},
};
use serde_json::json;
use tokio::{
    sync::{mpsc, oneshot},
    time::Instant,
};

use super::{Embedder, EmbeddingBatch, ProviderInfo, check_vectors, single_vector};

const QUEUE_CAPACITY: usize = 64;

type Vectors = Vec<Vec<f32>>;

struct Request {
    texts: Vec<String>,
    reply: oneshot::Sender<Result<EmbeddingBatch>>,
}

/// Shares document batches among concurrent callers. Queries bypass the queue.
pub struct CoalescingEmbedder {
    inner: Arc<dyn Embedder>,
    requests: mpsc::Sender<Request>,
}

impl CoalescingEmbedder {
    /// Start a bounded document batching worker on the current Tokio runtime.
    ///
    /// # Errors
    ///
    /// Requires a running Tokio runtime.
    pub fn new(inner: Arc<dyn Embedder>, max_batch: NonZeroUsize, flush: Duration) -> Result<Self> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|_| {
            Error::BadRequest("Embedding coalescing requires a Tokio runtime".into())
        })?;
        let (requests, recv) = mpsc::channel(QUEUE_CAPACITY);
        runtime.spawn(worker(inner.clone(), recv, max_batch.get(), flush));
        Ok(Self { inner, requests })
    }

    async fn enqueue(&self, texts: Cow<'_, [String]>) -> Result<Vectors> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut trace =
            embedding_call(&self.inner.describe(), "embedding_document", texts.as_ref());
        let count = texts.len();
        let (reply, answer) = oneshot::channel();
        self.requests
            .reserve()
            .await
            .map_err(|_| Error::Cancelled)?
            .send(Request {
                texts: texts.into_owned(),
                reply,
            });
        let result = answer.await.map_err(|_| Error::Cancelled)?;
        record_embedding(&mut trace, &result, count, self.dimension());
        result.map(|batch| batch.vectors)
    }
}

#[async_trait]
impl Embedder for CoalescingEmbedder {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    async fn embed_documents(&self, texts: &[String]) -> Result<Vectors> {
        self.enqueue(Cow::Borrowed(texts)).await
    }

    async fn embed_documents_owned(&self, texts: Vec<String>) -> Result<Vectors> {
        self.enqueue(Cow::Owned(texts)).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let texts = [text.to_owned()];
        let mut trace = embedding_call(&self.inner.describe_query(), "embedding_query", &texts);
        let result = self.inner.embed_query_metered(text).await;
        record_embedding(&mut trace, &result, 1, self.dimension());
        single_vector(result?.vectors)
    }

    async fn embed_queries(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut trace = embedding_call(&self.inner.describe_query(), "embedding_query", texts);
        let result = self.inner.embed_queries_metered(texts).await;
        record_embedding(&mut trace, &result, texts.len(), self.dimension());
        result.map(|batch| batch.vectors)
    }

    fn describe(&self) -> ProviderInfo {
        self.inner.describe()
    }
    fn describe_query(&self) -> ProviderInfo {
        self.inner.describe_query()
    }
}

async fn worker(
    embedder: Arc<dyn Embedder>,
    mut queue: mpsc::Receiver<Request>,
    max_batch: usize,
    flush: Duration,
) {
    let mut pending = None;
    loop {
        let first = if let Some(pending) = pending.take() {
            pending
        } else if let Some(first) = queue.recv().await {
            first
        } else {
            break;
        };
        if first.reply.is_closed() {
            continue;
        }
        let deadline = Instant::now() + flush.min(Duration::from_secs(1));
        let Request {
            texts: mut batch,
            reply,
        } = first;
        let weight = |texts: &[String]| {
            texts
                .iter()
                .map(|text| u64::try_from(text.len().max(1)).unwrap_or(u64::MAX))
                .fold(0, u64::saturating_add)
        };
        let mut replies = vec![(batch.len(), weight(&batch), reply)];
        while batch.len() < max_batch {
            let Ok(Some(next)) = tokio::time::timeout_at(deadline, queue.recv()).await else {
                break;
            };
            if next.reply.is_closed() {
                continue;
            }
            if next.texts.len() > max_batch - batch.len() {
                pending = Some(next);
                break;
            }
            replies.push((next.texts.len(), weight(&next.texts), next.reply));
            batch.extend(next.texts);
        }
        let count = batch.len();
        let result = embedder
            .embed_documents_metered(batch)
            .await
            .and_then(|vectors| {
                check_vectors(&vectors.vectors, count, embedder.dimension())?;
                Ok(vectors)
            });
        match result {
            Ok(batch) => {
                let total = replies
                    .iter()
                    .map(|(_, weight, _)| *weight)
                    .fold(0, u64::saturating_add);
                let mut start = 0u64;
                let mut vectors = batch.vectors.into_iter();
                for (count, weight, reply) in replies {
                    let end = start.saturating_add(weight);
                    let _ = reply.send(Ok(EmbeddingBatch {
                        vectors: vectors.by_ref().take(count).collect(),
                        usage: batch.usage.share(start, end, total),
                    }));
                    start = end;
                }
            }
            Err(error) if replies.len() == 1 => {
                if let Some((_, _, reply)) = replies.pop() {
                    let _ = reply.send(Err(error));
                }
            }
            Err(error) => {
                let error = Arc::new(error);
                for (_, _, reply) in replies {
                    let _ = reply.send(Err(shared_failure(&error)));
                }
            }
        }
    }
}

/// Capture bounded logical embedding inputs for telemetry, including admin jobs.
pub fn embedding_call<T: AsRef<str>>(info: &ProviderInfo, scope: &str, texts: &[T]) -> ModelCall {
    let mut call = ModelCall::start(scope, info.provider, &info.model, Some(texts.len()));
    call.capture_input(|limit| {
        let mut remaining = limit.saturating_add(1);
        let mut limited = Vec::new();
        for text in texts {
            let text = text.as_ref();
            let end = text
                .char_indices()
                .nth(remaining)
                .map_or(text.len(), |(end, _)| end);
            let part = &text[..end];
            limited.push(part);
            remaining = remaining.saturating_sub(part.chars().count());
            if remaining == 0 {
                break;
            }
        }
        json!({"texts":limited})
    });
    call
}
fn record_embedding(
    call: &mut ModelCall,
    result: &Result<EmbeddingBatch>,
    count: usize,
    dimension: usize,
) {
    let usage = result
        .as_ref()
        .map_or_else(|_| ModelUsage::default(), |batch| batch.usage);
    call.finish(
        result.is_ok(),
        usage,
        |_| json!({"count":count,"dimension":dimension}),
    );
}

// D-059: callers of a shared batch receive the same failure classification.
fn shared_failure(error: &Arc<Error>) -> Error {
    match error.as_ref() {
        Error::NotFound(message) => Error::NotFound(message.clone()),
        Error::BadRequest(message) => Error::BadRequest(message.clone()),
        Error::Validation(value) => Error::Validation(value.clone()),
        Error::Conflict(message) => Error::Conflict(message.clone()),
        Error::Gone(message) => Error::Gone(message.clone()),
        Error::Unauthorized(message, headers) => {
            Error::Unauthorized(message.clone(), headers.clone())
        }
        Error::Forbidden(message) => Error::Forbidden(message.clone()),
        Error::Rejected { status, reason } => Error::Rejected {
            status: *status,
            reason: reason.clone(),
        },
        Error::Overloaded(message) => Error::Overloaded(message.clone()),
        Error::Upstream(message) => Error::Upstream(message.clone()),
        Error::ProviderContentPolicy => Error::ProviderContentPolicy,
        Error::ProviderAuth { status, .. } => Error::ProviderAuth {
            status: *status,
            source: anyhow::Error::new(Arc::clone(error)),
        },
        Error::ProviderDeferred {
            retry_after,
            reason,
            ..
        } => Error::ProviderDeferred {
            retry_after: *retry_after,
            reason: reason.clone(),
            source: anyhow::Error::new(Arc::clone(error)),
        },
        Error::Cancelled => Error::Cancelled,
        Error::Replan => Error::Replan,
        Error::Db(_) => Error::Db(Box::new(Arc::clone(error))),
        Error::Other(_) => Error::Other(anyhow::Error::new(Arc::clone(error))),
    }
}
