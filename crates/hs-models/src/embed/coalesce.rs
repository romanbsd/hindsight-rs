use std::{borrow::Cow, num::NonZeroUsize, sync::Arc, time::Duration};

use async_trait::async_trait;
use hs_core::{Error, Result};
use tokio::{
    sync::{mpsc, oneshot},
    time::Instant,
};

use super::{Embedder, ProviderInfo, check_vectors};

const QUEUE_CAPACITY: usize = 64;

type Vectors = Vec<Vec<f32>>;

struct Request {
    texts: Vec<String>,
    reply: oneshot::Sender<Result<Vectors>>,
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
        let (reply, answer) = oneshot::channel();
        self.requests
            .reserve()
            .await
            .map_err(|_| Error::Cancelled)?
            .send(Request {
                texts: texts.into_owned(),
                reply,
            });
        answer.await.map_err(|_| Error::Cancelled)?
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
        self.inner.embed_query(text).await
    }

    async fn embed_queries(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.inner.embed_queries(texts).await
    }

    fn describe(&self) -> ProviderInfo {
        self.inner.describe()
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
        let mut replies = vec![(batch.len(), reply)];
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
            replies.push((next.texts.len(), next.reply));
            batch.extend(next.texts);
        }
        let count = batch.len();
        let result = embedder
            .embed_documents_owned(batch)
            .await
            .and_then(|vectors| {
                check_vectors(&vectors, count, embedder.dimension())?;
                Ok(vectors)
            });
        match result {
            Ok(vectors) => {
                let mut vectors = vectors.into_iter();
                for (count, reply) in replies {
                    let _ = reply.send(Ok(vectors.by_ref().take(count).collect()));
                }
            }
            Err(error) if replies.len() == 1 => {
                if let Some((_, reply)) = replies.pop() {
                    let _ = reply.send(Err(error));
                }
            }
            Err(error) => {
                let error = Arc::new(error);
                for (_, reply) in replies {
                    let _ = reply.send(Err(shared_failure(&error)));
                }
            }
        }
    }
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
        Error::Cancelled => Error::Cancelled,
        Error::Replan => Error::Replan,
        Error::Db(_) => Error::Db(Box::new(Arc::clone(error))),
        Error::Other(_) => Error::Other(anyhow::Error::new(Arc::clone(error))),
    }
}
