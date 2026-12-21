use std::{
    borrow::Cow,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use hs_core::{
    Error, Result,
    telemetry::{ModelCall, ModelUsage},
};
use serde_json::json;
use tokio::{
    sync::{Mutex, OwnedSemaphorePermit, Semaphore, mpsc, oneshot},
    time::Instant,
};

use super::{Embedder, EmbeddingBatch, ProviderInfo, check_vectors, single_vector};

const QUEUE_CAPACITY: usize = 64;
const QUEUE_KIB: u32 = 64 * 1024;
const CHUNK_BYTES: usize = 16 * 1024 * 1024;
const EMBEDDINGS_DOWN_DELAY: Duration = Duration::from_secs(60);

type Vectors = Vec<Vec<f32>>;

struct Request {
    texts: Vec<String>,
    reply: oneshot::Sender<Result<EmbeddingBatch>>,
    permit: OwnedSemaphorePermit,
}

/// Shares document batches among concurrent callers. Queries bypass the queue.
pub struct CoalescingEmbedder {
    inner: Arc<dyn Embedder>,
    requests: mpsc::Sender<Request>,
    queue_bytes: Arc<Semaphore>,
    chunk_rows: usize,
    degraded: Arc<AtomicBool>,
    probe: Mutex<Option<Instant>>,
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
        let degraded = Arc::new(AtomicBool::new(false));
        runtime.spawn(worker(
            inner.clone(),
            recv,
            max_batch.get(),
            flush,
            degraded.clone(),
        ));
        Ok(Self {
            inner,
            requests,
            queue_bytes: Arc::new(Semaphore::new(QUEUE_KIB as usize)),
            chunk_rows: max_batch.get().saturating_mul(4),
            degraded,
            probe: Mutex::new(None),
        })
    }

    async fn enqueue(&self, texts: Cow<'_, [String]>) -> Result<Vectors> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut trace =
            embedding_call(&self.inner.describe(), "embedding_document", texts.as_ref());
        let count = texts.len();
        // D-059: yield between provider waves so small document calls and recovery
        // probes are not queued behind all the inputs of a bulk retain.
        let plan = chunk_plan(texts.as_ref(), self.chunk_rows);
        let result = if let [(_, kib)] = plan.as_slice() {
            self.enqueue_batch(*kib, || texts.into_owned()).await
        } else {
            match texts {
                Cow::Borrowed(texts) => {
                    self.enqueue_chunks(plan, texts.iter().cloned(), count)
                        .await
                }
                Cow::Owned(texts) => self.enqueue_chunks(plan, texts.into_iter(), count).await,
            }
        };
        record_embedding(&mut trace, &result, count, self.dimension());
        result.map(|batch| batch.vectors)
    }

    async fn enqueue_chunks(
        &self,
        plan: Vec<(usize, u32)>,
        mut texts: impl Iterator<Item = String> + Send,
        count: usize,
    ) -> Result<EmbeddingBatch> {
        let mut result = EmbeddingBatch::unmetered(Vec::with_capacity(count));
        for (rows, kib) in plan {
            let batch = self
                .enqueue_batch(kib, || texts.by_ref().take(rows).collect())
                .await?;
            result.usage.merge(batch.usage);
            result.vectors.extend(batch.vectors);
        }
        Ok(result)
    }

    async fn enqueue_batch(
        &self,
        kib: u32,
        texts: impl FnOnce() -> Vec<String> + Send,
    ) -> Result<EmbeddingBatch> {
        let permit = self
            .queue_bytes
            .clone()
            .acquire_many_owned(kib)
            .await
            .map_err(|_| Error::Cancelled)?;
        let (reply, answer) = oneshot::channel();
        self.requests
            .reserve()
            .await
            .map_err(|_| Error::Cancelled)?
            .send(Request {
                texts: texts(),
                reply,
                permit,
            });
        answer.await.map_err(|_| Error::Cancelled)?
    }
}

fn chunk_plan(texts: &[String], max_rows: usize) -> Vec<(usize, u32)> {
    let mut plan = Vec::new();
    let mut batch = texts;
    while !batch.is_empty() {
        let mut bytes = 0usize;
        let mut count = 0;
        for text in batch.iter().take(max_rows) {
            let next = bytes
                .saturating_add(text.len())
                .saturating_add(size_of::<String>());
            if count > 0 && next > CHUNK_BYTES {
                break;
            }
            count += 1;
            bytes = next;
        }
        // A single oversized caller-owned string is admitted exclusively, preserving
        // the existing accepted input range without cloning it into other chunks.
        let kib = u32::try_from(bytes.div_ceil(1024))
            .unwrap_or(u32::MAX)
            .clamp(1, QUEUE_KIB);
        plan.push((count, kib));
        batch = &batch[count..];
    }
    plan
}

#[async_trait]
impl Embedder for CoalescingEmbedder {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    async fn ensure_documents_reachable(&self) -> Result<()> {
        if !self.degraded.load(Ordering::Acquire) {
            return Ok(());
        }
        // Serialize only recovery probes. Ordinary embeddings continue and can
        // independently establish that this document backend is reachable.
        let mut next_probe = self.probe.lock().await;
        if !self.degraded.load(Ordering::Acquire) {
            *next_probe = None;
            return Ok(());
        }
        if let Some(deadline) = *next_probe
            && let Some(remaining) = deadline.checked_duration_since(Instant::now())
        {
            return Err(embedding_deferred(
                remaining,
                anyhow::anyhow!("Embedding recovery probe is cooling down"),
            ));
        }
        match self.embed_documents_owned(vec!["ping".into()]).await {
            Err(error) if transient_embedding_error(&error) => {
                let delay = match &error {
                    Error::ProviderDeferred { retry_after, .. } => {
                        (*retry_after).max(EMBEDDINGS_DOWN_DELAY)
                    }
                    _ => EMBEDDINGS_DOWN_DELAY,
                };
                *next_probe = Instant::now().checked_add(delay);
                Err(embedding_deferred(delay, anyhow::Error::new(error)))
            }
            Err(Error::Cancelled) => Err(Error::Cancelled),
            _ => {
                *next_probe = None;
                Ok(())
            }
        }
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
    degraded: Arc<AtomicBool>,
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
            permit,
        } = first;
        let weight = |texts: &[String]| {
            texts
                .iter()
                .map(|text| u64::try_from(text.len().max(1)).unwrap_or(u64::MAX))
                .fold(0, u64::saturating_add)
        };
        let mut replies = vec![(batch.len(), weight(&batch), reply, permit)];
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
            replies.push((
                next.texts.len(),
                weight(&next.texts),
                next.reply,
                next.permit,
            ));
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
        if !matches!(&result, Err(Error::Cancelled)) {
            degraded.store(
                result.as_ref().is_err_and(transient_embedding_error),
                Ordering::Release,
            );
        }
        match result {
            Ok(batch) => {
                let total = replies
                    .iter()
                    .map(|(_, weight, _, _)| *weight)
                    .fold(0, u64::saturating_add);
                let mut start = 0u64;
                let mut vectors = batch.vectors.into_iter();
                for (count, weight, reply, _permit) in replies {
                    let end = start.saturating_add(weight);
                    let _ = reply.send(Ok(EmbeddingBatch {
                        vectors: vectors.by_ref().take(count).collect(),
                        usage: batch.usage.share(start, end, total),
                    }));
                    start = end;
                }
            }
            Err(error) if replies.len() == 1 => {
                if let Some((_, _, reply, _permit)) = replies.pop() {
                    let _ = reply.send(Err(error));
                }
            }
            Err(error) => {
                let error = Arc::new(error);
                for (_, _, reply, _permit) in replies {
                    let _ = reply.send(Err(shared_failure(&error)));
                }
            }
        }
    }
}

fn embedding_deferred(retry_after: Duration, source: anyhow::Error) -> Error {
    Error::ProviderDeferred {
        retry_after,
        reason: "Embeddings backend is temporarily unavailable".into(),
        source,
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
                        || error.status().is_some_and(|status| {
                            status.is_server_error() || status.as_u16() == 429
                        })
                })
        }),
        _ => false,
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
