//! File conversion, tenant-local blob storage and attachment retrieval.

pub(crate) mod parsers;

use crate::{
    MemoryEngine,
    retain::{Content, RetainItem, RetainOptions, TimestampArg, UpdateMode},
};
use bytes::Bytes;
use hs_core::{
    Error, QueuedAuthorization, RequestContext, Result,
    config::HindsightConfig,
    types::{AsyncOperation, OperationId},
};
use hs_store::{BankDefaults, DocumentFileFields, NewOperation, PgStore, Schema, StoredAttachment};
use object_store::{ObjectStore, ObjectStoreExt, path::Path};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::Arc};
use uuid::Uuid;

/// A size-checked response whose chunks hold their own buffer permits (D-116).
pub struct Download {
    /// Byte length from the authenticated metadata lookup.
    pub size: usize,
    /// Ordered response data. Dropping the stream prevents subsequent reads.
    pub chunks: std::pin::Pin<Box<dyn futures_util::Stream<Item = Result<Bytes>> + Send>>,
}

struct DownloadChunk {
    data: Bytes,
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
}
impl AsRef<[u8]> for DownloadChunk {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

/// Filename, declared media type, and bytes of one multipart upload.
pub struct UploadedFile {
    pub filename: String,
    pub content_type: String,
    pub data: Vec<u8>,
}

/// Parser precedence is per-file, request-wide, then server fallback chain.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ParserSelection {
    One(String),
    Chain(Vec<String>),
}
impl ParserSelection {
    fn names(self) -> Vec<String> {
        match self {
            Self::One(name) => vec![name],
            Self::Chain(names) => names,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct FileMetadata {
    pub document_id: Option<String>,
    pub context: Option<String>,
    pub metadata: Option<BTreeMap<String, Value>>,
    pub tags: Option<Vec<String>>,
    pub timestamp: Option<String>,
    pub parser: Option<ParserSelection>,
    pub strategy: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct FileRetainRequest {
    pub parser: Option<ParserSelection>,
    pub files_metadata: Option<Vec<FileMetadata>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct FileTask {
    document_id: String,
    storage_key: String,
    #[serde(default)]
    source_byte_size: Option<usize>,
    original_filename: String,
    content_type: String,
    parser: Vec<String>,
    context: Option<String>,
    metadata: Option<BTreeMap<String, String>>,
    tags: Option<Vec<String>>,
    timestamp: Option<String>,
    strategy: Option<String>,
}

impl FileTask {
    fn retain_item(&self, content: String) -> RetainItem {
        RetainItem {
            content: Content::Text(content),
            timestamp: self.timestamp.clone().map_or(TimestampArg::Now, |time| {
                if time == "unset" {
                    TimestampArg::Unset
                } else {
                    TimestampArg::At(time)
                }
            }),
            context: self.context.clone(),
            metadata: self.metadata.clone(),
            document_id: Some(self.document_id.clone()),
            entities: None,
            resolve_entities: true,
            tags: self.tags.clone(),
            observation_scopes: None,
            strategy: self.strategy.clone(),
            update_mode: Some(UpdateMode::Replace),
        }
    }
}

pub use hs_store::file_key_segment as key_segment;
use hs_store::{file_key_prefix as prefix, validate_scoped_file_key as check_key};

/// Deterministic content-addressed key within a document's bank and tenant.
#[must_use]
pub fn attachment_key(schema: &Schema<'_>, bank: &str, document: &str, hash: &str) -> String {
    format!(
        "{}documents/{}/attachments/sha256-{hash}",
        prefix(schema, bank),
        key_segment(document)
    )
}
/// Extract the bank and tenant scope from a generated file key.
/// # Errors
/// Rejects unknown, malformed or cross-tenant paths.
pub fn file_key_bank(schema: &str, key: &str) -> Result<String> {
    let parts: Vec<_> = key.split('/').collect();
    if parts.len() < 5
        || parts[0] != "tenants"
        || parts[1] != schema
        || parts[2] != "banks"
        || parts.iter().any(|part| matches!(*part, "" | "." | ".."))
    {
        return Err(Error::NotFound("File not found".into()));
    }
    let bank = url::form_urlencoded::parse(parts[3].as_bytes())
        .next()
        .map(|(key, _)| key.into_owned())
        .ok_or_else(|| Error::NotFound("File not found".into()))?;
    if key_segment(&bank) != parts[3] {
        return Err(Error::NotFound("File not found".into()));
    }
    Ok(bank)
}

fn config_value<'a>(value: Option<&'a str>, setting: &str) -> Result<&'a str> {
    value
        .filter(|value| !value.is_empty())
        .ok_or_else(|| Error::BadRequest(format!("{setting} is required")))
}

pub(crate) fn cloud_storage(config: &HindsightConfig) -> Result<Option<Arc<dyn ObjectStore>>> {
    use object_store::{
        aws::AmazonS3Builder, azure::MicrosoftAzureBuilder, gcp::GoogleCloudStorageBuilder,
    };
    let backend: Arc<dyn ObjectStore> = match config.file_storage_type.as_str() {
        "native" => return Ok(None),
        "s3" => {
            let mut builder = AmazonS3Builder::from_env().with_bucket_name(config_value(
                config.file_storage_s3_bucket.as_deref(),
                "FILE_STORAGE_S3_BUCKET",
            )?);
            if let Some(region) = &config.file_storage_s3_region {
                builder = builder.with_region(region);
            }
            if let Some(endpoint) = &config.file_storage_s3_endpoint {
                builder = builder
                    .with_endpoint(endpoint)
                    .with_allow_http(endpoint.starts_with("http://"));
            }
            if let Some(key) = &config.file_storage_s3_access_key_id {
                builder = builder.with_access_key_id(key);
            }
            if let Some(key) = &config.file_storage_s3_secret_access_key {
                builder = builder.with_secret_access_key(key);
            }
            Arc::new(builder.build().map_err(storage_error)?)
        }
        "gcs" => {
            let mut builder = GoogleCloudStorageBuilder::from_env().with_bucket_name(config_value(
                config.file_storage_gcs_bucket.as_deref(),
                "FILE_STORAGE_GCS_BUCKET",
            )?);
            if let Some(key) = &config.file_storage_gcs_service_account_key {
                builder = builder.with_service_account_key(key);
            }
            Arc::new(builder.build().map_err(storage_error)?)
        }
        "azure" => {
            let mut builder = MicrosoftAzureBuilder::from_env().with_container_name(config_value(
                config.file_storage_azure_container.as_deref(),
                "FILE_STORAGE_AZURE_CONTAINER",
            )?);
            if let Some(account) = &config.file_storage_azure_account_name {
                builder = builder.with_account(account);
            }
            if let Some(key) = &config.file_storage_azure_account_key {
                builder = builder.with_access_key(key);
            }
            Arc::new(builder.build().map_err(storage_error)?)
        }
        _ => return Err(Error::BadRequest("Unknown FILE_STORAGE_TYPE".into())),
    };
    Ok(Some(backend))
}
pub(crate) fn storage_error(_: object_store::Error) -> Error {
    Error::Upstream("Object storage operation failed".into())
}

async fn read_cloud_file(
    cloud: &dyn ObjectStore,
    key: &str,
    expected: usize,
    ctx: &RequestContext,
) -> Result<Bytes> {
    ctx.check_cancelled()?;
    let result = match cloud.get(&Path::from(key)).await {
        Ok(result) => result,
        Err(object_store::Error::NotFound { .. }) => {
            return Err(Error::NotFound("Attachment bytes are missing".into()));
        }
        Err(error) => return Err(storage_error(error)),
    };
    if usize::try_from(result.meta.size).ok() != Some(expected) {
        return Err(Error::BadRequest(
            "Invalid transfer archive: attachment bytes, document or metadata mismatch".into(),
        ));
    }
    read_cloud_result(result, expected, ctx).await
}

async fn read_cloud_result(
    result: object_store::GetResult,
    expected: usize,
    ctx: &RequestContext,
) -> Result<Bytes> {
    use futures_util::StreamExt as _;
    let mut chunks = result.into_stream();
    let mut bytes = bytes::BytesMut::with_capacity(expected);
    while let Some(chunk) = tokio::select! {
        () = ctx.cancel.cancelled() => return Err(Error::Cancelled),
        chunk = chunks.next() => chunk,
    } {
        let chunk = chunk.map_err(storage_error)?;
        if chunk.len() > expected.saturating_sub(bytes.len()) {
            return Err(Error::BadRequest(
                "Invalid transfer archive: attachment bytes, document or metadata mismatch".into(),
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.len() != expected {
        return Err(Error::BadRequest(
            "Invalid transfer archive: attachment bytes, document or metadata mismatch".into(),
        ));
    }
    Ok(bytes.freeze())
}

async fn load_cloud_files(
    cloud: &dyn ObjectStore,
    requests: &[(&str, usize)],
    ctx: &RequestContext,
) -> Result<Vec<Bytes>> {
    use futures_util::{StreamExt as _, TryStreamExt as _, stream};
    // Collect the lazy futures: a borrowing closure inside the stream would make it non-Send.
    let reads: Vec<_> = requests
        .iter()
        .map(|(key, expected)| read_cloud_file(cloud, key, *expected, ctx))
        .collect();
    let read = stream::iter(reads).buffered(4).try_collect();
    tokio::select! {()=ctx.cancel.cancelled()=>Err(Error::Cancelled),result=read=>result}
}

// Drain every started upload before returning an error; callers can then
// safely clean up the unique keys even after partial provider failure.
pub(crate) async fn put_cloud_files(
    cloud: &dyn ObjectStore,
    files: &[(&str, &Bytes)],
    ctx: &RequestContext,
) -> Result<()> {
    use futures_util::{StreamExt as _, stream};
    let writes: Vec<_> = files
        .iter()
        .map(|(key, data)| async move {
            ctx.check_cancelled()?;
            cloud
                .put(&Path::from(*key), (*data).clone().into())
                .await
                .map_err(storage_error)?;
            Ok::<_, Error>(())
        })
        .collect();
    let mut writes = stream::iter(writes).buffered(4);
    let mut error = None;
    while let Some(result) = writes.next().await {
        if let Err(err) = result {
            error.get_or_insert(err);
        }
    }
    error.map_or(Ok(()), Err)
}

pub(crate) async fn delete_cloud_files(cloud: &dyn ObjectStore, keys: &[String]) -> Result<()> {
    use futures_util::{StreamExt as _, stream};
    let deletes: Vec<_> = keys
        .iter()
        .map(|key| async move {
            match cloud.delete(&Path::from(key.as_str())).await {
                Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
                Err(error) => Err(storage_error(error)),
            }
        })
        .collect();
    let mut deletes = stream::iter(deletes).buffered(4);
    let mut error = None;
    while let Some(result) = deletes.next().await {
        if let Err(err) = result {
            error.get_or_insert(err);
        }
    }
    error.map_or(Ok(()), Err)
}

/// Load transfer attachments in order, deduplicating repeated scoped keys and
/// bounding native batches and remote concurrency by committed object sizes.
/// # Errors
/// Rejects invalid keys, oversized content, missing or corrupt object bytes.
pub(crate) async fn load_transfer_files(
    store: &PgStore,
    schema: &Schema<'_>,
    cloud: Option<&dyn ObjectStore>,
    bank: &str,
    requests: &[(&str, usize)],
    limit: usize,
    ctx: &RequestContext,
) -> Result<Vec<Bytes>> {
    ctx.check_cancelled()?;
    hs_store::validate_file_read_sizes(schema, bank, requests, limit)?;
    let mut unique = BTreeMap::new();
    for (key, size) in requests {
        if unique
            .insert(*key, *size)
            .is_some_and(|prior| prior != *size)
        {
            return Err(Error::BadRequest(
                "Invalid transfer archive: attachment bytes, document or metadata mismatch".into(),
            ));
        }
    }
    let unique = unique.into_iter().collect::<Vec<_>>();
    let bytes = if let Some(cloud) = cloud {
        load_cloud_files(cloud, &unique, ctx).await?
    } else {
        store
            .get_bounded_files(schema, bank, &unique, limit)
            .await?
            .into_iter()
            .map(Bytes::from)
            .collect()
    };
    let by_key: BTreeMap<_, _> = unique.iter().map(|(key, _)| *key).zip(bytes).collect();
    requests
        .iter()
        .map(|(key, _)| {
            by_key
                .get(key)
                .cloned()
                .ok_or_else(|| Error::NotFound("Attachment bytes are missing".into()))
        })
        .collect()
}

impl MemoryEngine {
    pub(crate) async fn cloud_files(&self) -> Result<Option<&Arc<dyn ObjectStore>>> {
        Ok(self
            .file_storage
            .get_or_try_init(|| async { cloud_storage(&self.config) })
            .await?
            .as_ref())
    }

    /// Store one export or transfer file under a fresh, tenant- and bank-scoped key.
    /// # Errors
    /// Propagates file storage and cancellation errors.
    pub async fn store_bank_file(
        &self,
        bank: &str,
        bytes: Vec<u8>,
        filename: &str,
        ctx: &RequestContext,
    ) -> Result<String> {
        ctx.check_cancelled()?;
        let schema = self.schema(ctx)?;
        let key = format!(
            "{}exports/{}/{}",
            prefix(&schema, bank),
            Uuid::new_v4(),
            key_segment(filename)
        );
        self.put_scoped_file(&schema, bank, &key, bytes).await?;
        Ok(key)
    }

    pub(crate) async fn put_scoped_file(
        &self,
        s: &Schema<'_>,
        bank: &str,
        key: &str,
        data: impl Into<Bytes>,
    ) -> Result<()> {
        check_key(s, bank, key)?;
        let data = data.into();
        if let Some(cloud) = self.cloud_files().await? {
            cloud
                .put(&Path::from(key), data.into())
                .await
                .map_err(storage_error)?;
        } else {
            self.store.put_file(s, bank, key, &data).await?;
        }
        Ok(())
    }

    /// Stream an authorized immutable object. Acquire each permit before loading
    /// a slice and release the storage connection before yielding to a slow client.
    /// # Errors
    /// Rejects invalid keys, size mismatches, oversized objects and storage failures.
    pub async fn download_bank_file(
        self: &Arc<Self>,
        bank: &str,
        key: &str,
        expected: Option<i64>,
        ctx: &RequestContext,
    ) -> Result<Option<Download>> {
        use futures_util::{StreamExt, stream};

        ctx.check_cancelled()?;
        let schema = self.schema(ctx)?;
        check_key(&schema, bank, key)?;
        let cloud = self.cloud_files().await?.cloned();
        let path = Path::from(key);
        if expected.is_some_and(|n| !(0..=512 * 1024 * 1024).contains(&n)) {
            return Err(Error::Conflict("Invalid attachment size".into()));
        }
        let Some(size) = self
            .download_size(&schema, key, cloud.as_deref(), &path, expected)
            .await?
        else {
            return Ok(None);
        };
        let total = usize::try_from(size).map_err(anyhow::Error::from)?;
        let chunk_size = usize::try_from(self.config.process_buffer_budget_mb)
            .ok()
            .filter(|n| *n > 0)
            .map_or(8, |n| n.min(8))
            * 1024
            * 1024;
        let engine = self.clone();
        let schema = schema.as_str().to_owned();
        let key = key.to_owned();
        let read = move |offset: usize| {
            let (engine, schema, key, path, cloud) = (
                engine.clone(),
                schema.clone(),
                key.clone(),
                path.clone(),
                cloud.clone(),
            );
            async move {
                let end = (offset + chunk_size).min(total);
                let len = end - offset;
                let permit = engine
                    .reserve_buffers(
                        len,
                        Some(std::time::Duration::from_secs(5)),
                        &RequestContext::default(),
                    )
                    .await?;
                let data = if total == 0 {
                    Bytes::new()
                } else if let Some(cloud) = cloud {
                    cloud
                        .get_range(
                            &path,
                            u64::try_from(offset).map_err(anyhow::Error::from)?
                                ..u64::try_from(end).map_err(anyhow::Error::from)?,
                        )
                        .await
                        .map_err(storage_error)?
                } else {
                    engine
                        .store
                        .native_file_slice(
                            &Schema::new(&schema)?,
                            &key,
                            size,
                            i32::try_from(offset + 1).map_err(anyhow::Error::from)?,
                            i32::try_from(len).map_err(anyhow::Error::from)?,
                        )
                        .await?
                        .into()
                };
                if data.len() != len {
                    return Err(Error::Conflict(
                        "Stored file size changed during download".into(),
                    ));
                }
                Ok(Bytes::from_owner(DownloadChunk {
                    data,
                    _permit: permit,
                }))
            }
        };
        // Resolve first-read failures before committing headers.
        let first =
            tokio::select! {()=ctx.cancel.cancelled()=>return Err(Error::Cancelled),r=read(0)=>r?};
        let rest = stream::iter((chunk_size..total).step_by(chunk_size)).then(read);
        Ok(Some(Download {
            size: total,
            chunks: Box::pin(stream::once(async move { Ok(first) }).chain(rest)),
        }))
    }

    async fn download_size(
        &self,
        schema: &Schema<'_>,
        key: &str,
        cloud: Option<&dyn ObjectStore>,
        path: &Path,
        expected: Option<i64>,
    ) -> Result<Option<i32>> {
        let size = if let Some(cloud) = cloud {
            match cloud.head(path).await {
                Ok(meta) => i32::try_from(meta.size).unwrap_or(i32::MAX),
                Err(object_store::Error::NotFound { .. }) => return Ok(None),
                Err(e) => return Err(storage_error(e)),
            }
        } else {
            let Some(size) = self.store.native_file_size(schema, key).await? else {
                return Ok(None);
            };
            size
        };
        if expected.is_some_and(|n| n != i64::from(size)) {
            return Err(Error::Conflict(
                "Stored attachment size does not match its reference".into(),
            ));
        }
        if size > 512 * 1024 * 1024 {
            return Err(Error::BadRequest(
                "Stored file exceeds the maximum supported size".into(),
            ));
        }

        Ok(Some(size))
    }

    /// Load a bank-scoped blob.
    /// # Errors
    /// Rejects cross-tenant or cross-bank keys and propagates storage errors.
    pub async fn load_bank_file(
        &self,
        bank: &str,
        key: &str,
        ctx: &RequestContext,
    ) -> Result<Option<Vec<u8>>> {
        Ok(self.load_bank_bytes(bank, key, ctx).await?.map(Vec::from))
    }

    pub(crate) async fn load_bank_bytes(
        &self,
        bank: &str,
        key: &str,
        ctx: &RequestContext,
    ) -> Result<Option<Bytes>> {
        self.load_bank_bytes_bounded(bank, key, 512 * 1024 * 1024, ctx)
            .await
    }

    pub(crate) async fn load_bank_bytes_bounded(
        &self,
        bank: &str,
        key: &str,
        limit: usize,
        ctx: &RequestContext,
    ) -> Result<Option<Bytes>> {
        ctx.check_cancelled()?;
        let s = self.schema(ctx)?;
        check_key(&s, bank, key)?;
        if let Some(cloud) = self.cloud_files().await? {
            let path = Path::from(key);
            let result = match tokio::select! {
                () = ctx.cancel.cancelled() => return Err(Error::Cancelled),
                result = cloud.get(&path) => result,
            } {
                Ok(result) => result,
                Err(object_store::Error::NotFound { .. }) => return Ok(None),
                Err(err) => return Err(storage_error(err)),
            };
            // Refuse unexpectedly oversized objects before allocating a body.
            let expected = usize::try_from(result.meta.size)
                .ok()
                .filter(|size| *size <= limit)
                .ok_or_else(|| {
                    Error::BadRequest("Stored file exceeds the maximum supported size".into())
                })?;
            Ok(Some(read_cloud_result(result, expected, ctx).await?))
        } else {
            let limit = i64::try_from(limit)
                .map_err(|_| Error::BadRequest("Invalid file size limit".into()))?;
            tokio::select! {
                () = ctx.cancel.cancelled() => Err(Error::Cancelled),
                result = self.store.get_file_up_to_size(&s, key, limit) => Ok(result?.map(Bytes::from)),
            }
        }
    }

    pub(crate) async fn load_expected_bank_bytes(
        &self,
        bank: &str,
        key: &str,
        expected: i64,
        ctx: &RequestContext,
    ) -> Result<Option<Bytes>> {
        ctx.check_cancelled()?;
        let schema = self.schema(ctx)?;
        check_key(&schema, bank, key)?;
        let size = usize::try_from(expected)
            .ok()
            .filter(|size| *size <= 512 * 1024 * 1024)
            .ok_or_else(|| Error::Conflict("Invalid attachment size".into()))?;
        if let Some(cloud) = self.cloud_files().await? {
            let result = tokio::select! {()=ctx.cancel.cancelled()=>Err(Error::Cancelled),result=read_cloud_file(cloud.as_ref(),key,size,ctx)=>result};
            match result {
                Ok(bytes) => Ok(Some(bytes)),
                Err(Error::NotFound(_)) => Ok(None),
                Err(Error::BadRequest(_)) => Err(Error::Conflict(
                    "Stored attachment size does not match its reference".into(),
                )),
                Err(error) => Err(error),
            }
        } else {
            Ok(self
                .store
                .get_file_of_size(&schema, key, expected)
                .await?
                .map(Bytes::from))
        }
    }

    /// Delete a bank-scoped blob.
    /// # Errors
    /// Rejects invalid keys and propagates storage errors.
    pub async fn delete_bank_file(
        &self,
        bank: &str,
        key: &str,
        ctx: &RequestContext,
    ) -> Result<()> {
        let s = self.schema(ctx)?;
        check_key(&s, bank, key)?;
        if let Some(cloud) = self.cloud_files().await? {
            match cloud.delete(&Path::from(key)).await {
                Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
                Err(err) => return Err(storage_error(err)),
            }
        } else {
            self.store.delete_file(&s, key).await?;
        }
        Ok(())
    }

    /// Queue durable cloud cleanup after reference removal (D-115).
    /// The maintenance worker retries failed or interrupted cleanup independently.
    pub async fn cleanup_unreferenced_files(
        &self,
        bank: &str,
        keys: &[String],
        ctx: &RequestContext,
    ) {
        if keys.is_empty() || self.config.file_storage_type == "native" {
            return;
        }
        let cleanup = async {
            let schema = self.schema(ctx)?;
            // Unpublished staging keys can also come here after a failed prepare.
            // Reference-delete paths already queued their keys atomically.
            hs_store::bank_commit!(self.store, &schema, bank, async |tx| {
                PgStore::queue_cloud_cleanup_in(tx, &schema, bank, keys).await
            })
            .await
        }
        .await;
        if let Err(error) = cleanup {
            tracing::warn!(%error, "Could not schedule unreferenced cloud files");
        }
    }

    async fn process_cloud_cleanup(
        &self,
        schema: &Schema<'_>,
        bank: &str,
        keys: &[String],
        ctx: &RequestContext,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        let cloud = self
            .cloud_files()
            .await?
            .ok_or_else(|| Error::Upstream("Cloud storage unavailable".into()))?;
        self.store
            .process_cloud_cleanup(schema, bank, keys, async |safe: Vec<String>| {
                ctx.check_cancelled()?;
                // Finish every started remote deletion before releasing the bank lock.
                delete_cloud_files(cloud.as_ref(), &safe).await
            })
            .await
    }

    pub(crate) async fn reconcile_cloud_cleanup(
        &self,
        schema: &Schema<'_>,
        ctx: &RequestContext,
    ) -> Result<()> {
        for (bank, keys) in self.store.due_cloud_cleanup(schema).await? {
            for batch in keys.chunks(4) {
                ctx.check_cancelled()?;
                if let Err(error) = self.process_cloud_cleanup(schema, &bank, batch, ctx).await {
                    tracing::warn!(%error,"Cloud object retirement will retry");
                }
            }
        }
        Ok(())
    }

    /// Retrieve bytes of an attachment referenced by a visible committed document.
    /// # Errors
    /// Propagates storage and authorization errors.
    pub async fn retrieve_bank_attachment(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<Option<(StoredAttachment, Vec<u8>)>> {
        let Some((attachment, ctx)) = self.authorized_attachment(bank, id, ctx).await? else {
            return Ok(None);
        };
        let bytes = self
            .load_expected_bank_bytes(bank, &attachment.storage_key, attachment.byte_size, &ctx)
            .await?;
        Ok(bytes.map(|bytes| (attachment, Vec::from(bytes))))
    }

    /// Stream the asset of a visible attachment after checking its recorded size.
    /// # Errors
    /// Propagates access, reference and storage failures.
    pub async fn attachment_download(
        self: &Arc<Self>,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<Option<(StoredAttachment, Download)>> {
        let Some((attachment, ctx)) = self.authorized_attachment(bank, id, ctx).await? else {
            return Ok(None);
        };
        let stream = self
            .download_bank_file(
                bank,
                &attachment.storage_key,
                Some(attachment.byte_size),
                &ctx,
            )
            .await?;
        Ok(stream.map(|data| (attachment, data)))
    }

    async fn authorized_attachment(
        &self,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<Option<(StoredAttachment, RequestContext)>> {
        let mut ctx = self.context(ctx);
        let schema = self.schema(&ctx)?;
        if !ctx
            .resolved_access
            .as_ref()
            .is_some_and(|access| access.covers(&ctx, schema.as_str(), bank, "get_bank_attachment"))
        {
            self.authorize_bank(bank, "get_bank_attachment", false, false, &mut ctx)
                .await?;
        }
        let Some(attachment) = self
            .store
            .bank_attachment(&self.schema(&ctx)?, bank, id, &ctx)
            .await?
        else {
            return Ok(None);
        };
        Ok(Some((attachment, ctx)))
    }

    /// Queue one serialized document retain per upload, with file bytes outside task JSON.
    /// # Errors
    /// Rejects invalid metadata, parser selection, scope, or limits and propagates storage errors.
    pub async fn submit_file_retain(
        &self,
        bank: &str,
        files: Vec<UploadedFile>,
        request: FileRetainRequest,
        ctx: &RequestContext,
    ) -> Result<Vec<OperationId>> {
        ctx.check_cancelled()?;
        let mut ctx = self.context(ctx);
        let s = self.schema(&ctx)?;
        if !ctx
            .resolved_access
            .as_ref()
            .is_some_and(|access| access.covers(&ctx, s.as_str(), bank, "file_retain"))
        {
            let creates = self.store.get_bank_identity(&s, bank).await?.is_none();
            self.authorize_bank(bank, "file_retain", true, creates, &mut ctx)
                .await?;
        }
        let s = self.schema(&ctx)?;
        let jobs = prepare_file_jobs(&self.config, &s, bank, files, request, &ctx)?;
        for job in &jobs {
            self.check_job_buffers(job.data.len())?;
        }
        let cloud = self.cloud_files().await?;
        let keys = jobs.iter().map(|job| job.key.clone()).collect::<Vec<_>>();
        if let Some(cloud) = cloud {
            let uploads = jobs
                .iter()
                .map(|job| (job.key.as_str(), &job.data))
                .collect::<Vec<_>>();
            if let Err(error) = put_cloud_files(cloud.as_ref(), &uploads, &ctx).await {
                if let Err(cleanup) = delete_cloud_files(cloud.as_ref(), &keys).await {
                    tracing::warn!(%cleanup, "Could not clean failed uploads");
                }
                return Err(error);
            }
        }
        let work = jobs
            .iter()
            .map(|job| job.operation.clone())
            .collect::<Vec<_>>();
        let result = hs_store::bank_commit!(self.store, &s, bank, async |tx| {
            ctx.check_cancelled()?;
            let (bank_row, created) = self
                .store
                .ensure_bank_in(tx, &s, bank, &BankDefaults::default())
                .await?;
            for job in &jobs {
                let id = job
                    .operation
                    .serialization_key
                    .as_deref()
                    .ok_or_else(|| Error::BadRequest("Missing upload document ID".into()))?;
                if !PgStore::document_write_visible_in(tx, &s, bank, id, &ctx).await?
                    && PgStore::document_exists_in(tx, &s, bank, id).await?
                {
                    return Err(Error::NotFound("Document not found".into()));
                }
            }
            if cloud.is_none() {
                let files = jobs
                    .iter()
                    .map(|job| (job.key.as_str(), job.data.as_ref()))
                    .collect::<Vec<_>>();
                PgStore::put_files_in(tx, &s, &files).await?;
            }
            let ids = PgStore::insert_operations_in(tx, &s, bank, &work).await?;
            Ok((ids, created.then_some(bank_row.internal_id)))
        })
        .await;
        if result.is_err()
            && let Some(cloud) = cloud
            && let Err(error) = delete_cloud_files(cloud.as_ref(), &keys).await
        {
            tracing::warn!(%error, "Could not clean unqueued uploads");
        }
        let (ids, created) = result?;
        self.apply_default_bank_resources(bank, created, &ctx).await;
        Ok(ids)
    }

    async fn file_conversion_content(
        &self,
        bank: &str,
        op: &AsyncOperation,
        task: &FileTask,
        ctx: &RequestContext,
        complete: bool,
    ) -> Result<(String, Option<String>)> {
        let schema = self.schema(ctx)?;
        let parser = op
            .result_metadata
            .get("parser")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if complete {
            let text = self
                .store
                .get_document(&schema, bank, &task.document_id)
                .await?
                .and_then(|doc| doc.original_text)
                .unwrap_or_default();
            return Ok((text, parser));
        }
        if let Some(key) = op.result_metadata.get("file_conversion_checkpoint") {
            let expected = hs_store::file_conversion_checkpoint_key(&schema, bank, op.operation_id);
            if key.as_str() != Some(&expected) || parser.is_none() {
                return Err(Error::Conflict("Invalid file conversion checkpoint".into()));
            }
            let bytes = self
                .store
                .get_file(&schema, &expected)
                .await?
                .ok_or_else(|| Error::Conflict("Missing converted file checkpoint".into()))?;
            if bytes.len() > parsers::MAX_MARKDOWN {
                return Err(Error::BadRequest(
                    "Converted file checkpoint exceeds the supported size".into(),
                ));
            }
            let text = String::from_utf8(bytes).map_err(anyhow::Error::from)?;
            return Ok((text, parser));
        }
        let claim = ctx
            .worker_claim
            .as_ref()
            .filter(|claim| claim.operation_id == op.operation_id)
            .ok_or(Error::Cancelled)?;
        let bytes = self
            .load_bank_bytes_bounded(
                bank,
                &task.storage_key,
                file_upload_limits(&self.config)?.1,
                ctx,
            )
            .await?
            .ok_or_else(|| Error::NotFound("Uploaded file not found".into()))?;
        let (text, parser) = self
            .convert_file_bytes(
                bytes,
                &task.original_filename,
                &task.content_type,
                &task.parser,
                ctx,
            )
            .await?;
        ctx.check_cancelled()?;
        self.store
            .checkpoint_file_conversion(&schema, bank, claim, &parser, &text)
            .await?;
        Ok((text, Some(parser)))
    }

    /// Convert a queued upload and reuse retain's durable document checkpoints.
    /// # Errors
    /// Returns conversion, authorization, provider and IO errors to worker retry handling.
    pub async fn run_queued_file_retain(
        &self,
        bank: &str,
        op: &AsyncOperation,
        ctx: &RequestContext,
    ) -> Result<Value> {
        if op.bank_id != bank || op.operation_type != "file_convert_retain" {
            return Err(Error::BadRequest("Invalid file retain operation".into()));
        }
        let payload = op
            .task_payload
            .as_ref()
            .ok_or_else(|| Error::BadRequest("Missing file task payload".into()))?;
        let task: FileTask = FileTask::deserialize(payload).map_err(anyhow::Error::from)?;
        let ctx = QueuedAuthorization::worker_context(Some(payload), ctx, op.operation_id, true)?;
        self.operation_trace(bank,"retain",&ctx).scope(Box::pin(async {
        let s = self.schema(&ctx)?;
        // Conversion and retain can be replayed from the source until committed.
        // Once retain completed, no subsequent retry needs to download deleted bytes.
        let complete = op
            .result_metadata
            .get("facts_committed_document_ids")
            .and_then(Value::as_array)
            .is_some_and(|ids| ids.iter().any(|id| id.as_str() == Some(&task.document_id)));
        let opts = RetainOptions {
            operation_id: Some(op.operation_id),
            document_tags: None,
        };
        let mut item = task.retain_item(String::new());
        let replay = if complete {
            self.replay_completed_file_retain(bank, item.clone(), &opts, &ctx)
                .await?
        } else {
            None
        };
        let (result, parser_used) = if let Some(result) = replay {
            (
                result,
                op.result_metadata
                    .get("parser")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            )
        } else {
            let (content,parser)=hs_core::telemetry::OperationTrace::document(Some(&task.document_id),Box::pin(self.file_conversion_content(bank,op,&task,&ctx,complete))).await?;
            item.content = Content::Text(content);
            (
                self.retain_batch(bank, vec![item], opts, &ctx).await?,
                parser,
            )
        };
        self.store
            .set_document_file_fields(
                &s,
                bank,
                &task.document_id,
                DocumentFileFields {
                    key: &task.storage_key,
                    filename: &task.original_filename,
                    mime: &task.content_type,
                },
                self.config.file_delete_after_retain && self.config.file_storage_type == "native",
                &ctx,
            )
            .await?;
        if self.config.file_delete_after_retain && self.config.file_storage_type != "native" {
            self.delete_bank_file(bank, &task.storage_key, &ctx).await?;
        }
        Ok(
            json!({"document_id":task.document_id,"original_filename":task.original_filename,"content_type":task.content_type,"parser":parser_used,"items_count":1,"unit_ids_count":result.unit_ids.iter().map(Vec::len).sum::<usize>()}),
        )
        })).await
    }
}

struct FileJob {
    key: String,
    data: Bytes,
    operation: NewOperation,
}
/// Maximum number of files and total decoded bytes in one upload request.
/// # Errors
/// Returns invalid server configuration.
pub fn file_upload_limits(config: &HindsightConfig) -> Result<(usize, usize)> {
    let count = usize::try_from(config.file_conversion_max_batch_size)
        .map_err(|_| Error::BadRequest("Invalid file upload count limit".into()))?;
    let max = usize::try_from(config.file_conversion_max_batch_size_mb)
        .ok()
        .and_then(|value| value.checked_mul(1024 * 1024))
        .ok_or_else(|| Error::BadRequest("Invalid file upload size limit".into()))?;
    Ok((count, max))
}

fn validate_upload_batch(config: &HindsightConfig, files: &[UploadedFile]) -> Result<()> {
    let (count, max) = file_upload_limits(config)?;
    if files.is_empty() || files.len() > count {
        return Err(Error::BadRequest(format!(
            "Upload between 1 and {count} files"
        )));
    }
    if files
        .iter()
        .try_fold(0usize, |total, file| total.checked_add(file.data.len()))
        .is_none_or(|total| total > max)
    {
        return Err(Error::BadRequest(
            "Total batch size exceeds the configured maximum".into(),
        ));
    }
    Ok(())
}

fn prepare_file_jobs(
    config: &HindsightConfig,
    s: &Schema<'_>,
    bank: &str,
    files: Vec<UploadedFile>,
    request: FileRetainRequest,
    ctx: &RequestContext,
) -> Result<Vec<FileJob>> {
    validate_upload_batch(config, &files)?;
    let metadata = request
        .files_metadata
        .filter(|items| !items.is_empty())
        .unwrap_or_else(|| vec![FileMetadata::default(); files.len()]);
    if metadata.len() != files.len() {
        return Err(Error::BadRequest(
            "files_metadata count must match files count".into(),
        ));
    }
    let defaults = request
        .parser
        .map_or_else(|| config.file_parser.clone(), ParserSelection::names);
    parsers::validate_chain(config, &defaults)?;
    files
        .into_iter()
        .zip(metadata)
        .map(|(file, meta)| {
            let parser = meta
                .parser
                .map_or_else(|| defaults.clone(), ParserSelection::names);
            parsers::validate_chain(config, &parser)?;
            if file.filename.is_empty()
                || file.filename.contains('\0')
                || file.filename.len() > 1024
            {
                return Err(Error::BadRequest("Invalid uploaded filename".into()));
            }
            let document_id = meta
                .document_id
                .unwrap_or_else(|| format!("file_{}", Uuid::new_v4()));
            if document_id.is_empty() || document_id.contains('\0') {
                return Err(Error::BadRequest("Invalid upload document ID".into()));
            }
            let tags = meta.tags.unwrap_or_default();
            crate::ext::check_write_tags(ctx, &tags)?;
            if !hs_store::tags::TagFilter::matches_groups(&ctx.tag_scope, Some(&tags)) {
                return Err(Error::Forbidden(
                    "File tags are outside the caller's scope".into(),
                ));
            }
            let id = Uuid::new_v4();
            let key = format!(
                "{}files/{id}/{}",
                prefix(s, bank),
                key_segment(&file.filename)
            );
            let task = FileTask {
                document_id: document_id.clone(),
                storage_key: key.clone(),
                source_byte_size: Some(file.data.len()),
                original_filename: file.filename,
                content_type: file.content_type,
                parser,
                context: meta.context,
                metadata: meta.metadata.map(|fields| {
                    fields
                        .into_iter()
                        .map(|(key, value)| {
                            (
                                key,
                                value
                                    .as_str()
                                    .map_or_else(|| value.to_string(), str::to_owned),
                            )
                        })
                        .collect()
                }),
                tags: Some(tags),
                timestamp: meta.timestamp,
                strategy: meta.strategy,
            };
            let mut payload = serde_json::to_value(task).map_err(anyhow::Error::from)?;
            payload["type"] = json!("file_convert_retain");
            payload["bank_id"] = json!(bank);
            payload["operation_id"] = json!(id);
            let payload = QueuedAuthorization::attach(ctx, payload)?;
            Ok(FileJob {
                key,
                data: file.data.into(),
                operation: NewOperation {
                    id,
                    operation_type: "file_convert_retain".into(),
                    payload,
                    serialization_key: Some(document_id),
                },
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn mock_transfer_files() -> (
        object_store::throttle::ThrottledStore<object_store::memory::InMemory>,
        Vec<String>,
        Vec<Bytes>,
    ) {
        use object_store::{
            memory::InMemory,
            throttle::{ThrottleConfig, ThrottledStore},
        };
        let backend = InMemory::new();
        let keys = (0..20)
            .map(|i| format!("mock/object-{i}"))
            .collect::<Vec<_>>();
        let data = (0u8..20)
            .map(|i| Bytes::from(vec![i; 64 * 1024]))
            .collect::<Vec<_>>();
        for (key, bytes) in keys.iter().zip(&data) {
            backend
                .put(&Path::from(key.as_str()), bytes.clone().into())
                .await
                .unwrap();
        }
        let backend = ThrottledStore::new(
            backend,
            ThrottleConfig {
                wait_get_per_call: std::time::Duration::from_millis(8),
                ..Default::default()
            },
        );
        (backend, keys, data)
    }

    #[tokio::test]
    async fn transfer_cloud_bytes_match_metadata_and_order() {
        let (backend, keys, data) = mock_transfer_files().await;
        let ctx = RequestContext::internal("tenant");
        let requests = keys
            .iter()
            .zip(&data)
            .map(|(key, bytes)| (key.as_str(), bytes.len()))
            .collect::<Vec<_>>();
        assert_eq!(
            load_cloud_files(&backend, &requests, &ctx).await.unwrap(),
            data
        );
        let wrong = [(keys[0].as_str(), 1)];
        assert!(matches!(
            load_cloud_files(&backend, &wrong, &ctx).await,
            Err(Error::BadRequest(_))
        ));
        assert!(matches!(
            load_cloud_files(&backend, &[("mock/missing", 1)], &ctx).await,
            Err(Error::NotFound(_))
        ));
        ctx.cancel.cancel();
        assert!(matches!(
            load_cloud_files(&backend, &requests, &ctx).await,
            Err(Error::Cancelled)
        ));
    }

    #[tokio::test]
    #[ignore = "paired release cloud upload and cleanup benchmark"]
    async fn benchmark_pass3_cloud_upload_and_cleanup() {
        use object_store::{
            memory::InMemory,
            throttle::{ThrottleConfig, ThrottledStore},
        };
        let store = ThrottledStore::new(
            InMemory::new(),
            ThrottleConfig {
                wait_put_per_call: std::time::Duration::from_millis(8),
                wait_delete_per_call: std::time::Duration::from_millis(8),
                ..Default::default()
            },
        );
        let ctx = RequestContext::internal("tenant");
        let keys = (0..20).map(|i| format!("keys/{i}")).collect::<Vec<_>>();
        let content = (0..20u8)
            .map(|i| Bytes::from(vec![i; 65536]))
            .collect::<Vec<_>>();
        let inputs = keys
            .iter()
            .zip(&content)
            .map(|(key, bytes)| (key.as_str(), bytes))
            .collect::<Vec<_>>();
        let mut write = [Vec::new(), Vec::new()];
        let mut delete = [Vec::new(), Vec::new()];
        for round in 0..7 {
            for variant in [round % 2, 1 - round % 2] {
                let start = std::time::Instant::now();
                if variant == 0 {
                    for (key, bytes) in &inputs {
                        store
                            .put(&Path::from(*key), (*bytes).clone().into())
                            .await
                            .unwrap();
                    }
                } else {
                    put_cloud_files(&store, &inputs, &ctx).await.unwrap();
                }
                let elapsed = start.elapsed().as_secs_f64() * 1000.;
                for (key, bytes) in &inputs {
                    assert_eq!(
                        &store
                            .get(&Path::from(*key))
                            .await
                            .unwrap()
                            .bytes()
                            .await
                            .unwrap(),
                        *bytes
                    );
                }
                let start = std::time::Instant::now();
                if variant == 0 {
                    for key in &keys {
                        store.delete(&Path::from(key.as_str())).await.unwrap();
                    }
                } else {
                    delete_cloud_files(&store, &keys).await.unwrap();
                }
                let removed = start.elapsed().as_secs_f64() * 1000.;
                for key in &keys {
                    assert!(matches!(
                        store.get(&Path::from(key.as_str())).await,
                        Err(object_store::Error::NotFound { .. })
                    ));
                }
                if round > 0 {
                    write[variant].push(elapsed);
                    delete[variant].push(removed);
                }
            }
        }
        for times in write.iter_mut().chain(delete.iter_mut()) {
            times.sort_by(f64::total_cmp);
        }
        assert!(delete_cloud_files(&store, &keys).await.is_ok());
        ctx.cancel.cancel();
        assert!(matches!(
            put_cloud_files(&store, &inputs, &ctx).await,
            Err(Error::Cancelled)
        ));
        println!(
            "PASS3 cloud 20x64KiB PUT {:.3} -> {:.3} ms; DELETE {:.3} -> {:.3} ms",
            write[0][3], write[1][3], delete[0][3], delete[1][3]
        );
    }

    #[tokio::test]
    #[ignore = "paired release mock object-store read benchmark"]
    async fn benchmark_transfer_cloud_reads() {
        let (backend, keys, data) = mock_transfer_files().await;
        let ctx = RequestContext::internal("tenant");
        let requests = keys
            .iter()
            .zip(&data)
            .map(|(key, bytes)| (key.as_str(), bytes.len()))
            .collect::<Vec<_>>();
        let mut times = [Vec::new(), Vec::new()];
        for trial in 0..11 {
            for variant in [trial % 2, 1 - trial % 2] {
                let start = std::time::Instant::now();
                let actual = if variant == 0 {
                    let mut output = Vec::with_capacity(keys.len());
                    for key in &keys {
                        output.push(
                            backend
                                .get(&Path::from(key.as_str()))
                                .await
                                .unwrap()
                                .bytes()
                                .await
                                .unwrap(),
                        );
                    }
                    output
                } else {
                    load_cloud_files(&backend, &requests, &ctx).await.unwrap()
                };
                let elapsed = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(actual, data);
                if trial > 0 {
                    times[variant].push(elapsed);
                }
            }
        }
        for samples in &mut times {
            samples.sort_by(f64::total_cmp);
        }
        println!(
            "20 × 64 KiB object-store reads (8 ms GET delay): {:.3} ms -> {:.3} ms",
            times[0][5], times[1][5]
        );
    }

    #[test]
    fn scoped_object_keys_match_python_segment_encoding() {
        let schema = Schema::new("tenant").unwrap();
        let bank = "a.b/é%";
        let key = attachment_key(&schema, bank, "..", "hash");
        assert_eq!(
            key,
            "tenants/tenant/banks/a%2Eb%2F%C3%A9%25/documents/%2E%2E/attachments/sha256-hash"
        );
        assert_eq!(file_key_bank("tenant", &key).unwrap(), bank);
        assert!(check_key(&schema, bank, &key).is_ok());
        assert!(check_key(&schema, "another-bank", &key).is_err());
        assert!(file_key_bank("other", &key).is_err());
        assert!(file_key_bank("tenant", "tenants/tenant/banks/a/../exports/file").is_err());
    }
}
