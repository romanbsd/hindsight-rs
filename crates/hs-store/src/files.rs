//! Tenant-local file storage and document-owned attachment records.

use hs_core::{Error, RequestContext, Result};
use serde::{Deserialize, Serialize};
use sqlx::Connection as _;

use crate::{PgStore, PgTx, Schema, db, tags::TagFilter};

/// Encode a storage key segment using the reference's dot and separator escaping.
#[must_use]
pub fn file_key_segment(value: &str) -> String {
    use std::fmt::Write;
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || b"-_~".contains(&byte) {
            encoded.push(char::from(byte));
        } else {
            let _ = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

/// Prefix shared by a bank's native and cloud objects.
#[must_use]
pub fn file_key_prefix(schema: &Schema<'_>, bank: &str) -> String {
    format!(
        "tenants/{}/banks/{}/",
        schema.as_str(),
        file_key_segment(bank)
    )
}

/// Validate a key before using it with the selected tenant and bank.
/// # Errors
/// Rejects malformed or cross-scope keys.
pub fn validate_scoped_file_key(schema: &Schema<'_>, bank: &str, key: &str) -> Result<()> {
    if !key.starts_with(&file_key_prefix(schema, bank))
        || key.split('/').any(|part| matches!(part, "" | "." | ".."))
    {
        return Err(Error::NotFound("File not found".into()));
    }
    Ok(())
}

/// Reject cross-scope requests and declared sizes exceeding a transfer budget.
/// # Errors
/// Returns invalid keys or an exceeded aggregate limit.
pub fn validate_file_read_sizes(
    schema: &Schema<'_>,
    bank: &str,
    requests: &[(&str, usize)],
    limit: usize,
) -> Result<()> {
    let mut remaining = limit;
    for (key, size) in requests {
        validate_scoped_file_key(schema, bank, key)?;
        remaining = remaining
            .checked_sub(*size)
            .ok_or_else(|| Error::BadRequest("Transfer attachments exceed 128 MiB".into()))?;
    }
    Ok(())
}

/// Internal native checkpoint key, separate from the source upload's filename.
#[must_use]
pub fn file_conversion_checkpoint_key(
    schema: &Schema<'_>,
    bank: &str,
    operation: uuid::Uuid,
) -> String {
    format!(
        "{}file-conversions/{operation}/markdown",
        file_key_prefix(schema, bank)
    )
}

/// A document-scoped attachment reference. Raw bytes live separately.
#[derive(Clone, Debug, Serialize, Deserialize, sqlx::FromRow)]
pub struct StoredAttachment {
    pub bank_id: String,
    pub document_id: String,
    pub attachment_hash: String,
    pub short_id: String,
    pub media_type: String,
    pub byte_size: i64,
    pub storage_key: String,
    pub kind: String,
    pub filename: Option<String>,
}

/// Existing state of an incoming content-addressed attachment under a bank commit lock.
#[derive(sqlx::FromRow)]
pub struct AttachmentWriteState {
    pub proposed_key: String,
    pub storage_key: String,
    pub reference_exists: bool,
    pub native_blob_exists: bool,
    collision: bool,
}

/// Metadata retained with the converted document.
pub struct DocumentFileFields<'a> {
    pub key: &'a str,
    pub filename: &'a str,
    pub mime: &'a str,
}

const COLUMNS: &str =
    "bank_id,document_id,attachment_hash,short_id,media_type,byte_size,storage_key,kind,filename";

fn attachment_records() -> String {
    format!(
        "SELECT {COLUMNS} FROM jsonb_to_recordset($1::jsonb) AS incoming(bank_id text,document_id text,attachment_hash text,short_id text,media_type text,byte_size bigint,storage_key text,kind text,filename text)"
    )
}

// Native reads and writes use the same row and byte bounds, including a
// single object larger than the preferred batch budget.
fn blob_batch_len<T>(remaining: &[T], size: impl Fn(&T) -> usize) -> usize {
    let mut bytes = 0usize;
    let mut count = 0;
    for item in remaining.iter().take(128) {
        let next = bytes.saturating_add(size(item));
        if count > 0 && next > 32 * 1024 * 1024 {
            break;
        }
        bytes = next;
        count += 1;
    }
    count
}

impl PgStore {
    /// Store a tenant-local blob inside an ongoing operation transaction.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn put_file_in(tx: &mut PgTx, s: &Schema<'_>, key: &str, bytes: &[u8]) -> Result<()> {
        Self::put_files_in(tx, s, &[(key, bytes)]).await
    }

    /// Insert immutable blobs in bounded batches without resending existing keys.
    /// The caller holds the appropriate bank lock and identifies missing keys first.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn put_files_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        files: &[(&str, &[u8])],
    ) -> Result<()> {
        let mut remaining = files;
        while !remaining.is_empty() {
            let count = blob_batch_len(remaining, |(_, data)| data.len());
            let (batch, rest) = remaining.split_at(count);
            let mut query = sqlx::QueryBuilder::new(format!(
                "INSERT INTO {} (storage_key,data) ",
                s.qualify("file_storage")
            ));
            query
                .push_values(batch, |mut row, (key, data)| {
                    row.push_bind(*key).push_bind(*data);
                })
                .push(" ON CONFLICT(storage_key) DO NOTHING");
            query.build().execute(&mut **tx).await.map_err(db)?;
            remaining = rest;
        }
        Ok(())
    }

    /// Store a native file under a bank-scoped key.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn put_file(
        &self,
        s: &Schema<'_>,
        bank: &str,
        key: &str,
        bytes: &[u8],
    ) -> Result<()> {
        crate::bank_commit!(self, s, bank, async |tx| {
            Self::put_file_in(tx, s, key, bytes).await
        })
        .await
    }

    /// Load a native file from this schema.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn get_file(&self, s: &Schema<'_>, key: &str) -> Result<Option<Vec<u8>>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT data FROM {} WHERE storage_key=$1",
            s.qualify("file_storage")
        )))
        .bind(key)
        .fetch_optional(&mut *self.acquire().await?)
        .await
        .map_err(db)
    }

    /// Read one referenced blob without transferring a body of the wrong size.
    /// # Errors
    /// Returns a conflict for a size mismatch or propagates database errors.
    pub async fn get_file_of_size(
        &self,
        s: &Schema<'_>,
        key: &str,
        size: i64,
    ) -> Result<Option<Vec<u8>>> {
        self.get_file_matching_size(s, key, size, true).await
    }

    /// Get the native byte length without fetching the TOAST payload.
    /// # Errors
    /// Propagates storage errors.
    pub async fn native_file_size(&self, s: &Schema<'_>, key: &str) -> Result<Option<i32>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT octet_length(data) FROM {} WHERE storage_key=$1",
            s.qualify("file_storage")
        )))
        .bind(key)
        .fetch_optional(&mut *self.acquire().await?)
        .await
        .map_err(db)
    }

    /// Read a slice of an immutable blob using the size checked at admission.
    /// # Errors
    /// Rejects a changed or retired object and propagates database errors.
    pub async fn native_file_slice(
        &self,
        s: &Schema<'_>,
        key: &str,
        size: i32,
        start: i32,
        len: i32,
    ) -> Result<Vec<u8>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT substr(data,$3,$4) FROM {} WHERE storage_key=$1 AND octet_length(data)=$2",
            s.qualify("file_storage")
        )))
        .bind(key)
        .bind(size)
        .bind(start)
        .bind(len)
        .fetch_optional(&mut *self.acquire().await?)
        .await
        .map_err(db)?
        .ok_or_else(|| Error::Conflict("Stored file changed during download".into()))
    }

    /// Read a native file only when its byte length is within the supplied limit.
    /// # Errors
    /// Rejects oversized files and propagates database errors.
    pub async fn get_file_up_to_size(
        &self,
        s: &Schema<'_>,
        key: &str,
        size: i64,
    ) -> Result<Option<Vec<u8>>> {
        self.get_file_matching_size(s, key, size, false).await
    }

    async fn get_file_matching_size(
        &self,
        s: &Schema<'_>,
        key: &str,
        size: i64,
        exact: bool,
    ) -> Result<Option<Vec<u8>>> {
        let row: Option<Option<Vec<u8>>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT CASE WHEN CASE WHEN $3 THEN octet_length(data)=$2 ELSE octet_length(data)<=$2 END THEN data END FROM {} WHERE storage_key=$1",
            s.qualify("file_storage")
        )))
        .bind(key)
        .bind(size)
        .bind(exact)
        .fetch_optional(&mut *self.acquire().await?)
        .await
        .map_err(db)?;
        match row {
            None => Ok(None),
            Some(Some(data)) => Ok(Some(data)),
            Some(None) if exact => Err(Error::Conflict(
                "Stored attachment size does not match its reference".into(),
            )),
            Some(None) => Err(Error::BadRequest(
                "Stored file exceeds the maximum supported size".into(),
            )),
        }
    }

    /// Read immutable native files in bounded batches, in request order.
    /// The supplied committed sizes bound the bytes selected by SQL even if a
    /// row is corrupt; mismatched/missing objects fail without returning bytes.
    /// # Errors
    /// Rejects unscoped or oversized requests and propagates database failures.
    pub async fn get_bounded_files(
        &self,
        s: &Schema<'_>,
        bank: &str,
        requests: &[(&str, usize)],
        limit: usize,
    ) -> Result<Vec<Vec<u8>>> {
        validate_file_read_sizes(s, bank, requests, limit)?;
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.acquire().await?;
        let mut tx = conn
            .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(db)?;
        let mut output = Vec::with_capacity(requests.len());
        let table = s.qualify("file_storage");
        let query = format!(
            "SELECT f.storage_key IS NOT NULL,
            CASE WHEN octet_length(f.data)=r.size THEN f.data END
            FROM unnest($1::text[],$2::bigint[]) WITH ORDINALITY r(key,size,position)
            LEFT JOIN {table} f ON f.storage_key=r.key ORDER BY r.position"
        );
        let mut remaining = requests;
        while !remaining.is_empty() {
            let count = blob_batch_len(remaining, |(_, size)| *size);
            let (batch, rest) = remaining.split_at(count);
            let keys: Vec<_> = batch.iter().map(|(key, _)| *key).collect();
            let sizes: Vec<_> = batch
                .iter()
                .map(|(_, size)| i64::try_from(*size).map_err(anyhow::Error::from))
                .collect::<std::result::Result<_, _>>()?;
            let rows: Vec<(bool, Option<Vec<u8>>)> =
                sqlx::query_as(sqlx::AssertSqlSafe(query.clone()))
                    .bind(keys)
                    .bind(sizes)
                    .fetch_all(&mut *tx)
                    .await
                    .map_err(db)?;
            for (present, data) in rows {
                if !present {
                    return Err(Error::NotFound("Attachment bytes are missing".into()));
                }
                output.push(data.ok_or_else(|| {
                    Error::BadRequest(
                        "Invalid transfer archive: attachment bytes, document or metadata mismatch"
                            .into(),
                    )
                })?);
            }
            remaining = rest;
        }
        tx.commit().await.map_err(db)?;
        Ok(output)
    }

    /// Delete a native file from this schema.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn delete_file(&self, s: &Schema<'_>, key: &str) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE storage_key=$1",
            s.qualify("file_storage")
        )))
        .bind(key)
        .execute(&mut *self.acquire().await?)
        .await
        .map_err(db)?;
        Ok(())
    }

    /// Resolve incoming keys in one query, checking both stored and in-batch short-ID collisions.
    /// Must run under the same bank lock as any subsequent attachment write.
    /// # Errors
    /// Rejects short ID collisions and propagates database errors.
    pub async fn attachment_write_states_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        attachments: &[&StoredAttachment],
    ) -> Result<Vec<AttachmentWriteState>> {
        if attachments.is_empty() {
            return Ok(Vec::new());
        }
        let table = s.qualify("attachments");
        let incoming = attachment_records();
        let rows:Vec<AttachmentWriteState> = sqlx::query_as(sqlx::AssertSqlSafe(format!("WITH incoming AS ({incoming})
            SELECT i.storage_key AS proposed_key, coalesce(a.storage_key,i.storage_key) AS storage_key,
              a.bank_id IS NOT NULL AS reference_exists,
              EXISTS(SELECT 1 FROM {} f WHERE f.storage_key=coalesce(a.storage_key,i.storage_key)) AS native_blob_exists,
              (EXISTS(SELECT 1 FROM {table} conflicting WHERE conflicting.bank_id=i.bank_id AND conflicting.short_id=i.short_id AND conflicting.attachment_hash<>i.attachment_hash)
               OR EXISTS(SELECT 1 FROM incoming conflicting WHERE conflicting.bank_id=i.bank_id AND conflicting.short_id=i.short_id AND conflicting.attachment_hash<>i.attachment_hash)) AS collision
            FROM incoming i LEFT JOIN {table} a ON a.bank_id=i.bank_id AND a.document_id=i.document_id AND a.attachment_hash=i.attachment_hash",
            s.qualify("file_storage"))))
            .bind(sqlx::types::Json(attachments)).fetch_all(&mut **tx).await.map_err(db)?;
        if rows.iter().any(|row| row.collision) {
            return Err(Error::Conflict("Attachment short ID collision".into()));
        }
        Ok(rows)
    }

    /// Insert previously collision-checked references under the same bank lock.
    /// # Errors
    /// Propagates database errors.
    pub async fn insert_attachment_records_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        attachments: &[&StoredAttachment],
    ) -> Result<()> {
        if !attachments.is_empty() {
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {} ({COLUMNS}) {} ON CONFLICT(bank_id,document_id,attachment_hash) DO NOTHING",
                s.qualify("attachments"),attachment_records())))
                .bind(sqlx::types::Json(attachments)).execute(&mut **tx).await.map_err(db)?;
        }
        Ok(())
    }

    /// Attachment references associated with this document.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn document_attachments(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
    ) -> Result<Vec<StoredAttachment>> {
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT {COLUMNS} FROM {} WHERE bank_id=$1 AND document_id=$2 ORDER BY short_id",
            s.qualify("attachments")
        )))
        .bind(bank)
        .bind(document)
        .fetch_all(&mut *self.acquire().await?)
        .await
        .map_err(db)
    }

    /// Load only the referenced IDs for extraction, avoiding unrelated document attachment metadata.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn document_attachments_by_id(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        ids: &[String],
    ) -> Result<Vec<StoredAttachment>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT {COLUMNS} FROM {} WHERE bank_id=$1 AND document_id=$2 AND short_id=ANY($3)",
            s.qualify("attachments")
        )))
        .bind(bank)
        .bind(document)
        .bind(ids)
        .fetch_all(&mut *self.acquire().await?)
        .await
        .map_err(db)
    }

    /// Ensure immutable native bytes and references using one per-bank state query.
    /// Existing references keep their original keys; missing blobs can be repaired.
    /// # Errors
    /// Rejects short-ID collisions and propagates database errors.
    pub async fn ensure_native_attachments_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        pending: &[(&StoredAttachment, &[u8])],
    ) -> Result<()> {
        let records = pending
            .iter()
            .map(|(record, _)| *record)
            .collect::<Vec<_>>();
        let states = Self::attachment_write_states_in(tx, s, &records).await?;
        let states = states
            .iter()
            .map(|state| (state.proposed_key.as_str(), state))
            .collect::<std::collections::HashMap<_, _>>();
        let mut files = Vec::new();
        let mut new_records = Vec::new();
        for (record, bytes) in pending {
            let state = states
                .get(record.storage_key.as_str())
                .ok_or_else(|| Error::Conflict("Missing attachment write state".into()))?;
            if !state.reference_exists {
                new_records.push(*record);
            }
            if !state.native_blob_exists {
                files.push((state.storage_key.as_str(), *bytes));
            }
        }
        Self::put_files_in(tx, s, &files).await?;
        Self::insert_attachment_records_in(tx, s, &new_records).await
    }

    /// Fetch document tag metadata together for scoped retain validation.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn file_document_tags(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<String>>> {
        if ids.is_empty() {
            return Ok(std::collections::HashMap::new());
        }
        let rows: Vec<(String, Vec<String>)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT id,tags FROM {} WHERE bank_id=$1 AND id=ANY($2)",
            s.qualify("documents")
        )))
        .bind(bank)
        .bind(ids)
        .fetch_all(&mut *self.acquire().await?)
        .await
        .map_err(db)?;
        Ok(rows.into_iter().collect())
    }

    /// Read a committed attachment only through a document visible to the caller.
    /// # Errors
    /// Propagates PostgreSQL errors and invalid scope.
    pub async fn bank_attachment(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
        ctx: &RequestContext,
    ) -> Result<Option<StoredAttachment>> {
        let attachments = s.qualify("attachments");
        let documents = s.qualify("documents");
        let mut query = sqlx::QueryBuilder::new(format!(
            "SELECT a.bank_id,a.document_id,a.attachment_hash,a.short_id,a.media_type,a.byte_size,a.storage_key,a.kind,a.filename FROM {attachments} a JOIN {documents} d ON d.bank_id=a.bank_id AND d.id=a.document_id WHERE a.bank_id="
        ));
        query.push_bind(bank).push(" AND a.short_id=").push_bind(id);
        // Staged rows are never readable until referenced by committed content.
        query.push(" AND ").push(attachment_reference(s, "a"));
        let filter = TagFilter {
            groups: ctx.tag_scope.to_vec(),
            ..Default::default()
        };
        filter.push_sql(&mut query, "d.tags")?;
        query.push(" ORDER BY a.document_id LIMIT 1");
        query
            .build_query_as()
            .fetch_optional(&mut *self.acquire().await?)
            .await
            .map_err(db)
    }

    /// Attachments referenced by retained document bodies, chunks, or facts.
    /// # Errors
    /// Propagates database errors.
    pub async fn attachments_for_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::BTreeMap<String, Vec<StoredAttachment>>> {
        self.attachments_for_retain_documents(s, bank, ids, true)
            .await
    }

    /// Batch document attachment metadata lookup. Internal queued retains may see staged references;
    /// transport callers request committed references only.
    /// # Errors
    /// Propagates database errors.
    pub async fn attachments_for_retain_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
        committed: bool,
    ) -> Result<std::collections::BTreeMap<String, Vec<StoredAttachment>>> {
        let mut grouped = std::collections::BTreeMap::<String, Vec<StoredAttachment>>::new();
        if ids.is_empty() {
            return Ok(grouped);
        }
        let predicate = if committed {
            format!(" AND {}", attachment_reference(s, "a"))
        } else {
            String::new()
        };
        let rows:Vec<StoredAttachment>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT {COLUMNS} FROM {} a WHERE a.bank_id=$1 AND a.document_id=ANY($2){predicate} ORDER BY a.document_id,a.short_id",s.qualify("attachments"))))
            .bind(bank).bind(ids).fetch_all(&mut *self.acquire().await?).await.map_err(db)?;
        for row in rows {
            grouped
                .entry(row.document_id.clone())
                .or_default()
                .push(row);
        }
        Ok(grouped)
    }

    /// Attachments referenced by the supplied chunks.
    /// # Errors
    /// Propagates database errors.
    pub async fn attachments_for_chunks(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<std::collections::BTreeMap<String, Vec<StoredAttachment>>> {
        let chunks = s.qualify("chunks");
        let matches = chunk_attachment_matches(s);
        let rows:Vec<(String,sqlx::types::Json<StoredAttachment>)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT c.chunk_id,to_jsonb(a) FROM {chunks} c JOIN LATERAL ({matches}) a ON true WHERE c.bank_id=$1 AND c.chunk_id=ANY($2) ORDER BY c.chunk_id,a.short_id")))
            .bind(bank).bind(ids).fetch_all(&mut *self.acquire().await?).await.map_err(db)?;
        Ok(group_attachment_rows(rows))
    }

    /// Attachments referenced by live or archived memory units, including scoped observation sources.
    /// # Errors
    /// Propagates database errors.
    pub async fn attachments_for_memories(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[uuid::Uuid],
        scope: &[hs_core::types::TagGroup],
    ) -> Result<std::collections::BTreeMap<String, Vec<StoredAttachment>>> {
        let attachments = s.qualify("attachments");
        let memories = s.qualify("memory_units");
        let archived = s.qualify("invalidated_memory_units");
        let mut query=sqlx::QueryBuilder::new(format!("WITH roots AS (
            SELECT m.id,m.bank_id,m.document_id,m.attachment_ids,m.tags,m.fact_type,m.source_memory_ids FROM {memories} m WHERE m.bank_id="));
        query
            .push_bind(bank)
            .push(" AND m.id=ANY(")
            .push_bind(ids)
            .push(")");
        // The initial memory lookup and this set-based attachment lookup use
        // separate snapshots. Recheck root visibility as well as source scope.
        TagFilter::push_groups_sql(scope, &mut query, "m.tags")?;
        query.push(format!("
            UNION ALL
            SELECT a.id,a.bank_id,a.document_id,a.attachment_ids,a.tags,a.fact_type,a.source_memory_ids FROM {archived} a
            WHERE a.bank_id="));
        query.push_bind(bank).push(" AND a.id=ANY(").push_bind(ids).push(format!(") AND NOT EXISTS(SELECT 1 FROM {memories} m WHERE m.id=a.id AND m.bank_id=a.bank_id)"));
        TagFilter::push_groups_sql(scope, &mut query, "a.tags")?;
        query.push(format!("), members AS (
          SELECT id AS root,bank_id,document_id,attachment_ids FROM roots
          UNION
          SELECT r.id,m.bank_id,m.document_id,m.attachment_ids FROM roots r JOIN {memories} m ON m.id=ANY(r.source_memory_ids) AND m.bank_id=r.bank_id
          WHERE r.fact_type='observation' AND (m.tags @> r.tags OR m.tags <@ r.tags)"));
        TagFilter::push_groups_sql(scope, &mut query, "m.tags")?;
        // D-105: canonical short IDs and legacy full hashes carry the same attachment provenance.
        query.push(format!(") SELECT DISTINCT ON (member.root,a.short_id) member.root::text,to_jsonb(a) FROM members member JOIN {attachments} a
            ON a.bank_id=member.bank_id AND a.document_id=member.document_id AND (a.short_id=ANY(member.attachment_ids) OR a.attachment_hash=ANY(member.attachment_ids))
            ORDER BY member.root,a.short_id,a.document_id,a.attachment_hash"));
        let rows = query
            .build_query_as()
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        Ok(group_attachment_rows(rows))
    }

    /// Prune attachment references once a replacement has committed, preserving pending/retryable jobs.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn prune_document_attachments_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
    ) -> Result<Vec<String>> {
        let attachments = s.qualify("attachments");
        let operations = s.qualify("async_operations");
        let predicate = attachment_reference(s, "a");
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("WITH removed AS (DELETE FROM {attachments} a WHERE a.bank_id=$1 AND a.document_id=$2 AND NOT {predicate}
            AND NOT EXISTS(SELECT 1 FROM {operations} op WHERE op.bank_id=a.bank_id AND op.serialization_key=a.document_id
              AND op.status IN ('pending','processing','failed','cancelled') AND strpos(op.task_payload::text,'⟦hs-att:'||a.short_id||'⟧')>0)
            RETURNING storage_key), native_delete AS (DELETE FROM {} WHERE storage_key IN (SELECT storage_key FROM removed))
            SELECT storage_key FROM removed",s.qualify("file_storage"))))
            .bind(bank).bind(document).fetch_all(&mut **tx).await.map_err(db)
    }

    /// Collect file keys inside a locked document mutation transaction.
    ///
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn document_file_keys_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<Vec<String>> {
        Self::document_file_keys_on(tx, s, bank, ids).await
    }

    async fn document_file_keys_on(
        conn: &mut sqlx::PgConnection,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<Vec<String>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT storage_key FROM {} WHERE bank_id=$1 AND document_id=ANY($2)
            UNION SELECT file_storage_key FROM {} WHERE bank_id=$1 AND id=ANY($2) AND file_storage_key IS NOT NULL",
            s.qualify("attachments"), s.qualify("documents"))))
            .bind(bank).bind(ids).fetch_all(conn).await.map_err(db)
    }

    /// Check cloud keys for references under a bank's serialization lock.
    /// # Errors
    /// Propagates database errors.
    pub async fn unreferenced_file_keys_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        keys: &[String],
    ) -> Result<Vec<String>> {
        Self::unreferenced_file_keys_on(tx, s, bank, keys).await
    }

    async fn unreferenced_file_keys_on(
        conn: &mut sqlx::PgConnection,
        s: &Schema<'_>,
        bank: &str,
        keys: &[String],
    ) -> Result<Vec<String>> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT k FROM unnest($2::text[]) k
            WHERE NOT EXISTS(SELECT 1 FROM {} a WHERE a.bank_id=$1 AND a.storage_key=k)
            AND NOT EXISTS(SELECT 1 FROM {} d WHERE d.bank_id=$1 AND d.file_storage_key=k)
            AND NOT EXISTS(SELECT 1 FROM {} op WHERE op.bank_id=$1
                AND ((op.status IN ('pending','processing','failed','cancelled') AND op.task_payload->>'storage_key'=k) OR op.result_metadata->>'storage_key'=k))
            AND NOT EXISTS(SELECT 1 FROM {} d WHERE d.bank_id=$1 AND d.storage_key=k)
            AND NOT EXISTS(SELECT 1 FROM {} p WHERE p.bank_id=$1 AND p.media_key=k)
            AND NOT EXISTS(SELECT 1 FROM {} p WHERE p.bank_id=$1 AND p.media_key=k)",
            s.qualify("attachments"),s.qualify("documents"),s.qualify("async_operations"),s.qualify("kb_documents"),s.qualify("kb_passages"),s.qualify("kb_staged_passages"))))
            .bind(bank).bind(keys).fetch_all(conn).await.map_err(db)
    }

    /// Record retired cloud keys in the same transaction as their reference removal (D-115).
    /// # Errors
    /// Propagates database errors.
    pub async fn queue_cloud_cleanup_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        keys: &[String],
    ) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let safe: Vec<_> = keys
            .iter()
            .filter(|key| validate_scoped_file_key(s, bank, key).is_ok())
            .map(String::as_str)
            .collect();
        if safe.len() != keys.len() {
            tracing::warn!(
                ignored = keys.len() - safe.len(),
                "Ignoring legacy file keys outside the bank storage scope"
            );
        }
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {} (bank_id,storage_key) SELECT $1,k FROM unnest($2::text[]) k WHERE current_setting('hindsight.cloud_files',true)='on' ON CONFLICT DO NOTHING", s.qualify("cloud_file_cleanup"))))
            .bind(bank).bind(safe).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    /// Return a bounded batch of due cloud cleanup keys grouped by bank.
    /// # Errors
    /// Propagates database errors.
    pub async fn due_cloud_cleanup(&self, s: &Schema<'_>) -> Result<Vec<(String, Vec<String>)>> {
        sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT bank_id,array_agg(storage_key) FROM (SELECT bank_id,storage_key FROM {} WHERE next_attempt_at<=clock_timestamp() ORDER BY next_attempt_at,bank_id,storage_key LIMIT 128) due GROUP BY bank_id", s.qualify("cloud_file_cleanup"))))
            .fetch_all(&mut *self.acquire().await?).await.map_err(db)
    }

    /// Recheck and retire queued objects while holding the bank's session lock, without an open transaction.
    /// # Errors
    /// Propagates DB and cloud failures; failed keys remain queued with bounded backoff.
    pub async fn process_cloud_cleanup<F: Future<Output = Result<()>>>(
        &self,
        s: &Schema<'_>,
        bank: &str,
        keys: &[String],
        delete: impl FnOnce(Vec<String>) -> F,
    ) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut conn = self.acquire().await?;
        conn.close_on_drop();
        // The same advisory namespace used by bank_commit! prevents a
        // deterministic attachment key from being recreated during deletion.
        sqlx::query("SELECT pg_advisory_lock(hashtext('bank:' || $1 || ':' || $2))")
            .bind(s.as_str())
            .bind(bank)
            .execute(&mut *conn)
            .await
            .map_err(db)?;
        let table = s.qualify("cloud_file_cleanup");
        let queued: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT storage_key FROM {table} WHERE bank_id=$1 AND storage_key=ANY($2) AND next_attempt_at<=clock_timestamp()")))
            .bind(bank).bind(keys).fetch_all(&mut *conn).await.map_err(db)?;
        let mut safe = Self::unreferenced_file_keys_on(&mut conn, s, bank, &queued).await?;
        safe.retain(|key| validate_scoped_file_key(s, bank, key).is_ok());
        let result = delete(safe).await;
        if result.is_ok() {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {table} WHERE bank_id=$1 AND storage_key=ANY($2)"
            )))
            .bind(bank)
            .bind(&queued)
            .execute(&mut *conn)
            .await
            .map_err(db)?;
        } else {
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET attempts=least(attempts,1000000)+1, next_attempt_at=clock_timestamp()+make_interval(secs=>least(3600.0,power(2.0,least(attempts,12)))) WHERE bank_id=$1 AND storage_key=ANY($2)")))
                .bind(bank).bind(&queued).execute(&mut *conn).await.map_err(db)?;
        }
        result
    }

    /// Remove attachment rows and native blobs for deleted documents atomically.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn delete_document_attachments_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        documents: &[String],
    ) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!("WITH removed AS (DELETE FROM {} WHERE bank_id=$1 AND document_id=ANY($2) RETURNING storage_key) DELETE FROM {} WHERE storage_key IN (SELECT storage_key FROM removed)",s.qualify("attachments"),s.qualify("file_storage"))))
            .bind(bank).bind(documents).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    /// Detect whether a newly generated child operation was inserted in this transaction.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn operation_exists_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: uuid::Uuid,
    ) -> Result<bool> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND operation_id=$2)",
            s.qualify("async_operations")
        )))
        .bind(bank)
        .bind(id)
        .fetch_one(&mut **tx)
        .await
        .map_err(db)
    }

    /// Test whether a document exists inside the active bank transaction.
    /// # Errors
    /// Propagates PostgreSQL errors.
    pub async fn document_exists_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
    ) -> Result<bool> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND id=$2)",
            s.qualify("documents")
        )))
        .bind(bank)
        .bind(document)
        .fetch_one(&mut **tx)
        .await
        .map_err(db)
    }

    /// Durably save converted content before invoking retain, under the exact worker claim.
    /// The native blob and its private operation metadata commit together for any file backend.
    /// # Errors
    /// Returns lost claim, invalid operation, or database errors.
    pub async fn checkpoint_file_conversion(
        &self,
        s: &Schema<'_>,
        bank: &str,
        claim: &hs_core::WorkerClaim,
        parser: &str,
        text: &str,
    ) -> Result<()> {
        let key = file_conversion_checkpoint_key(s, bank, claim.operation_id);
        crate::bank_commit!(self, s,bank,async |tx| {
            Self::require_worker_claim_in(tx,s,bank,Some(claim)).await?;
            let changed = sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET result_metadata=result_metadata || jsonb_build_object('parser',$3::text,'file_conversion_checkpoint',$4::text),updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2 AND operation_type='file_convert_retain'",s.qualify("async_operations"))))
                .bind(bank).bind(claim.operation_id).bind(parser).bind(&key).execute(&mut **tx).await.map_err(db)?;
            if changed.rows_affected()!=1 {return Err(Error::Cancelled);}
            Self::put_file_in(tx,s,&key,text.as_bytes()).await
        }).await
    }

    /// Record source-file metadata after retain, under the worker claim.
    /// # Errors
    /// Propagates storage and lost-claim errors.
    pub async fn set_document_file_fields(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        fields: DocumentFileFields<'_>,
        remove_native_source: bool,
        ctx: &RequestContext,
    ) -> Result<()> {
        let claim = ctx.worker_claim.as_ref().ok_or(Error::Cancelled)?;
        crate::bank_commit!(self, s,bank,async|tx|{
            Self::require_worker_claim_in(tx,s,bank,Some(claim)).await?;
            let result=sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET file_storage_key=$3,file_original_name=$4,file_content_type=$5 WHERE bank_id=$1 AND id=$2",s.qualify("documents"))))
                .bind(bank).bind(document).bind(fields.key).bind(fields.filename).bind(fields.mime).execute(&mut **tx).await.map_err(db)?;
            if result.rows_affected()==0{return Err(Error::NotFound("Retained document not found".into()));}
            let checkpoint = file_conversion_checkpoint_key(s,bank,claim.operation_id);
            let operation = s.qualify("async_operations");
            let stored:Option<Option<String>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT result_metadata->>'file_conversion_checkpoint' FROM {operation} WHERE bank_id=$1 AND operation_id=$2 AND operation_type='file_convert_retain'")))
                .bind(bank).bind(claim.operation_id).fetch_optional(&mut **tx).await.map_err(db)?;
            let mut retired = Vec::with_capacity(2);
            if let Some(stored) = stored.ok_or(Error::Cancelled)? {
                if stored != checkpoint {return Err(Error::Conflict("Invalid file conversion checkpoint".into()));}
                retired.push(checkpoint.as_str());
                sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {operation} SET result_metadata=result_metadata - 'file_conversion_checkpoint' WHERE bank_id=$1 AND operation_id=$2")))
                    .bind(bank).bind(claim.operation_id).execute(&mut **tx).await.map_err(db)?;
            }
            if remove_native_source { retired.push(fields.key); }
            if !retired.is_empty() {
                sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {} WHERE storage_key=ANY($1)",s.qualify("file_storage"))))
                    .bind(&retired).execute(&mut **tx).await.map_err(db)?;
            }
            Ok(())
        }).await
    }
}

/// Resolve direct and inherited fact attachments for the current memory alias `m`.
/// HTTP detail requests apply trusted source visibility and the observation's tag
/// compatibility rule. Recall already determines which source relations to expose.
pub(crate) fn push_fact_attachment_matches(
    sql: &mut sqlx::QueryBuilder<sqlx::Postgres>,
    s: &Schema<'_>,
    scope: Option<&TagFilter>,
) -> Result<()> {
    let units = s.qualify("memory_units");
    let attachments = s.qualify("attachments");
    sql.push(format_args!(
        "SELECT DISTINCT a.* FROM (
            SELECT m.document_id,unnest(m.attachment_ids) AS attachment_id
            UNION ALL SELECT src.document_id,unnest(src.attachment_ids)
            FROM {units} src WHERE m.fact_type='observation'
                AND src.id=ANY(m.source_memory_ids) AND src.bank_id=m.bank_id"
    ));
    if let Some(scope) = scope {
        sql.push(" AND (src.tags @> m.tags OR src.tags <@ m.tags)");
        scope.push_sql(sql, "src.tags")?;
    }
    // D-105: resolve legacy full-hash IDs as well as canonical short IDs.
    sql.push(format_args!(
        ") refs JOIN {attachments} a ON a.bank_id=m.bank_id AND a.document_id=refs.document_id
            AND (a.short_id=refs.attachment_id OR a.attachment_hash=refs.attachment_id)"
    ));
    Ok(())
}

/// Resolve marker IDs from the current chunk alias `c` using the document-scoped
/// index. The fallback handles legacy short IDs containing an embedded marker.
/// Measure the closing marker using PostgreSQL's encoding: it occupies one
/// character in UTF-8 databases and three bytes in `SQL_ASCII` databases.
pub(crate) fn chunk_attachment_matches(s: &Schema<'_>) -> String {
    let attachments = s.qualify("attachments");
    format!(
        "SELECT a.* FROM (
            SELECT DISTINCT left(part,closing-1) AS short_id
            FROM unnest(string_to_array(c.chunk_text,'⟦hs-att:')) WITH ORDINALITY parts(part,ord)
            CROSS JOIN LATERAL generate_series(1,least(13,length(part))) ends(closing)
            WHERE ord>1 AND substring(part,closing,length('⟧'))='⟧'
        ) refs JOIN {attachments} a ON a.bank_id=c.bank_id AND a.document_id=c.document_id
            AND a.short_id=refs.short_id
        UNION
        SELECT a.* FROM {attachments} a WHERE a.bank_id=c.bank_id AND a.document_id=c.document_id
            AND strpos(a.short_id,'⟦hs-att:')>0
            AND strpos(c.chunk_text,'⟦hs-att:'||a.short_id||'⟧')>0"
    )
}

// D-105: a legacy full-hash fact reference is as durable and downloadable as a short ID.
pub(crate) fn attachment_reference(s: &Schema<'_>, a: &str) -> String {
    let docs = s.qualify("documents");
    let chunks = s.qualify("chunks");
    let memories = s.qualify("memory_units");
    let archived = s.qualify("invalidated_memory_units");
    format!("(EXISTS(SELECT 1 FROM {docs} d WHERE d.bank_id={a}.bank_id AND d.id={a}.document_id AND strpos(d.original_text,'⟦hs-att:'||{a}.short_id||'⟧')>0)
      OR EXISTS(SELECT 1 FROM {chunks} c WHERE c.bank_id={a}.bank_id AND c.document_id={a}.document_id AND strpos(c.chunk_text,'⟦hs-att:'||{a}.short_id||'⟧')>0)
      OR EXISTS(SELECT 1 FROM {memories} m WHERE m.bank_id={a}.bank_id AND m.document_id={a}.document_id AND ({a}.short_id=ANY(m.attachment_ids) OR {a}.attachment_hash=ANY(m.attachment_ids)))
      OR EXISTS(SELECT 1 FROM {archived} m WHERE m.bank_id={a}.bank_id AND m.document_id={a}.document_id AND ({a}.short_id=ANY(m.attachment_ids) OR {a}.attachment_hash=ANY(m.attachment_ids))))")
}
pub(crate) fn group_attachment_rows(
    rows: Vec<(String, sqlx::types::Json<StoredAttachment>)>,
) -> std::collections::BTreeMap<String, Vec<StoredAttachment>> {
    let mut grouped = std::collections::BTreeMap::<String, Vec<StoredAttachment>>::new();
    for (id, row) in rows {
        grouped.entry(id).or_default().push(row.0);
    }
    grouped
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[tokio::test]
    #[ignore = "paired native transfer-read benchmark, requires PostgreSQL 18"]
    async fn bounded_file_reads_match_single_reads() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_file_reads_{}", uuid::Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let keys = (0..128)
            .map(|i| format!("{}attachment-{i}", file_key_prefix(&schema, "bank")))
            .collect::<Vec<_>>();
        let data = (0u8..128).map(|i| vec![i; 64 * 1024]).collect::<Vec<_>>();
        let writes = keys
            .iter()
            .zip(&data)
            .map(|(key, bytes)| (key.as_str(), bytes.as_slice()))
            .collect::<Vec<_>>();
        crate::bank_commit!(store, &schema, "bank", async |tx| {
            PgStore::put_files_in(tx, &schema, &writes).await
        })
        .await
        .unwrap();
        let reads = keys
            .iter()
            .zip(&data)
            .map(|(key, bytes)| (key.as_str(), bytes.len()))
            .collect::<Vec<_>>();
        let limit = 128 * 1024 * 1024;
        let mut timings = [Vec::new(), Vec::new()];
        for pass in 0..11 {
            for variant in [pass % 2, 1 - pass % 2] {
                let start = Instant::now();
                let actual = if variant == 0 {
                    let mut output = Vec::with_capacity(reads.len());
                    for (key, _) in &reads {
                        output.push(store.get_file(&schema, key).await.unwrap().unwrap());
                    }
                    output
                } else {
                    store
                        .get_bounded_files(&schema, "bank", &reads, limit)
                        .await
                        .unwrap()
                };
                let elapsed = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(actual, data);
                if pass != 0 {
                    timings[variant].push(elapsed);
                }
            }
        }
        for samples in &mut timings {
            samples.sort_by(f64::total_cmp);
        }
        println!(
            "128 × 64 KiB native transfer objects: {:.3} ms -> {:.3} ms",
            timings[0][5], timings[1][5]
        );
        let wrong = [(keys[0].as_str(), 1)];
        assert!(matches!(
            store
                .get_bounded_files(&schema, "bank", &wrong, limit)
                .await,
            Err(Error::BadRequest(_))
        ));
        assert!(matches!(
            store.get_bounded_files(&schema, "bank", &reads, 1).await,
            Err(Error::BadRequest(_))
        ));
        let missing = format!("{}missing", file_key_prefix(&schema, "bank"));
        assert!(matches!(
            store
                .get_bounded_files(&schema, "bank", &[(&missing, 1)], limit)
                .await,
            Err(Error::NotFound(_))
        ));
        let out_of_scope = format!("{}missing", file_key_prefix(&schema, "other"));
        assert!(matches!(
            store
                .get_bounded_files(&schema, "bank", &[(&out_of_scope, 1)], limit)
                .await,
            Err(Error::NotFound(_))
        ));
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
}
