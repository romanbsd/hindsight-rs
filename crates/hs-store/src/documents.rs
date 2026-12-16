use hs_core::{
    Error, Result,
    types::{Chunk, Document, MemoryId},
};
use sqlx::{PgConnection, QueryBuilder, Row, postgres::PgRow, types::Json};
use std::collections::{BTreeMap, HashSet};

use crate::{
    Page, Paged, PgStore, PgTx, Schema, db,
    tags::TagFilter,
    types::{moment, optional_json},
};

/// Filters for document listing.
#[derive(Clone, Debug, Default)]
pub struct DocumentListFilter {
    pub tags: TagFilter,
    pub id_prefix: Option<String>,
}

impl PgStore {
    /// Recheck a planned document hash while the bank commit lock is held (D-030).
    ///
    /// # Errors
    ///
    /// Returns `Replan` if the document appeared, disappeared, or changed.
    pub async fn require_document_version(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        expected: Option<Option<&str>>,
    ) -> Result<()> {
        let current: Option<Option<String>> = sqlx::query_scalar(&format!(
            "SELECT content_hash FROM {} WHERE bank_id=$1 AND id=$2 FOR UPDATE",
            s.qualify("documents")
        ))
        .bind(bank)
        .bind(document)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?;
        if current.as_ref().map(Option::as_deref) != expected {
            return Err(Error::Replan);
        }
        Ok(())
    }

    /// Write a document through the bank's commit lock.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn upsert_document(&self, s: &Schema<'_>, document: &Document) -> Result<Document> {
        self.with_bank_commit(s, &document.bank_id, async |tx| {
            Self::upsert_document_in(tx, s, document).await
        })
        .await
    }

    /// Write a document within an existing bank transaction.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn upsert_document_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        doc: &Document,
    ) -> Result<Document> {
        let table = s.qualify("documents");
        let row = sqlx::query(&format!(
            "INSERT INTO {table}
             (id, bank_id, original_text, content_hash, retain_params, tags,
              file_storage_key, file_original_name, file_content_type)
             SELECT $1,$2,$3,$4,$5,$6,$7,$8,$9 WHERE EXISTS (SELECT 1 FROM {} WHERE bank_id = $2)
             ON CONFLICT (id, bank_id) DO UPDATE SET
              original_text=EXCLUDED.original_text, content_hash=EXCLUDED.content_hash,
              retain_params=EXCLUDED.retain_params, tags=EXCLUDED.tags,
              file_storage_key=EXCLUDED.file_storage_key, file_original_name=EXCLUDED.file_original_name,
              file_content_type=EXCLUDED.file_content_type, updated_at=clock_timestamp()
             RETURNING *", s.qualify("banks"),
        ))
        .bind(&doc.id).bind(&doc.bank_id).bind(&doc.original_text).bind(&doc.content_hash)
        .bind(doc.retain_params.as_ref().map(Json)).bind(&doc.tags)
        .bind(&doc.file_storage_key).bind(&doc.file_original_name).bind(&doc.file_content_type)
        .fetch_optional(&mut **tx).await.map_err(db)?
        .ok_or_else(|| Error::NotFound("Bank does not exist".into()))?;
        decode_document(&row)
    }

    /// Read a document in its bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn get_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Option<Document>> {
        let mut conn = self.acquire().await?;
        get_document_in(&mut conn, s, bank, id).await
    }

    /// List documents with stable ordering and the shared tags predicate.
    ///
    /// # Errors
    ///
    /// Propagates invalid filter and database errors.
    pub async fn list_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        filter: &DocumentListFilter,
        page: Page,
    ) -> Result<Paged<Document>> {
        let mut sql = QueryBuilder::new(format!(
            "SELECT d.* FROM {} d WHERE d.bank_id = ",
            s.qualify("documents")
        ));
        sql.push_bind(bank);
        if let Some(prefix) = &filter.id_prefix {
            sql.push(" AND starts_with(d.id, ")
                .push_bind(prefix)
                .push(")");
        }
        filter.tags.push_sql(&mut sql, "d.tags")?;
        sql.push(" ORDER BY d.id LIMIT ")
            .push_bind(page.limit + 1)
            .push(" OFFSET ")
            .push_bind(page.offset);
        let mut conn = self.acquire().await?;
        let rows = sql.build().fetch_all(&mut *conn).await.map_err(db)?;
        Ok(page.finish(rows.iter().map(decode_document).collect::<Result<_>>()?))
    }

    /// Delete one document and return the IDs of its affected units.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Vec<MemoryId>> {
        self.delete_documents(s, bank, &[id.to_owned()]).await
    }

    /// Delete documents together, returning the affected unit IDs.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn delete_documents(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[String],
    ) -> Result<Vec<MemoryId>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        self.with_bank_commit(s, bank, async |tx| {
            let units = s.qualify("memory_units");
            let chunks = s.qualify("chunks");
            let docs = s.qualify("documents");
            let affected = sqlx::query_scalar(&format!(
                "SELECT m.id FROM {units} m WHERE m.bank_id = $1 AND
                 (m.document_id = ANY($2) OR m.chunk_id IN (SELECT chunk_id FROM {chunks}
                  WHERE bank_id = $1 AND document_id = ANY($2))) ORDER BY m.id",
            ))
            .bind(bank)
            .bind(ids)
            .fetch_all(&mut **tx)
            .await
            .map_err(db)?;
            sqlx::query(&format!(
                "DELETE FROM {docs} WHERE bank_id = $1 AND id = ANY($2)"
            ))
            .bind(bank)
            .bind(ids)
            .execute(&mut **tx)
            .await
            .map_err(db)?;
            Ok(affected)
        })
        .await
    }

    /// Get the ordered chunks of a bank document.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn get_chunks_for_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: &str,
    ) -> Result<Vec<Chunk>> {
        let mut conn = self.acquire().await?;
        let rows = sqlx::query(&format!(
            "SELECT * FROM {} WHERE bank_id = $1 AND document_id = $2 ORDER BY chunk_index",
            s.qualify("chunks")
        ))
        .bind(bank)
        .bind(id)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        rows.iter().map(decode_chunk).collect()
    }

    /// Find one chunk within its bank.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn get_chunk(
        &self,
        s: &Schema<'_>,
        bank: &str,
        chunk: &str,
    ) -> Result<Option<Chunk>> {
        let mut conn = self.acquire().await?;
        sqlx::query(&format!(
            "SELECT * FROM {} WHERE bank_id = $1 AND chunk_id = $2",
            s.qualify("chunks")
        ))
        .bind(bank)
        .bind(chunk)
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?
        .as_ref()
        .map(decode_chunk)
        .transpose()
    }

    /// Replace a document's chunks while preserving rows whose IDs are retained.
    ///
    /// # Errors
    ///
    /// Rejects duplicate or out-of-scope chunk identities and propagates database errors.
    pub async fn replace_chunks(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        chunks: &[Chunk],
    ) -> Result<()> {
        self.with_bank_commit(s, bank, async |tx| {
            Self::replace_chunks_in(tx, s, bank, document, chunks).await
        })
        .await
    }

    /// Replace chunks within a caller's bank transaction.
    ///
    /// # Errors
    ///
    /// Propagates invalid chunk identities and database errors.
    pub async fn replace_chunks_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        chunks: &[Chunk],
    ) -> Result<()> {
        let mut indices = HashSet::with_capacity(chunks.len());
        for chunk in chunks {
            if chunk.bank_id != bank
                || chunk.document_id != document
                || chunk.chunk_index < 0
                || chunk.chunk_id != format!("{bank}_{document}_{}", chunk.chunk_index)
                || !indices.insert(chunk.chunk_index)
            {
                return Err(Error::BadRequest(
                    "Invalid or duplicate document chunk".into(),
                ));
            }
        }
        let table = s.qualify("chunks");
        let ids: Vec<_> = chunks.iter().map(|chunk| chunk.chunk_id.as_str()).collect();
        let positions: Vec<_> = chunks.iter().map(|chunk| chunk.chunk_index).collect();
        let texts: Vec<_> = chunks
            .iter()
            .map(|chunk| chunk.chunk_text.as_str())
            .collect();
        let hashes: Vec<_> = chunks
            .iter()
            .map(|chunk| chunk.content_hash.as_deref())
            .collect();
        let updated = sqlx::query(&format!(
            "INSERT INTO {table} AS current (bank_id, document_id, chunk_id, chunk_index, chunk_text, content_hash)
             SELECT $1, $2, id, position, text, hash FROM unnest($3::text[], $4::int[], $5::text[], $6::text[]) u(id,position,text,hash)
             ON CONFLICT (chunk_id) DO UPDATE SET chunk_text = EXCLUDED.chunk_text, content_hash = EXCLUDED.content_hash
             WHERE current.bank_id = $1 AND current.document_id = $2",
        )).bind(bank).bind(document).bind(&ids).bind(positions).bind(texts).bind(hashes)
            .execute(&mut **tx).await.map_err(db)?.rows_affected();
        if usize::try_from(updated).ok() != Some(chunks.len()) {
            return Err(Error::Conflict(
                "Chunk identity collides with a different document".into(),
            ));
        }
        sqlx::query(&format!("DELETE FROM {table} WHERE bank_id = $1 AND document_id = $2 AND NOT(chunk_id = ANY($3))"))
            .bind(bank).bind(document).bind(&ids).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    /// Fetch only the hashes and positions needed for delta planning.
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL errors.
    pub async fn document_chunk_hashes(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
    ) -> Result<BTreeMap<i32, Option<String>>> {
        let mut conn = self.acquire().await?;
        let hashes: Vec<(i32, Option<String>)> = sqlx::query_as(&format!(
            "SELECT chunk_index, content_hash FROM {} WHERE bank_id = $1 AND document_id = $2",
            s.qualify("chunks"),
        ))
        .bind(bank)
        .bind(document)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        Ok(hashes.into_iter().collect())
    }
}

pub(crate) async fn get_document_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    id: &str,
) -> Result<Option<Document>> {
    sqlx::query(&format!(
        "SELECT * FROM {} WHERE bank_id = $1 AND id = $2",
        s.qualify("documents")
    ))
    .bind(bank)
    .bind(id)
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .as_ref()
    .map(decode_document)
    .transpose()
}

fn decode_document(row: &PgRow) -> Result<Document> {
    Ok(Document {
        id: row.try_get("id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        original_text: row.try_get("original_text").map_err(db)?,
        content_hash: row.try_get("content_hash").map_err(db)?,
        created_at: moment(row, "created_at")?,
        updated_at: moment(row, "updated_at")?,
        retain_params: optional_json(row, "retain_params")?,
        tags: row.try_get("tags").map_err(db)?,
        file_storage_key: row.try_get("file_storage_key").map_err(db)?,
        file_original_name: row.try_get("file_original_name").map_err(db)?,
        file_content_type: row.try_get("file_content_type").map_err(db)?,
    })
}

pub(crate) fn decode_chunk(row: &PgRow) -> Result<Chunk> {
    Ok(Chunk {
        chunk_id: row.try_get("chunk_id").map_err(db)?,
        document_id: row.try_get("document_id").map_err(db)?,
        bank_id: row.try_get("bank_id").map_err(db)?,
        chunk_index: row.try_get("chunk_index").map_err(db)?,
        chunk_text: row.try_get("chunk_text").map_err(db)?,
        created_at: moment(row, "created_at")?,
        content_hash: row.try_get("content_hash").map_err(db)?,
    })
}
