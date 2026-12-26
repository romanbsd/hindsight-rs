//! Storage operations used by the retain coordinator.

use hs_core::{
    Error, Result,
    types::{EntityId, FactType, JsonObject, LinkType, MemoryId, OperationId},
};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{Row, types::Json};
use uuid::Uuid;

use crate::{
    DocumentVersion, NewLink, PgStore, PgTx, Schema, db, from_pg_time, to_pg_time,
    units::{LINK_ROWS, LinkColumns, archive_units},
};

/// A retained source fact's position in its document.
#[derive(Debug)]
pub struct RetainedUnit {
    pub id: MemoryId,
    pub chunk_id: Option<String>,
    pub at: Option<Timestamp>,
}

/// Source fact IDs and the first retained date for a single document chunk.
#[derive(Debug)]
pub struct RetainedChunkUnits {
    pub chunk_id: Option<String>,
    pub ids: Vec<MemoryId>,
    pub at: Option<Timestamp>,
}

/// Fields that delta retain can update without embedding or extraction.
pub struct RetainMetadata<'a> {
    pub ids: &'a [MemoryId],
    pub metadata: &'a JsonObject,
    pub remove_tags: &'a [String],
    pub tags: &'a [String],
    pub scopes: Option<&'a Value>,
}

/// Vector and date for a new fact's neighbor searches.
pub struct RetainProbe<'a> {
    pub embedding: &'a crate::Vector,
    pub at: Option<Timestamp>,
    pub fact_type: hs_core::types::FactType,
}

/// The position of the probed fact and a neighbor from the bank.
pub struct RetainNeighbor {
    pub index: usize,
    pub other: MemoryId,
    pub temporal: bool,
    pub weight: f64,
}

/// Durable identity of a committed streaming prefix (D-066).
#[derive(Debug, Serialize, Deserialize)]
pub struct RetainPartCheckpoint {
    pub end: i32,
    pub version: DocumentVersion,
    pub bank_identity: Uuid,
    pub fingerprint: String,
    #[serde(default)]
    pub mutated: bool,
    #[serde(default)]
    pub written: Option<usize>,
}

/// Durable post-commit semantic refresh. A streaming refresh uses all saved
/// document IDs; an atomic refresh uses just its new units (D-067).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RetainAnnCheckpoint {
    pub atomic_seeds: Option<Vec<MemoryId>>,
    #[serde(default)]
    pub minimum: Option<f64>,
}

/// Result and recovery metadata persisted atomically with a finished document.
pub struct RetainCompleted<'a> {
    pub unit_ids: &'a [Vec<MemoryId>],
    pub written: usize,
    pub ann: RetainAnnCheckpoint,
}

impl PgStore {
    /// Fetch lightweight references to source facts in a document.
    ///
    /// # Errors
    /// Returns database or timestamp conversion errors.
    pub async fn retained_units(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
    ) -> Result<Vec<RetainedUnit>> {
        let rows: Vec<(MemoryId,Option<String>,Option<time::OffsetDateTime>)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT id, chunk_id, mentioned_at FROM {} WHERE bank_id=$1 AND document_id=$2
             AND fact_type IN ('world','experience') ORDER BY mentioned_at NULLS LAST, created_at, id",
            s.qualify("memory_units"),
        ))).bind(bank).bind(document).fetch_all(&mut *self.acquire().await?).await.map_err(db)?;
        rows.into_iter()
            .map(|(id, chunk_id, at)| {
                Ok(RetainedUnit {
                    id,
                    chunk_id,
                    at: at.map(from_pg_time).transpose()?,
                })
            })
            .collect()
    }

    /// Read the source facts grouped by chunk for document planning.
    ///
    /// # Errors
    /// Propagates database and timestamp conversion errors.
    pub async fn retained_chunk_units(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
    ) -> Result<Vec<RetainedChunkUnits>> {
        let rows: Vec<(Option<String>, Vec<MemoryId>, Option<time::OffsetDateTime>)> =
            sqlx::query_as(sqlx::AssertSqlSafe(format!(
                "SELECT chunk_id, array_agg(id ORDER BY mentioned_at NULLS LAST, created_at, id),
                    min(mentioned_at) FROM {} WHERE bank_id=$1 AND document_id=$2
                    AND fact_type IN ('world','experience') GROUP BY chunk_id",
                s.qualify("memory_units"),
            )))
            .bind(bank)
            .bind(document)
            .fetch_all(&mut *self.acquire().await?)
            .await
            .map_err(db)?;
        rows.into_iter()
            .map(|(chunk_id, ids, at)| {
                Ok(RetainedChunkUnits {
                    chunk_id,
                    ids,
                    at: at.map(from_pg_time).transpose()?,
                })
            })
            .collect()
    }

    /// Confirm both the document version and the bank incarnation inside the commit lock.
    ///
    /// # Errors
    /// Returns `NotFound` for a removed or replaced bank, or `Replan` for a moved document.
    pub async fn require_retain_snapshot(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        bank_identity: Uuid,
        document: &str,
        prior: Option<&DocumentVersion>,
    ) -> Result<()> {
        // Lock the bank before the optional document, including the absent-document
        // case. The outer row distinguishes a deleted bank from a new document.
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "WITH current_bank AS MATERIALIZED (
                SELECT bank_id FROM {} WHERE bank_id=$1 AND internal_id=$3 FOR KEY SHARE
             )
             SELECT d.id IS NOT NULL AS present, d.content_hash, d.updated_at
             FROM current_bank b LEFT JOIN LATERAL (
                SELECT id, content_hash, updated_at FROM {}
                WHERE bank_id=b.bank_id AND id=$2 FOR UPDATE
             ) d ON true",
            s.qualify("banks"),
            s.qualify("documents")
        )))
        .bind(bank)
        .bind(document)
        .bind(bank_identity)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?
        .ok_or_else(|| Error::NotFound("Retain bank no longer exists".into()))?;
        let current = row
            .try_get::<bool, _>("present")
            .map_err(db)?
            .then(|| crate::documents::decode_version(&row))
            .transpose()?;
        if current.as_ref() != prior {
            return Err(Error::Replan);
        }
        Ok(())
    }

    /// Remove outdated facts and observations whose sources changed, resetting surviving sources.
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn remove_retain_facts_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<Vec<MemoryId>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let units = s.qualify("memory_units");
        let stale = invalidate_retain_observations(tx, s, bank, ids).await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {units} WHERE bank_id=$1 AND id=ANY($2)"
        )))
        .bind(bank)
        .bind(ids)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(stale)
    }

    /// Patch unchanged facts, preserving tags supplied by the extractor.
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn patch_retain_metadata_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        update: &RetainMetadata<'_>,
    ) -> Result<bool> {
        if update.ids.is_empty() {
            return Ok(false);
        }
        let units = s.qualify("memory_units");
        let reclassified: Vec<MemoryId> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "WITH classified AS (
                 SELECT id, tags, observation_scopes,
                 ARRAY(SELECT DISTINCT tag FROM unnest(ARRAY(
                     SELECT unnest(tags) EXCEPT SELECT unnest($4::varchar[])
                 ) || $5::varchar[]) tag ORDER BY tag) AS new_tags
                 FROM {units} WHERE bank_id=$1 AND id=ANY($2)
             ), updated AS (
                 UPDATE {units} AS u SET metadata=$3, observation_scopes=$6, tags=c.new_tags,
                 updated_at=clock_timestamp(),
                 consolidated_at=CASE WHEN c.tags IS DISTINCT FROM c.new_tags
                     OR c.observation_scopes IS DISTINCT FROM $6 THEN NULL ELSE u.consolidated_at END
                 FROM classified c WHERE c.id=u.id RETURNING c.id,c.tags,c.new_tags,c.observation_scopes
             )
             SELECT id FROM updated WHERE tags IS DISTINCT FROM new_tags OR observation_scopes IS DISTINCT FROM $6",
        )))
        .bind(bank).bind(update.ids).bind(Json(update.metadata)).bind(update.remove_tags)
        .bind(update.tags).bind(update.scopes.map(Json)).fetch_all(&mut **tx).await.map_err(db)?;
        invalidate_retain_observations(tx, s, bank, &reclassified).await?;
        Ok(!reclassified.is_empty())
    }

    /// Ensure canonical entities using PostgreSQL's own case folding and unique index.
    /// Returns the original name-to-ID mapping and newly created IDs.
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn ensure_retain_entities_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        names: &[&str],
        labels: &[bool],
    ) -> Result<(Vec<(String, EntityId)>, Vec<EntityId>)> {
        if names.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let table = s.qualify("entities");
        let rows: Vec<(String, EntityId, bool)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "WITH input AS MATERIALIZED (
                SELECT name,position,bool_or(label) OVER (PARTITION BY lower(name)) AS label
                FROM unnest($2::text[], $3::bool[]) WITH ORDINALITY AS n(name,label,position)
             ), proposed AS (
                SELECT DISTINCT ON (lower(name)) name,label FROM input ORDER BY lower(name),position
             ), created AS (
                INSERT INTO {table} (bank_id,canonical_name,entity_kind)
                SELECT $1,p.name,CASE WHEN p.label THEN 'label' ELSE 'regular' END FROM proposed p
                WHERE NOT EXISTS (SELECT 1 FROM {table} e WHERE e.bank_id=$1 AND lower(e.canonical_name)=lower(p.name))
                ON CONFLICT DO NOTHING RETURNING id,canonical_name
             ), resolved AS (
                SELECT id,canonical_name,true AS created FROM created
                UNION ALL
                SELECT e.id,e.canonical_name,false FROM {table} e
                JOIN proposed p ON lower(e.canonical_name)=lower(p.name) WHERE e.bank_id=$1
             )
             SELECT n.name,r.id,r.created FROM input n JOIN resolved r ON lower(n.name)=lower(r.canonical_name)"
        ))).bind(bank).bind(names).bind(labels).fetch_all(&mut **tx).await.map_err(db)?;
        let mut created = std::collections::HashSet::new();
        let mut matches = Vec::with_capacity(names.len());
        for (name, id, is_new) in rows {
            if is_new {
                created.insert(id);
            }
            matches.push((name, id));
        }
        // A noncooperating writer can win ON CONFLICT after this statement's
        // snapshot. A fresh statement sees that winner without redoing inserts.
        if matches.len() != names.len() {
            matches = sqlx::query_as(sqlx::AssertSqlSafe(format!(
                "SELECT n.name,e.id FROM unnest($2::text[]) n(name)
                 JOIN {table} e ON e.bank_id=$1 AND lower(e.canonical_name)=lower(n.name)"
            )))
            .bind(bank)
            .bind(names)
            .fetch_all(&mut **tx)
            .await
            .map_err(db)?;
        }
        let created = created.into_iter().collect();
        Ok((matches, created))
    }

    /// Resolve exact regular names before trigram scoring (D-068).
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn retain_exact_names(
        &self,
        s: &Schema<'_>,
        bank: &str,
        names: &[String],
    ) -> Result<Vec<(String, String)>> {
        if names.is_empty() {
            return Ok(Vec::new());
        }
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT n.name,e.canonical_name FROM unnest($2::text[]) n(name)
             JOIN {} e ON e.bank_id=$1 AND lower(e.canonical_name)=lower(n.name) AND e.entity_kind<>'label'",
            s.qualify("entities")
        ))).bind(bank).bind(names).fetch_all(&mut *self.acquire().await?).await.map_err(db)
    }

    /// Return only co-occurrence partners that can contribute to a mention's
    /// context score, with their full degree (D-068).
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn retain_context_neighbors(
        &self,
        s: &Schema<'_>,
        bank: &str,
        candidates: &[EntityId],
        nearby: &[String],
    ) -> Result<Vec<(EntityId, String, i64)>> {
        if candidates.is_empty() || nearby.is_empty() {
            return Ok(Vec::new());
        }
        let entities = s.qualify("entities");
        let edges = s.qualify("entity_cooccurrences");
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "WITH near AS MATERIALIZED (
                SELECT DISTINCT e.id,n.name FROM unnest($3::text[]) n(name)
                JOIN {entities} e ON e.bank_id=$1 AND lower(e.canonical_name)=lower(n.name)
             ), matched AS MATERIALIZED (
                SELECT c.entity_id_1 AS candidate,n.id AS partner,n.name FROM near n JOIN {edges} c ON c.entity_id_2=n.id WHERE c.entity_id_1=ANY($2)
                UNION ALL
                SELECT c.entity_id_2,n.id,n.name FROM near n JOIN {edges} c ON c.entity_id_1=n.id WHERE c.entity_id_2=ANY($2)
             ), degrees AS MATERIALIZED (
                SELECT p.partner,
                    (SELECT count(*) FROM {edges} c WHERE c.entity_id_1=p.partner) +
                    (SELECT count(*) FROM {edges} c WHERE c.entity_id_2=p.partner) AS degree
                FROM (SELECT DISTINCT partner FROM matched) p
             )
             SELECT m.candidate,m.name,d.degree FROM matched m JOIN degrees d USING(partner)"
        ))).bind(bank).bind(candidates).bind(nearby).fetch_all(&mut *self.acquire().await?).await.map_err(db)
    }

    /// Probe semantic neighbors for ordered facts using borrowed embeddings.
    ///
    /// # Errors
    /// Propagates database errors and rejects invalid query bounds.
    pub async fn retain_semantic_neighbors(
        &self,
        s: &Schema<'_>,
        bank: &str,
        probes: &[RetainProbe<'_>],
        excluded: &[MemoryId],
        minimum: f64,
    ) -> Result<Vec<RetainNeighbor>> {
        if probes.is_empty() {
            return Ok(Vec::new());
        }
        if !(0.0..=1.0).contains(&minimum) {
            return Err(Error::BadRequest(
                "SEMANTIC_LINK_MIN_SIMILARITY must be between 0 and 1".into(),
            ));
        }
        let units = s.qualify("memory_units");
        let mut tx = self.pool.begin().await.map_err(db)?;
        crate::vectors::set_ann_tuning(&mut tx, 50, self.ann_scan_tuples).await?;
        let mut neighbors = Vec::new();
        for kind in crate::vectors::FACT_TYPES {
            let group: Vec<_> = probes
                .iter()
                .enumerate()
                .filter(|(_, probe)| probe.fact_type == kind)
                .collect();
            for batch in group.chunks(100) {
                let vectors: Vec<_> = batch.iter().map(|(_, probe)| probe.embedding).collect();
                let positions = batch
                    .iter()
                    .map(|(index, _)| i64::try_from(*index).map_err(anyhow::Error::from))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                // The partial index predicate must be a query constant, not a lateral column.
                let query = semantic_query(&units, SemanticSeeds::Proposed, 50);
                let rows: Vec<(i64, MemoryId, f64)> =
                    sqlx::query_as(sqlx::AssertSqlSafe(query.clone()))
                        .bind(bank)
                        .bind(vectors)
                        .bind(positions)
                        .bind(kind.as_str())
                        .bind(excluded)
                        .bind(minimum)
                        .persistent(false)
                        .fetch_all(&mut *tx)
                        .await
                        .map_err(db)?;
                for (position, other, weight) in rows {
                    neighbors.push(RetainNeighbor {
                        index: usize::try_from(position).map_err(anyhow::Error::from)?,
                        other,
                        temporal: false,
                        weight: weight.clamp(0.0, 1.0),
                    });
                }
            }
        }
        tx.commit().await.map_err(db)?;
        Ok(neighbors)
    }

    /// Probe committed embeddings by ID, without transmitting their vectors.
    /// Streaming uses twenty neighbours per seed and excludes only self; atomic
    /// retain refreshes fifty external neighbours after its within-batch pass.
    ///
    /// # Errors
    /// Propagates database errors and rejects invalid similarity.
    pub async fn retain_semantic_links_by_id(
        &self,
        s: &Schema<'_>,
        bank: &str,
        seeds: &[MemoryId],
        excluded: &[MemoryId],
        minimum: f64,
        streaming: bool,
    ) -> Result<Vec<NewLink>> {
        self.retain_semantic_links_for_types(
            s,
            bank,
            seeds,
            excluded,
            minimum,
            streaming,
            &crate::vectors::FACT_TYPES,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)] // Use the same ANN query for retain and its typed graph repair seeds.
    pub(crate) async fn retain_semantic_links_for_types(
        &self,
        s: &Schema<'_>,
        bank: &str,
        seeds: &[MemoryId],
        excluded: &[MemoryId],
        minimum: f64,
        streaming: bool,
        facts: &[FactType],
    ) -> Result<Vec<NewLink>> {
        if seeds.is_empty() {
            return Ok(Vec::new());
        }
        if !(0.0..=1.0).contains(&minimum) {
            return Err(Error::BadRequest(
                "SEMANTIC_LINK_MIN_SIMILARITY must be between 0 and 1".into(),
            ));
        }
        if facts.is_empty() {
            return Ok(Vec::new());
        }
        let units = s.qualify("memory_units");
        let mut tx = self.pool.begin().await.map_err(db)?;
        let limit = if streaming { 20 } else { 50 };
        crate::vectors::set_ann_tuning(&mut tx, limit, self.ann_scan_tuples).await?;
        let mut links = Vec::new();
        for kind in facts {
            let query = semantic_query(&units, SemanticSeeds::Committed, limit);
            let rows: Vec<(MemoryId, MemoryId, f64)> =
                sqlx::query_as(sqlx::AssertSqlSafe(query.clone()))
                    .bind(bank)
                    .bind(seeds)
                    .bind(kind.as_str())
                    .bind(excluded)
                    .bind(minimum)
                    .persistent(false)
                    .fetch_all(&mut *tx)
                    .await
                    .map_err(db)?;
            links.extend(
                rows.into_iter()
                    .map(|(from_unit_id, to_unit_id, weight)| NewLink {
                        from_unit_id,
                        to_unit_id,
                        link_type: LinkType::Semantic,
                        entity_id: None,
                        weight: weight.clamp(0.0, 1.0),
                    }),
            );
        }
        tx.commit().await.map_err(db)?;
        Ok(links)
    }

    /// Probe temporal neighbors using the indexed date branches in precedence order.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn retain_temporal_neighbors(
        &self,
        s: &Schema<'_>,
        bank: &str,
        probes: &[RetainProbe<'_>],
        excluded: &[MemoryId],
    ) -> Result<Vec<RetainNeighbor>> {
        let query = temporal_query(&s.qualify("memory_units"));
        let mut neighbors = Vec::new();
        for (batch, probes) in probes.chunks(100).enumerate() {
            let dates = probes
                .iter()
                .map(|p| p.at.map(to_pg_time).transpose())
                .collect::<Result<Vec<_>>>()?;
            let kinds: Vec<_> = probes.iter().map(|p| p.fact_type.as_str()).collect();
            if dates.iter().all(Option::is_none) {
                continue;
            }
            let rows = sqlx::query_as(sqlx::AssertSqlSafe(query.clone()))
                .bind(bank)
                .bind(dates)
                .bind(kinds)
                .bind(excluded)
                .persistent(false)
                .fetch_all(&mut *self.acquire().await?)
                .await
                .map_err(db)?;
            append_neighbors(&mut neighbors, rows, batch, true)?;
        }
        Ok(neighbors)
    }

    /// Insert planned retain links, ignoring neighbors deleted after the read phase.
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn insert_retain_links_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        links: &[NewLink],
    ) -> Result<()> {
        if links.is_empty() {
            return Ok(());
        }
        let units = s.qualify("memory_units");
        // D-056: writers are serialized by the bank commit lock.
        let columns = LinkColumns::new(links);
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {} (bank_id,from_unit_id,to_unit_id,link_type,weight)
             SELECT $6,l.from_unit_id,l.to_unit_id,l.link_type,l.weight
             FROM {LINK_ROWS}
             JOIN {units} a ON a.id=l.from_unit_id AND a.bank_id=$6
             JOIN {units} b ON b.id=l.to_unit_id AND b.bank_id=$6
             WHERE a.id<>b.id ON CONFLICT DO NOTHING",
            s.qualify("memory_links")
        )))
        .bind(columns.from_ids)
        .bind(columns.to_ids)
        .bind(columns.kinds)
        .bind(columns.entities)
        .bind(columns.weights)
        .bind(bank)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(())
    }

    /// Read an existing queued retain's bank incarnation and checkpoint together.
    ///
    /// # Errors
    /// Returns `NotFound` when the operation or its bank was removed.
    pub async fn retain_operation_state(
        &self,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
    ) -> Result<(Uuid, Option<Value>)> {
        let row: Option<(Uuid, Option<Json<Value>>)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT b.internal_id,o.result_metadata FROM {} o
             JOIN {} b ON b.bank_id=o.bank_id
             WHERE o.bank_id=$1 AND o.operation_id=$2 AND o.operation_type IN ('retain','batch_retain','file_convert_retain')",
            s.qualify("async_operations"),
            s.qualify("banks"),
        )))
        .bind(bank)
        .bind(operation)
        .fetch_optional(&mut *self.acquire().await?)
        .await
        .map_err(db)?;
        row.map(|(identity, metadata)| (identity, metadata.map(|value| value.0)))
            .ok_or_else(|| Error::NotFound("Retain operation or bank no longer exists".into()))
    }

    /// Fetch the validated-prefix candidate for a single document.
    ///
    /// # Errors
    /// Propagates database and checkpoint decoding errors.
    pub async fn retain_part_checkpoint(
        &self,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        doc: &str,
    ) -> Result<Option<RetainPartCheckpoint>> {
        let value: Option<Option<Json<RetainPartCheckpoint>>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT result_metadata->'retain_part_checkpoint'->$3::text FROM {} WHERE bank_id=$1 AND operation_id=$2",s.qualify("async_operations")
        ))).bind(bank).bind(operation).bind(doc).fetch_optional(&mut *self.acquire().await?).await.map_err(db)?;
        Ok(value.flatten().map(|value| value.0))
    }

    /// Record the number of committed chunks while a retain document is in progress.
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn checkpoint_retain_part_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        doc: &str,
        checkpoint: &RetainPartCheckpoint,
    ) -> Result<()> {
        let changed = sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET result_metadata=coalesce(result_metadata,'{{}}') ||
             jsonb_build_object('retain_chunk_progress',
                coalesce(result_metadata->'retain_chunk_progress','{{}}') || jsonb_build_object($3::text,$4::integer),
                'retain_part_checkpoint', coalesce(result_metadata->'retain_part_checkpoint','{{}}') || jsonb_build_object($3::text,$5::jsonb)),
             updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2",
            s.qualify("async_operations")
        ))).bind(bank).bind(operation).bind(doc).bind(checkpoint.end).bind(Json(checkpoint)).execute(&mut **tx).await.map_err(db)?.rows_affected();
        if changed != 1 {
            return Err(Error::NotFound("Retain operation no longer exists".into()));
        }
        Ok(())
    }

    /// Persist a completed document checkpoint with its writes.
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn checkpoint_retain_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        doc: &str,
        completed: &RetainCompleted<'_>,
    ) -> Result<()> {
        let changed = sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET result_metadata=jsonb_set(
                (coalesce(result_metadata,'{{}}') #- ARRAY['retain_part_checkpoint',$5::text]) || $3::jsonb ||
                jsonb_build_object('retain_unit_ids', coalesce(result_metadata->'retain_unit_ids','{{}}') || jsonb_build_object($5::text,$6::jsonb),
                'retain_written',coalesce(result_metadata->'retain_written','{{}}') || jsonb_build_object($5::text,$7::jsonb),
                'retain_ann_pending',coalesce(result_metadata->'retain_ann_pending','{{}}') || jsonb_build_object($5::text,$8::jsonb)),
                '{{facts_committed_document_ids}}',
                CASE WHEN coalesce(result_metadata->'facts_committed_document_ids','[]') @> $4::jsonb
                    THEN result_metadata->'facts_committed_document_ids'
                    ELSE coalesce(result_metadata->'facts_committed_document_ids','[]') || $4::jsonb END
              ), updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2",
            s.qualify("async_operations")
        ))).bind(bank).bind(operation).bind(Json(json!({"facts_committed":true,"unit_ids_count":completed.unit_ids.iter().map(Vec::len).sum::<usize>()})))
            .bind(Json(json!([doc]))).bind(doc).bind(Json(completed.unit_ids)).bind(Json(completed.written)).bind(Json(&completed.ann)).execute(&mut **tx).await.map_err(db)?.rows_affected();
        if changed != 1 {
            return Err(Error::NotFound("Retain operation no longer exists".into()));
        }
        Ok(())
    }

    /// Clear the semantic refresh checkpoint after a successful post-commit pass.
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn complete_retain_ann(
        &self,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        doc: &str,
    ) -> Result<()> {
        crate::bank_commit!(self, s, bank, async |tx| {
            Self::complete_retain_ann_in(tx, s, bank, operation, doc).await
        })
        .await
    }

    /// Clear the semantic refresh checkpoint in a bank transaction.
    /// # Errors
    /// Propagates storage errors and reports a missing operation.
    pub async fn complete_retain_ann_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        doc: &str,
    ) -> Result<()> {
        let changed = sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET result_metadata=result_metadata #- ARRAY['retain_ann_pending',$3::text],updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2",s.qualify("async_operations"))))
            .bind(bank).bind(operation).bind(doc).execute(&mut **tx).await.map_err(db)?.rows_affected();
        if changed != 1 {
            return Err(Error::NotFound("Retain operation no longer exists".into()));
        }
        Ok(())
    }

    /// Queue the bank's consolidation pass unless one is already pending.
    ///
    /// # Errors
    /// Propagates database failures.
    pub async fn queue_retain_consolidation_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<()> {
        Self::enqueue_consolidation_in(tx, s, bank, &crate::ConsolidationTask::default()).await?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum SemanticSeeds {
    Proposed,
    Committed,
}

pub(crate) fn semantic_query(units: &str, seeds: SemanticSeeds, limit: i64) -> String {
    let (source, position, kind, excluded, minimum, nonself) = match seeds {
        SemanticSeeds::Proposed => (
            "unnest($2::public.vector[],$3::bigint[]) AS i(embedding,position)".into(),
            "i.position",
            "$4",
            "$5",
            "$6",
            "true",
        ),
        SemanticSeeds::Committed => (
            format!(
                "(SELECT id,embedding FROM {units} WHERE bank_id=$1 AND fact_type=$3 AND id=ANY($2) AND embedding IS NOT NULL) i"
            ),
            "i.id",
            "$3",
            "$4",
            "$5",
            "id<>i.id",
        ),
    };
    format!("SELECT {position},n.id,1 - n.distance FROM {source}
        CROSS JOIN LATERAL (
            SELECT id,embedding OPERATOR(public.<=>) i.embedding AS distance
            FROM {units} WHERE bank_id=$1 AND fact_type={kind} AND embedding IS NOT NULL AND NOT(id=ANY({excluded})) AND {nonself}
            ORDER BY embedding OPERATOR(public.<=>) i.embedding LIMIT {limit}
        ) n WHERE n.distance <= 1 - {minimum}")
}

// Each precedence branch is disjoint. Its nearest twenty on either side
// contain every candidate that can survive the overall distance/id top-k.
fn temporal_query(units: &str) -> String {
    temporal_query_for(
        units,
        "unnest($2::timestamptz[], $3::text[]) WITH ORDINALITY i(at,kind,position)",
        "NOT(id=ANY($4))",
    )
}

/// Indexed top-20 temporal neighbors of committed units, excluding the source itself.
pub(crate) fn committed_temporal_query(units: &str) -> String {
    let seeds = format!(
        "(SELECT id AS position,fact_type AS kind,coalesce(occurred_start,mentioned_at,event_date) AS at FROM {units} WHERE bank_id=$1 AND id=ANY($2)) i"
    );
    temporal_query_for(units, &seeds, "id<>i.position")
}

fn temporal_query_for(units: &str, seeds: &str, exclusion: &str) -> String {
    let mut branches = Vec::with_capacity(6);
    for (date, precedence) in [
        ("occurred_start", ""),
        ("mentioned_at", "occurred_start IS NULL AND "),
        (
            "event_date",
            "occurred_start IS NULL AND mentioned_at IS NULL AND ",
        ),
    ] {
        for (comparison, boundary, direction) in [
            (">=", "<= i.at + interval '24 hours'", "ASC"),
            ("<", ">= i.at - interval '24 hours'", "DESC"),
        ] {
            branches.push(format!(
                "(SELECT id,abs(extract(epoch FROM ({date}-i.at)))::float8 AS distance
                  FROM {units} WHERE bank_id=$1 AND fact_type=i.kind AND {exclusion}
                  AND {precedence}{date} {comparison} i.at AND {date} {boundary}
                  ORDER BY {date} {direction},id LIMIT 20)"
            ));
        }
    }
    format!(
        "SELECT i.position,n.id,greatest(0.3,1 - n.distance/86400)
         FROM {seeds}
         CROSS JOIN LATERAL (
           SELECT id,distance FROM ({}) AS nearest ORDER BY distance,id LIMIT 20
         ) n WHERE i.at IS NOT NULL",
        branches.join(" UNION ALL ")
    )
}

fn append_neighbors(
    neighbors: &mut Vec<RetainNeighbor>,
    rows: Vec<(i64, MemoryId, f64)>,
    batch: usize,
    temporal: bool,
) -> Result<()> {
    for (position, other, weight) in rows {
        let index = usize::try_from(position - 1)
            .map_err(|_| Error::Upstream("Invalid retain neighbor index".into()))?
            + batch * 100;
        neighbors.push(RetainNeighbor {
            index,
            other,
            temporal,
            weight: weight.clamp(0.0, 1.0),
        });
    }
    Ok(())
}

pub(crate) async fn invalidate_retain_observations(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    ids: &[MemoryId],
) -> Result<Vec<MemoryId>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let units = s.qualify("memory_units");
    let stale: Vec<MemoryId> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT id FROM {units} WHERE bank_id=$1 AND fact_type='observation' AND source_memory_ids && $2"
        ))).bind(bank).bind(ids).fetch_all(&mut **tx).await.map_err(db)?;
    invalidate_known_observations(tx, s, bank, &stale).await?;
    Ok(stale)
}

pub(crate) async fn invalidate_known_observations(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    stale: &[MemoryId],
) -> Result<()> {
    let units = s.qualify("memory_units");
    if !stale.is_empty() {
        archive_units(tx, s, bank, stale, Some("source_updated")).await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE bank_id=$1 AND observation_id=ANY($2)",
            s.qualify("observation_history")
        )))
        .bind(bank)
        .bind(stale)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "WITH removed AS (
                    DELETE FROM {units} WHERE bank_id=$1 AND id=ANY($2) RETURNING source_memory_ids
                 )
                 UPDATE {units} SET consolidated_at=NULL WHERE bank_id=$1
                 AND id IN (SELECT unnest(source_memory_ids) FROM removed)"
        )))
        .bind(bank)
        .bind(stale)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
    }
    Ok(())
}
