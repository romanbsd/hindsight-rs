//! Storage operations used by the retain coordinator.

use hs_core::{
    Error, Result,
    types::{EntityId, FactType, JsonObject, LinkType, MemoryId, OperationId},
};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::types::Json;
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
        let identity = crate::banks::bank_identity_in(tx, s, bank, true).await?;
        if identity != Some(bank_identity) {
            return Err(Error::NotFound("Retain bank no longer exists".into()));
        }
        let row = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT content_hash,updated_at FROM {} WHERE bank_id=$1 AND id=$2 FOR UPDATE",
            s.qualify("documents")
        )))
        .bind(bank)
        .bind(document)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?;
        let current = row
            .as_ref()
            .map(crate::documents::decode_version)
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

    /// Read retain progress without receiving the source payload.
    ///
    /// # Errors
    /// Propagates database errors.
    pub async fn retain_progress(
        &self,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
    ) -> Result<Option<Value>> {
        let value: Option<Option<Json<Value>>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT result_metadata FROM {} WHERE bank_id=$1 AND operation_id=$2",
            s.qualify("async_operations")
        )))
        .bind(bank)
        .bind(operation)
        .fetch_optional(&mut *self.acquire().await?)
        .await
        .map_err(db)?;
        Ok(value.flatten().map(|value| value.0))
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
        self.with_bank_commit(s, bank, async |tx| {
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

#[cfg(test)]
mod plan_benchmarks {
    use super::*;
    use hs_core::types::Document;
    use std::time::Instant;

    #[derive(Debug, PartialEq, Eq, Deserialize)]
    struct ChunkWire {
        id: String,
        index: i32,
        hash: Option<String>,
        has_text: bool,
        text: Option<String>,
    }

    #[derive(Debug, PartialEq, Eq, Deserialize)]
    struct UnitWire {
        chunk_id: Option<String>,
        ids: Vec<MemoryId>,
        at: Option<Timestamp>,
    }

    /// An alternative single-statement read with one copy of the body and
    /// separate ordered chunk and grouped fact projections.
    type SnapshotRow = (
        Json<Document>,
        bool,
        Json<Vec<ChunkWire>>,
        Json<Vec<UnitWire>>,
    );

    async fn snapshot(
        store: &PgStore,
        s: &Schema<'_>,
        document: &str,
        tail: bool,
    ) -> (Document, bool, Vec<ChunkWire>, Vec<UnitWire>) {
        let sql = format!(
            "WITH doc AS MATERIALIZED (
                SELECT id,bank_id,content_hash,created_at,updated_at,retain_params,tags,
                    file_storage_key,file_original_name,file_content_type,
                    CASE WHEN $2 THEN original_text END AS original_text,
                    original_text IS NOT NULL AS has_text
                FROM {docs} WHERE bank_id='bank' AND id=$1
             ), chunk_rows AS (
                SELECT chunk_id AS id,chunk_index AS index,content_hash AS hash,
                    octet_length(chunk_text)>0 AS has_text,
                    CASE WHEN $2 AND chunk_index >= max(chunk_index) OVER ()-1 THEN chunk_text END AS text
                FROM {chunks} WHERE bank_id='bank' AND document_id=$1
             ), unit_rows AS (
                SELECT chunk_id,array_agg(id ORDER BY mentioned_at NULLS LAST,created_at,id) AS ids,
                    min(mentioned_at) AS at
                FROM {units} WHERE bank_id='bank' AND document_id=$1
                    AND fact_type IN ('world','experience') GROUP BY chunk_id
             )
             SELECT to_jsonb(d)-'has_text',d.has_text,
                  coalesce((SELECT jsonb_agg(to_jsonb(c) ORDER BY c.index) FROM chunk_rows c),'[]'),
                  coalesce((SELECT jsonb_agg(to_jsonb(u)) FROM unit_rows u),'[]') FROM doc d",
            docs=s.qualify("documents"), chunks=s.qualify("chunks"), units=s.qualify("memory_units")
        );
        let (doc, present, chunks, mut units): SnapshotRow =
            sqlx::query_as(sqlx::AssertSqlSafe(sql.clone()))
                .bind(document)
                .bind(tail)
                .fetch_one(store.pool())
                .await
                .unwrap();
        units.0.sort_by(|a, b| a.chunk_id.cmp(&b.chunk_id));
        (doc.0, present, chunks.0, units.0)
    }

    #[tokio::test]
    #[ignore = "release-mode PostgreSQL 18 retain planning snapshot benchmark"]
    async fn benchmark_retain_plan_snapshot() {
        let config = hs_core::config::HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_retain_snapshot_{}", Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        store.migrate(&schema).await.unwrap();
        store
            .ensure_bank(&schema, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        for count in [4, 100, 1000] {
            let doc = format!("doc{count}");
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(id,bank_id,original_text) VALUES($1,'bank',repeat('Compiler source evidence. ',$2))",schema.qualify("documents"))))
                .bind(&doc).bind(count*40).execute(store.pool()).await.unwrap();
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(chunk_id,document_id,bank_id,chunk_index,chunk_text,content_hash)
                SELECT $1||'_'||n,$1,'bank',n,repeat('Compiler evidence. ',40),'hash'||n FROM generate_series(0,$2-1) n",schema.qualify("chunks"))))
                .bind(&doc).bind(count).execute(store.pool()).await.unwrap();
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,document_id,chunk_id,text,mentioned_at)
                SELECT 'bank',$1,$1||'_'||n,'source fact',now() FROM generate_series(0,$2-1) n CROSS JOIN generate_series(1,5)",schema.qualify("memory_units"))))
                .bind(&doc).bind(count).execute(store.pool()).await.unwrap();
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,document_id,chunk_id,text) VALUES('bank',$1,NULL,'unassigned')",schema.qualify("memory_units"))))
                .bind(&doc).execute(store.pool()).await.unwrap();
            for tail in [false, true] {
                let mut times = [Vec::new(), Vec::new()];
                for round in 0..7 {
                    let mut results = Vec::new();
                    for which in [round % 2, 1 - round % 2] {
                        let start = Instant::now();
                        let result = if which == 0 {
                            let (document, present) = store
                                .get_retain_document(&schema, "bank", &doc, tail)
                                .await
                                .unwrap()
                                .unwrap();
                            let (chunks, units) = tokio::try_join!(
                                store.get_retain_chunks(&schema, "bank", &doc, tail),
                                store.retained_chunk_units(&schema, "bank", &doc)
                            )
                            .unwrap();
                            times[which].push(start.elapsed());
                            let chunks = chunks
                                .into_iter()
                                .map(|c| ChunkWire {
                                    id: c.id,
                                    index: c.index,
                                    hash: c.hash,
                                    has_text: c.has_text,
                                    text: c.text,
                                })
                                .collect();
                            let mut units: Vec<_> = units
                                .into_iter()
                                .map(|u| UnitWire {
                                    chunk_id: u.chunk_id,
                                    ids: u.ids,
                                    at: u.at,
                                })
                                .collect();
                            units.sort_by(|a, b| a.chunk_id.cmp(&b.chunk_id));
                            (document, present, chunks, units)
                        } else {
                            let result = snapshot(&store, &schema, &doc, tail).await;
                            times[which].push(start.elapsed());
                            result
                        };
                        results.push(result);
                    }
                    assert_eq!(results[0], results[1]);
                }
                for sample in &mut times {
                    sample.sort_unstable();
                }
                println!(
                    "retain snapshot chunks={count} tail={tail}: parallel reads {:?}, combined snapshot {:?}",
                    times[0][3], times[1][3]
                );
            }
        }
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(&name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
}

#[cfg(test)]
mod transfer_temporal_benchmark {
    use super::*;
    use hs_core::config::HindsightConfig;
    use std::time::Instant;

    #[tokio::test]
    #[ignore = "release benchmark, disposable PostgreSQL 18"]
    async fn benchmark_transfer_pass2_indexed_temporal() {
        let mut config: HindsightConfig =
            serde_json::from_value(serde_json::json!({"llm":{"provider":"none"}})).unwrap();
        config.database_url = Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap());
        config.db_pool_min_size = 0;
        config.database_schema = format!("transfer_dates_{}", uuid::Uuid::new_v4().simple());
        let s = Schema::new(&config.database_schema).unwrap();
        let store = PgStore::connect(&config).await.unwrap();
        store.migrate(&s).await.unwrap();
        store.ensure_embedding_dimension(&s, 3).await.unwrap();
        let bank = "date-transfer";
        store
            .ensure_bank(&s, bank, &crate::BankDefaults::default())
            .await
            .unwrap();
        let units = s.qualify("memory_units");
        // Mixed date precedence, duplicate timestamps, nulls and two fact types.
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {units}(bank_id,text,fact_type,occurred_start,mentioned_at,event_date)
            SELECT $1,'fact '||n,CASE WHEN n%5=0 THEN 'experience' ELSE 'world' END,
            CASE WHEN n%4=0 THEN t END,
            CASE WHEN n%4 IN (0,1) THEN t-interval '30 minutes' END,
            CASE WHEN n%4<>3 THEN t+interval '30 minutes' END
            FROM generate_series(1,30000) n CROSS JOIN LATERAL
            (SELECT '2025-01-01'::timestamptz + (n/5)*interval '1 hour' AS t) d"
        )))
        .bind(bank)
        .execute(store.pool())
        .await
        .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {units}")))
            .execute(store.pool())
            .await
            .unwrap();
        let ids: Vec<MemoryId> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT id FROM {units} WHERE bank_id=$1 ORDER BY id LIMIT 500"
        )))
        .bind(bank)
        .fetch_all(store.pool())
        .await
        .unwrap();
        let before = format!("SELECT i.id as source,n.id as destination,greatest(0.3,1-n.distance/86400) AS weight
            FROM {units} i CROSS JOIN LATERAL(
              SELECT m.id,abs(extract(epoch FROM (coalesce(m.occurred_start,m.mentioned_at,m.event_date)-coalesce(i.occurred_start,i.mentioned_at,i.event_date))))::float8 AS distance
              FROM {units} m WHERE m.bank_id=$1 AND m.fact_type=i.fact_type AND m.id<>i.id
              AND coalesce(m.occurred_start,m.mentioned_at,m.event_date) BETWEEN coalesce(i.occurred_start,i.mentioned_at,i.event_date)-interval '24 hours' AND coalesce(i.occurred_start,i.mentioned_at,i.event_date)+interval '24 hours'
              ORDER BY distance,m.id LIMIT 20
            ) n WHERE i.bank_id=$1 AND i.id=ANY($2) ORDER BY source,destination");
        let after = format!(
            "SELECT * FROM ({}) n(source,destination,weight) ORDER BY source,destination",
            committed_temporal_query(&units)
        );
        let mut baseline = Vec::new();
        let mut indexed = Vec::new();
        let mut expected = None;
        for round in 0..4 {
            for old in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                let rows: Vec<(MemoryId, MemoryId, f64)> = sqlx::query_as(sqlx::AssertSqlSafe(
                    (if old { &before } else { &after }).clone(),
                ))
                .bind(bank)
                .bind(&ids)
                .fetch_all(store.pool())
                .await
                .unwrap();
                let elapsed = start.elapsed();
                assert!(rows.len() > 500, "fixture must produce temporal edges");
                assert_eq!(&rows, expected.get_or_insert_with(|| rows.clone()));
                if round > 0 {
                    if old {
                        baseline.push(elapsed);
                    } else {
                        indexed.push(elapsed);
                    }
                }
            }
        }
        baseline.sort_unstable();
        indexed.sort_unstable();
        println!(
            "TRANSFER pass2 #9 30k facts/500 seeds: {:?} -> {:?}, {} identical edges",
            baseline[1],
            indexed[1],
            expected.unwrap().len()
        );
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(s.as_str())
        )))
        .execute(store.pool())
        .await
        .unwrap();
        store.pool().close().await;
    }
}
