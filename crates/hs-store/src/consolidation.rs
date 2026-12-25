//! Batched observation retrieval, operation coalescing and version guards.
use std::{collections::BTreeSet, sync::Arc};

use hs_core::{
    Error, Result,
    types::{FactType, MemoryId, OperationId},
};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{Connection, PgConnection, Row, postgres::PgRow, types::Json};
use uuid::Uuid;

use crate::{
    NewOperation, PgStore, PgTx, Schema, Vector, db,
    recall::{RecallSource, tokenize_query},
    to_pg_time,
    webhooks::WebhookEvent,
};

/// Persisted scheduling inputs. Missing scope filters mean the whole bank.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConsolidationTask {
    pub caller_requested: bool,
    pub observation_scopes: Option<Vec<Vec<String>>>,
    pub pending_refresh_tags: Vec<String>,
}

/// The small scheduling projection used before selecting a fair round.
#[derive(Clone, Debug)]
pub struct ConsolidationHeader {
    pub id: MemoryId,
    pub updated_at: Timestamp,
    pub tags: Vec<String>,
    pub observation_scopes: Option<Value>,
}

/// Only the fields needed to plan and validate an observation rewrite.
#[derive(Clone, Debug)]
pub struct ConsolidationUnit {
    pub id: MemoryId,
    pub text: String,
    pub event_date: Option<Timestamp>,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
    pub fact_type: FactType,
    pub updated_at: Timestamp,
    pub tags: Vec<String>,
    pub source_memory_ids: Option<Vec<MemoryId>>,
    pub observation_scopes: Option<Value>,
}

pub(crate) const PENDING_CONSOLIDATION: &str = " AND m.fact_type IN ('world','experience') AND m.consolidated_at IS NULL AND m.consolidation_failed_at IS NULL";

pub(crate) const CONSOLIDATION_COLUMNS: &str = "m.id,m.text,m.event_date,m.occurred_start,m.occurred_end,m.mentioned_at,m.fact_type,m.updated_at,m.tags,m.source_memory_ids,m.observation_scopes";

pub(crate) fn decode_consolidation_unit(row: &PgRow) -> Result<ConsolidationUnit> {
    use crate::types::{moment, optional_json, optional_moment};
    Ok(ConsolidationUnit {
        id: row.try_get("id").map_err(db)?,
        text: row.try_get("text").map_err(db)?,
        event_date: optional_moment(row, "event_date")?,
        occurred_start: optional_moment(row, "occurred_start")?,
        occurred_end: optional_moment(row, "occurred_end")?,
        mentioned_at: optional_moment(row, "mentioned_at")?,
        fact_type: row
            .try_get::<crate::PgFactType, _>("fact_type")
            .map_err(db)?
            .0,
        updated_at: moment(row, "updated_at")?,
        tags: row.try_get("tags").map_err(db)?,
        source_memory_ids: row.try_get("source_memory_ids").map_err(db)?,
        observation_scopes: optional_json(row, "observation_scopes")?,
    })
}

/// Source evidence displayed in the prompt.
#[derive(Clone, Debug)]
pub struct ConsolidationEvidence {
    pub id: MemoryId,
    pub text: String,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
}

/// Evidence retrieved as a bounded prefix; incomplete items require a
/// token-safe rejection or full hydration before including them in a prompt.
pub struct ConsolidationEvidencePrefix {
    pub evidence: ConsolidationEvidence,
    pub complete: bool,
}

fn decode_evidence(row: &PgRow) -> Result<ConsolidationEvidence> {
    use crate::types::optional_moment;
    Ok(ConsolidationEvidence {
        id: row.try_get("id").map_err(db)?,
        text: row.try_get("text").map_err(db)?,
        occurred_start: optional_moment(row, "occurred_start")?,
        occurred_end: optional_moment(row, "occurred_end")?,
        mentioned_at: optional_moment(row, "mentioned_at")?,
    })
}

impl PgStore {
    /// Hydrate only the fields used by consolidation.
    /// # Errors
    /// Propagates database and decoding failures.
    pub async fn consolidation_units(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<Vec<ConsolidationUnit>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.acquire().await?;
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!(
            "SELECT {CONSOLIDATION_COLUMNS} FROM {} m WHERE m.bank_id=$1 AND m.id=ANY($2)",
            s.qualify("memory_units")
        )))
        .bind(bank)
        .bind(ids)
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        rows.iter().map(decode_consolidation_unit).collect()
    }

    /// Fetch only the text and temporal fields of evidence.
    /// # Errors
    /// Propagates database and decoding failures.
    pub async fn consolidation_evidence(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<Vec<ConsolidationEvidence>> {
        self.evidence_rows(s, bank, ids, false).await
    }

    /// Only empty texts fit a zero evidence token budget.
    /// # Errors
    /// Propagates database and decoding failures.
    pub async fn consolidation_empty_evidence(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<Vec<ConsolidationEvidence>> {
        self.evidence_rows(s, bank, ids, true).await
    }

    async fn evidence_rows(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
        empty_only: bool,
    ) -> Result<Vec<ConsolidationEvidence>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.acquire().await?;
        let empty = if empty_only {
            " AND octet_length(text)=0"
        } else {
            ""
        };
        let rows = sqlx::query(sqlx::AssertSqlSafe(format!("SELECT id,text,occurred_start,occurred_end,mentioned_at FROM {} WHERE bank_id=$1 AND id=ANY($2){empty}",s.qualify("memory_units"))))
            .bind(bank).bind(ids).fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter().map(decode_evidence).collect()
    }

    /// Fetch source prefixes without transferring arbitrarily large evidence text.
    /// # Errors
    /// Rejects invalid prefix bounds and propagates database errors.
    pub async fn consolidation_evidence_prefixes(
        &self,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
        chars: i32,
    ) -> Result<Vec<ConsolidationEvidencePrefix>> {
        if chars < 0 {
            return Err(Error::BadRequest("Negative evidence prefix bound".into()));
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.acquire().await?;
        let rows=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT id,left(text,$3) AS text,octet_length(text) AS full_bytes,occurred_start,occurred_end,mentioned_at FROM {} WHERE bank_id=$1 AND id=ANY($2)",s.qualify("memory_units"))))
            .bind(bank).bind(ids).bind(chars).fetch_all(&mut *conn).await.map_err(db)?;
        rows.iter()
            .map(|row| {
                let evidence = decode_evidence(row)?;
                let bytes: i32 = row.try_get("full_bytes").map_err(db)?;
                Ok(ConsolidationEvidencePrefix {
                    complete: usize::try_from(bytes)
                        .is_ok_and(|bytes| bytes == evidence.text.len()),
                    evidence,
                })
            })
            .collect()
    }

    /// Check only source versions before performing model work.
    /// # Errors
    /// Returns Replan if a fact changed or is no longer eligible.
    pub async fn check_consolidation_sources(
        &self,
        s: &Schema<'_>,
        bank: &str,
        facts: &[Arc<ConsolidationUnit>],
    ) -> Result<()> {
        let mut conn = self.acquire().await?;
        check_snapshot(&mut conn, s, bank, facts, &[], false).await
    }
}

/// A query embedding and its corresponding fact text.
pub struct ConsolidationProbe<'a> {
    pub id: MemoryId,
    pub text: &'a str,
    pub embedding: &'a [f32],
}

/// A semantic dedup probe with its own excluded update target.
pub struct ConsolidationTwinProbe<'a> {
    pub embedding: &'a [f32],
    pub exclude: Option<MemoryId>,
}

/// One ranked hit in a fact's related-observation search.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsolidationHit {
    pub fact: MemoryId,
    pub observation: MemoryId,
    pub source: RecallSource,
}

fn hit_source(arm: i32) -> RecallSource {
    if arm == 0 {
        RecallSource::Semantic
    } else {
        RecallSource::Keyword
    }
}
fn decode_hit(row: &PgRow) -> Result<ConsolidationHit> {
    Ok(ConsolidationHit {
        fact: row.try_get("fact").map_err(db)?,
        observation: row.try_get("observation").map_err(db)?,
        source: hit_source(row.try_get("arm").map_err(db)?),
    })
}

/// The limits shared by all probes in one consolidation batch.
pub struct ConsolidationSearch<'a> {
    pub scope: &'a [String],
    pub probes: &'a [ConsolidationProbe<'a>],
    pub limit: i64,
    pub min_semantic: f64,
    pub min_keyword: f64,
    pub keywords: bool,
}

impl PgStore {
    /// One LATERAL search per input row, in a single round trip (D-032).
    /// # Errors
    /// Rejects invalid limits or vectors and propagates database errors.
    pub async fn consolidation_candidates(
        &self,
        s: &Schema<'_>,
        bank: &str,
        search: &ConsolidationSearch<'_>,
    ) -> Result<Vec<ConsolidationHit>> {
        if !(1..=10_000).contains(&search.limit)
            || !(-1.0..=1.0).contains(&search.min_semantic)
            || !search.min_keyword.is_finite()
            || search.min_keyword < 0.0
        {
            return Err(Error::BadRequest(
                "Invalid consolidation search limits".into(),
            ));
        }
        if search.probes.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::with_capacity(search.probes.len());
        let mut embeddings = Vec::with_capacity(search.probes.len());
        let mut queries = Vec::with_capacity(search.probes.len());
        for probe in search.probes {
            crate::recall::validate_embedding(probe.embedding)?;
            ids.push(probe.id);
            embeddings.push(Vector::from(probe.embedding.to_vec()));
            let mut terms = if search.keywords {
                tokenize_query(probe.text)
            } else {
                Vec::new()
            };
            terms.truncate(self.bm25_max_query_terms);
            queries.push(terms.join(" | "));
        }
        let table = s.qualify("memory_units");
        // Empty scope is deliberately untagged; a shared pass must not expose scoped observations.
        let scope_predicate = if search.scope.is_empty() {
            "m.tags='{}'::varchar[] AND cardinality($5::varchar[])=0"
        } else {
            "m.tags @> $5::varchar[]"
        };
        let mut conn = self.acquire().await?;
        let mut tx = conn.begin().await.map_err(db)?;
        crate::vectors::set_ann_tuning(&mut tx, search.limit, self.ann_scan_tuples).await?;
        let inputs=
            "WITH inputs AS (SELECT f.id,f.embedding,f.query,f.ord,to_tsquery($8::regconfig,f.query) AS tsq
               FROM unnest($2::uuid[],$3::public.vector[],$4::text[]) WITH ORDINALITY f(id,embedding,query,ord))";
        let search_sql=format!("FROM inputs p CROSS JOIN LATERAL (
               (SELECT m.id,0 AS arm,1-(m.embedding OPERATOR(public.<=>) p.embedding) AS score
                FROM {table} m WHERE m.bank_id=$1 AND m.fact_type='observation' AND {scope_predicate}
                AND m.embedding IS NOT NULL AND (m.embedding OPERATOR(public.<=>) p.embedding)<=1-$6::float8
                ORDER BY m.embedding OPERATOR(public.<=>) p.embedding LIMIT $9)
               UNION ALL
               (SELECT m.id,1 AS arm,ts_rank_cd(m.search_vector,p.tsq)::float8 AS score
                FROM {table} m WHERE m.bank_id=$1 AND m.fact_type='observation' AND {scope_predicate}
                AND $10 AND p.query<>'' AND m.search_vector @@ p.tsq AND ts_rank_cd(m.search_vector,p.tsq) >= $7::float8
                ORDER BY score DESC,m.id LIMIT $9)
             ) h"
        );
        let query = format!(
            "{inputs} SELECT p.id AS fact,h.id AS observation,h.arm {search_sql} ORDER BY p.ord,h.arm,h.score DESC,h.id"
        );
        let rows = sqlx::query(sqlx::AssertSqlSafe(query.clone()))
            .persistent(false)
            .bind(bank)
            .bind(ids)
            .bind(embeddings)
            .bind(queries)
            .bind(search.scope)
            .bind(search.min_semantic)
            .bind(search.min_keyword)
            .bind(&self.text_search_language)
            .bind(search.limit)
            .bind(search.keywords)
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)?;
        rows.iter().map(decode_hit).collect()
    }

    /// Count observations whose tags exactly equal the scope.
    /// # Errors
    /// Propagates database errors.
    pub async fn consolidation_scope_count(
        &self,
        s: &Schema<'_>,
        bank: &str,
        scope: &[String],
        cap: i64,
    ) -> Result<i64> {
        let mut conn = self.acquire().await?;
        Self::consolidation_scope_count_in(&mut conn, s, bank, scope, cap).await
    }

    /// Count at most the supplied cap using the caller's connection or transaction.
    /// # Errors
    /// Propagates database errors.
    pub async fn consolidation_scope_count_in(
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: &str,
        scope: &[String],
        cap: i64,
    ) -> Result<i64> {
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM (SELECT 1 FROM {} WHERE bank_id=$1 AND fact_type='observation' AND tags @> $2::varchar[] AND tags <@ $2::varchar[] LIMIT $3) scoped",s.qualify("memory_units"))))
            .bind(bank).bind(scope).bind(cap).fetch_one(conn).await.map_err(db)
    }

    /// Resolve one semantic twin per probe, in input order with the same scope and ANN settings.
    /// # Errors
    /// Propagates invalid vectors and database errors.
    pub async fn consolidation_twins(
        &self,
        s: &Schema<'_>,
        bank: &str,
        scope: &[String],
        probes: &[ConsolidationTwinProbe<'_>],
        threshold: f64,
    ) -> Result<Vec<Option<ConsolidationUnit>>> {
        if !(-1.0..=1.0).contains(&threshold) {
            return Err(Error::BadRequest(
                "Invalid consolidation dedup threshold".into(),
            ));
        }
        if probes.is_empty() {
            return Ok(Vec::new());
        }
        let mut embeddings = Vec::with_capacity(probes.len());
        let mut excluded = Vec::with_capacity(probes.len());
        for probe in probes {
            crate::recall::validate_embedding(probe.embedding)?;
            embeddings.push(Vector::from(probe.embedding.to_vec()));
            excluded.push(probe.exclude);
        }
        let mut conn = self.acquire().await?;
        let mut tx = conn.begin().await.map_err(db)?;
        crate::vectors::set_ann_tuning(&mut tx, 1, self.ann_scan_tuples).await?;
        let predicate = if scope.is_empty() {
            "m.tags='{}'::varchar[] AND cardinality($2::varchar[])=0"
        } else {
            "m.tags @> $2::varchar[]"
        };
        let table = s.qualify("memory_units");
        let query = format!("SELECT h.*,p.ord FROM unnest($3::public.vector[],$5::uuid[]) WITH ORDINALITY p(embedding,excluded,ord)
             LEFT JOIN LATERAL (SELECT {CONSOLIDATION_COLUMNS} FROM {table} m WHERE m.bank_id=$1 AND m.fact_type='observation' AND {predicate}
                AND (p.excluded IS NULL OR m.id<>p.excluded) AND m.embedding IS NOT NULL
                AND (m.embedding OPERATOR(public.<=>) p.embedding)<=1-$4::float8
                ORDER BY m.embedding OPERATOR(public.<=>) p.embedding LIMIT 1) h ON true ORDER BY p.ord");
        let rows = sqlx::query(sqlx::AssertSqlSafe(query.clone()))
            .persistent(false)
            .bind(bank)
            .bind(scope)
            .bind(embeddings)
            .bind(threshold)
            .bind(excluded)
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)?;
        rows.iter()
            .map(|row| {
                if row
                    .try_get::<Option<MemoryId>, _>("id")
                    .map_err(db)?
                    .is_some()
                {
                    decode_consolidation_unit(row).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect()
    }

    /// Coalesce pending consolidation requests while holding the existing bank lock.
    /// # Errors
    /// Propagates storage and payload decoding errors.
    pub async fn enqueue_consolidation_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        request: &ConsolidationTask,
    ) -> Result<OperationId> {
        Self::enqueue_consolidation_result_in(tx, s, bank, request, false)
            .await
            .map(|result| result.0)
    }

    /// Enqueue consolidation and indicate whether an existing operation was reused.
    ///
    /// # Errors
    /// Propagates storage and payload decoding errors.
    pub async fn enqueue_consolidation_result_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        request: &ConsolidationTask,
        join_running: bool,
    ) -> Result<(OperationId, bool)> {
        #[derive(sqlx::FromRow)]
        struct ExistingConsolidation {
            operation_id: OperationId,
            task_payload: Option<Json<Value>>,
            serialization_key: Option<String>,
            processing: bool,
        }
        let table = s.qualify("async_operations");
        // Only external full-bank manual requests may join another manual sweep.
        // In-flight continuation tasks must still create or merge a pending successor.
        let join_running = join_running
            && request.caller_requested
            && request.observation_scopes.is_none()
            && request.pending_refresh_tags.is_empty();
        let existing: Option<ExistingConsolidation> = sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT operation_id,task_payload,serialization_key,status='processing' AS processing FROM {table} WHERE bank_id=$1 AND operation_type='consolidation' AND task_payload IS NOT NULL AND NOT coalesce(task_payload ? 'round_outcome',false) AND (status='pending' OR ($2 AND status='processing' AND coalesce(task_payload->>'caller_requested','false')='true' AND coalesce(task_payload->'observation_scopes','null'::jsonb)='null'::jsonb)) ORDER BY (status='pending') DESC,created_at,operation_id LIMIT 1 FOR UPDATE")))
            .bind(bank).bind(join_running).fetch_optional(&mut **tx).await.map_err(db)?;
        if let Some(ExistingConsolidation {
            operation_id: id,
            task_payload: payload,
            serialization_key: key,
            processing,
        }) = existing
        {
            if processing {
                return Ok((id, true));
            }
            let mut task: ConsolidationTask = payload
                .as_ref()
                .map_or_else(
                    || Ok(ConsolidationTask::default()),
                    |value| ConsolidationTask::deserialize(&value.0),
                )
                .map_err(anyhow::Error::from)?;
            task.merge(request);
            let merged = task.payload(bank);
            // D-086: identical requests leave the pending operation unchanged.
            if key.as_deref() == Some("consolidation")
                && payload.as_ref().is_some_and(|value| value.0 == merged)
            {
                return Ok((id, true));
            }
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET task_payload=$3,serialization_key='consolidation',updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2")))
                .bind(bank).bind(id).bind(Json(merged)).execute(&mut **tx).await.map_err(db)?;
            return Ok((id, true));
        }
        if join_running && let Some(id) = Self::finished_sweep_in(tx, s, bank).await? {
            return Ok((id, true));
        }
        let id = Uuid::new_v4();
        Self::insert_operation_in(
            tx,
            s,
            bank,
            &NewOperation {
                id,
                operation_type: "consolidation".into(),
                payload: request.payload(bank),
                serialization_key: Some("consolidation".into()),
            },
        )
        .await?;
        Ok((id, false))
    }

    /// Find a manual full-bank sweep that just finished and left nothing to
    /// consolidate (D-086). An empty sweep takes a few milliseconds, so requests from
    /// one burst can arrive after it has completed and would each start another.
    ///
    /// The one-second window only decides which operation answers the request. The
    /// backlog check under the bank lock ensures that no pending fact is skipped.
    async fn finished_sweep_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
    ) -> Result<Option<OperationId>> {
        let id = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT operation_id FROM {}
             WHERE bank_id=$1 AND operation_type='consolidation'
               AND (status='processing' OR (status='completed' AND completed_at>=clock_timestamp()-interval '1 second'))
               AND task_payload ? 'round_outcome'
               AND coalesce(task_payload->>'caller_requested','false')='true'
               AND coalesce(task_payload->'observation_scopes','null'::jsonb)='null'::jsonb
             ORDER BY created_at DESC,operation_id LIMIT 1",
            s.qualify("async_operations")
        )))
        .bind(bank)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?;
        if id.is_some()
            && Self::has_consolidation_backlog_in(tx, s, bank, &crate::tags::TagFilter::default())
                .await?
        {
            return Ok(None);
        }
        Ok(id)
    }

    /// Verify bank incarnation and optional worker operation before writing.
    /// # Errors
    /// Rejects a stale or cancelled operation and propagates database errors.
    pub async fn require_consolidation_job(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        identity: Uuid,
        operation: Option<OperationId>,
    ) -> Result<()> {
        if let Some(operation) = operation {
            Self::lock_consolidation_job(tx, s, bank, identity, operation, None).await?;
        } else {
            require_consolidation_bank(tx, s, bank, identity).await?;
        }
        Ok(())
    }

    /// Verify the processing job and check its durable refresh tags while holding its row lock.
    /// # Errors
    /// Rejects a stale or cancelled operation and propagates database errors.
    pub async fn require_consolidation_job_with_tags(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        identity: Uuid,
        operation: OperationId,
        tags: &[String],
    ) -> Result<bool> {
        Self::lock_consolidation_job(tx, s, bank, identity, operation, Some(tags)).await
    }

    async fn lock_consolidation_job(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        identity: Uuid,
        operation: OperationId,
        tags: Option<&[String]>,
    ) -> Result<bool> {
        let active = "o.bank_id=$1 AND o.operation_id=$2 AND o.operation_type='consolidation' AND o.status='processing'";
        let operations = s.qualify("async_operations");
        let persisted = if let Some(tags) = tags {
            // The operation lock depends on the bank incarnation's key-share lock.
            // Retain the bank-missing error even when the operation has disappeared.
            let (valid, persisted): (bool, Option<bool>) = sqlx::query_as(sqlx::AssertSqlSafe(format!(
                "WITH bank_row AS MATERIALIZED (SELECT internal_id FROM {} WHERE bank_id=$1 FOR KEY SHARE),
                 job AS MATERIALIZED (SELECT coalesce(o.task_payload->'pending_refresh_tags','[]'::jsonb) @> to_jsonb($4::text[]) AS persisted
                     FROM {operations} o JOIN bank_row b ON b.internal_id=$3
                     WHERE {active} FOR UPDATE OF o)
                 SELECT EXISTS(SELECT 1 FROM bank_row WHERE internal_id=$3), (SELECT persisted FROM job)",
                s.qualify("banks")
            ))).bind(bank).bind(operation).bind(identity).bind(tags).fetch_one(&mut **tx).await.map_err(db)?;
            if !valid {
                return Err(Error::NotFound(
                    "Consolidation bank no longer exists".into(),
                ));
            }
            persisted
        } else {
            // The simpler two-statement guard is faster for tag-free jobs.
            require_consolidation_bank(tx, s, bank, identity).await?;
            sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT false FROM {operations} o WHERE {active} FOR UPDATE OF o"
            )))
            .bind(bank)
            .bind(operation)
            .fetch_optional(&mut **tx)
            .await
            .map_err(db)?
        };
        persisted.ok_or(Error::Cancelled)
    }

    /// Reject responses prepared from edited, deleted, or already settled facts and changed observations.
    /// # Errors
    /// Returns `Replan` on a version mismatch.
    pub async fn require_consolidation_snapshot(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        facts: &[Arc<ConsolidationUnit>],
        observations: &[Arc<ConsolidationUnit>],
    ) -> Result<()> {
        check_snapshot(tx, s, bank, facts, observations, true).await
    }

    /// Save refresh tags in the operation payload alongside the committed observations.
    /// # Errors
    /// Propagates storage and payload failures.
    pub async fn save_consolidation_refresh_tags(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        tags: &[String],
    ) -> Result<()> {
        if !tags.is_empty() {
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET task_payload=jsonb_set(task_payload,'{{pending_refresh_tags}}',to_jsonb(ARRAY(SELECT DISTINCT tag FROM unnest(ARRAY(SELECT jsonb_array_elements_text(coalesce(task_payload->'pending_refresh_tags','[]'::jsonb))) || $3::text[]) tag ORDER BY tag))),updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2 AND NOT coalesce(task_payload->'pending_refresh_tags','[]'::jsonb) @> to_jsonb($3::text[])",s.qualify("async_operations"))))
                .bind(bank).bind(operation).bind(tags).execute(&mut **tx).await.map_err(db)?;
        }
        Ok(())
    }

    /// Record a failed input or a provider outage and exclude sources once their retry limit is exhausted.
    /// # Errors
    /// Propagates storage failures.
    pub async fn fail_consolidation_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
        outage_limit: Option<i64>,
    ) -> Result<u64> {
        let table = s.qualify("memory_units");
        let query = if outage_limit.is_some() {
            format!(
                "UPDATE {table} SET consolidation_outage_failures=coalesce(consolidation_outage_failures,0)+1,consolidation_outage_at=clock_timestamp(),consolidation_failed_at=CASE WHEN coalesce(consolidation_outage_failures,0)+1 >= $3 THEN clock_timestamp() ELSE NULL END WHERE bank_id=$1 AND id=ANY($2) AND consolidated_at IS NULL AND consolidation_failed_at IS NULL AND (consolidation_outage_at IS NULL OR consolidation_outage_at <= clock_timestamp() - interval '30 minutes')"
            )
        } else {
            format!(
                "UPDATE {table} SET consolidation_failed_at=clock_timestamp() WHERE bank_id=$1 AND id=ANY($2) AND consolidated_at IS NULL AND consolidation_failed_at IS NULL AND $3::bigint IS NULL"
            )
        };
        let failed:i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("WITH prior AS MATERIALIZED (SELECT count(*) AS failed FROM {table} WHERE bank_id=$1 AND id=ANY($2) AND consolidation_failed_at IS NOT NULL), changed AS ({query} RETURNING consolidation_failed_at) SELECT (SELECT failed FROM prior)+(SELECT count(*) FROM changed WHERE consolidation_failed_at IS NOT NULL)")))
            .bind(bank).bind(ids).bind(outage_limit).fetch_one(&mut **tx).await.map_err(db)?;
        u64::try_from(failed).map_err(|error| anyhow::Error::from(error).into())
    }

    /// Enqueue the final-round lifecycle deliveries and refresh jobs in submission order.
    /// # Errors
    /// Propagates database failures.
    pub async fn queue_consolidation_completion_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        tags: &[String],
        data: &Value,
        source: OperationId,
    ) -> Result<usize> {
        let refreshing = json!({"bank_id":bank});
        let mut events = self
            .webhook_delivery_tasks_in(
                tx,
                s,
                bank,
                &[
                    WebhookEvent::new("consolidation.refreshing_mental_models", &refreshing),
                    WebhookEvent::new("consolidation.completed", data),
                ],
                Some(source),
            )
            .await?;
        let refreshes = Self::due_consolidation_models_in(tx, s, bank, tags).await?;
        let scheduled = refreshes.len();
        let completed = events.pop().unwrap_or_default();
        let mut operations = events.pop().unwrap_or_default();
        operations.extend(refreshes);
        operations.extend(completed);
        Self::insert_operations_in(tx, s, bank, &operations).await?;
        Ok(scheduled)
    }

    /// Enqueue subscribed consolidation events as durable worker delivery tasks.
    /// # Errors
    /// Propagates database failures.
    pub async fn queue_consolidation_event_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        event: &str,
        data: &Value,
        source: OperationId,
    ) -> Result<()> {
        let tasks = self
            .webhook_delivery_tasks_in(tx, s, bank, &[WebhookEvent::new(event, data)], Some(source))
            .await?;
        Self::insert_operations_in(tx, s, bank, tasks.first().map_or(&[], Vec::as_slice)).await?;
        Ok(())
    }

    /// Check the final backlog under the bank commit lock.
    /// # Errors
    /// Propagates invalid filters and database failures.
    pub async fn has_consolidation_backlog_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        filter: &crate::tags::TagFilter,
    ) -> Result<bool> {
        let mut query = sqlx::QueryBuilder::new(format!(
            "SELECT EXISTS(SELECT 1 FROM {} m WHERE m.bank_id=",
            s.qualify("memory_units")
        ));
        query.push_bind(bank).push(PENDING_CONSOLIDATION);
        filter.push_sql(&mut query, "m.tags")?;
        query.push(")");
        query
            .build_query_scalar()
            .fetch_one(&mut **tx)
            .await
            .map_err(db)
    }

    /// Save the round result in the same transaction as its follow-up and events.
    /// # Errors
    /// Propagates database failures.
    pub async fn checkpoint_consolidation_round_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        outcome: &Value,
    ) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET task_payload=jsonb_set(task_payload,'{{round_outcome}}',$3),updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2",s.qualify("async_operations"))))
                .bind(bank).bind(operation).bind(Json(outcome)).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    /// Persist the completed round time.
    /// # Errors
    /// Propagates database failures.
    pub async fn record_consolidation_round(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        at: Timestamp,
    ) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET last_consolidated_at=$2 WHERE bank_id=$1",
            s.qualify("banks")
        )))
        .bind(bank)
        .bind(to_pg_time(at)?)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(())
    }
}

async fn require_consolidation_bank(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    identity: Uuid,
) -> Result<()> {
    let current = crate::banks::bank_identity_in(tx, s, bank, true).await?;
    if current != Some(identity) {
        return Err(Error::NotFound(
            "Consolidation bank no longer exists".into(),
        ));
    }
    Ok(())
}

async fn check_snapshot(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    facts: &[Arc<ConsolidationUnit>],
    observations: &[Arc<ConsolidationUnit>],
    locked: bool,
) -> Result<()> {
    let lock = if locked { "FOR UPDATE" } else { "" };
    let ids: Vec<_> = facts
        .iter()
        .chain(observations)
        .map(|unit| unit.id)
        .collect();
    let rows = sqlx::query(sqlx::AssertSqlSafe(format!("SELECT id,updated_at,consolidated_at IS NULL AND consolidation_failed_at IS NULL AS pending,fact_type FROM {} WHERE bank_id=$1 AND id=ANY($2) ORDER BY id {lock}",s.qualify("memory_units"))))
            .bind(bank).bind(&ids).fetch_all(conn).await.map_err(db)?;
    let mut versions = std::collections::HashMap::with_capacity(rows.len());
    for row in &rows {
        versions.insert(
            row.try_get::<MemoryId, _>("id").map_err(db)?,
            (
                crate::types::moment(row, "updated_at")?,
                row.try_get::<bool, _>("pending").map_err(db)?,
                row.try_get::<crate::PgFactType, _>("fact_type")
                    .map_err(db)?
                    .0,
            ),
        );
    }
    for unit in facts.iter().chain(observations) {
        if !versions
            .get(&unit.id)
            .is_some_and(|(version, pending, fact_type)| {
                *version == unit.updated_at
                    && *fact_type == unit.fact_type
                    && (unit.fact_type == FactType::Observation || *pending)
            })
        {
            return Err(Error::Replan);
        }
    }
    Ok(())
}

impl ConsolidationTask {
    fn payload(&self, bank: &str) -> Value {
        json!({"type":"consolidation","bank_id":bank,"caller_requested":self.caller_requested,
            "observation_scopes":self.observation_scopes,"pending_refresh_tags":self.pending_refresh_tags})
    }
    fn merge(&mut self, other: &Self) {
        self.caller_requested |= other.caller_requested;
        self.observation_scopes = match (self.observation_scopes.take(), &other.observation_scopes)
        {
            (Some(left), Some(right)) if !left.is_empty() && !right.is_empty() => Some(
                left.into_iter()
                    .chain(right.iter().cloned())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect(),
            ),
            _ => None,
        };
        self.pending_refresh_tags = self
            .pending_refresh_tags
            .drain(..)
            .chain(other.pending_refresh_tags.iter().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coalesces_manual_intent_scope_filters_and_refresh_tags() {
        let mut task = ConsolidationTask {
            caller_requested: false,
            observation_scopes: Some(vec![vec!["a".into()]]),
            pending_refresh_tags: vec!["a".into()],
        };
        task.merge(&ConsolidationTask {
            caller_requested: true,
            observation_scopes: Some(vec![vec!["b".into()], vec!["a".into()]]),
            pending_refresh_tags: vec!["b".into(), "a".into()],
        });
        assert!(task.caller_requested);
        assert_eq!(
            task.observation_scopes,
            Some(vec![vec!["a".to_owned()], vec!["b".to_owned()]])
        );
        assert_eq!(task.pending_refresh_tags, ["a", "b"]);
        task.merge(&ConsolidationTask::default());
        assert_eq!(task.observation_scopes, None);
        assert!(task.caller_requested);
    }
}
