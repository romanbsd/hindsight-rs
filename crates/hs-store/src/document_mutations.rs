//! Scoped document retagging and bounded bulk deletion (D-104).
use crate::{
    PgStore, PgTx, Schema, db, documents::affected_document_units_sql, tags::TagFilter, to_pg_time,
};
use hs_core::{
    Error, RequestContext, Result,
    config::{EntityLabels, HindsightConfig, ObservationScopes},
    scopes::{
        check_observation_write_scopes, check_write_tags, parse_write_scopes, write_scopes_typed,
    },
    types::{MemoryId, OperationId, TagsMatch},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{PgConnection, Postgres, QueryBuilder};
use std::collections::{BTreeMap, HashSet};

/// Mutations that do not re-extract a document.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct DocumentPatch {
    pub tags: Option<Vec<String>>,
    pub add_tags: Option<Vec<String>>,
    pub remove_tags: Option<Vec<String>>,
    pub observation_scopes: Option<ObservationScopes>,
    pub metadata: Option<BTreeMap<String, String>>,
    pub context: Option<String>,
}
impl DocumentPatch {
    /// Validate mutually exclusive replacement and partial tag forms.
    /// # Errors
    /// Rejects ambiguous partial changes.
    pub fn validate(&self) -> Result<()> {
        if self.tags.is_some() && (self.add_tags.is_some() || self.remove_tags.is_some()) {
            return Err(Error::Rejected {
                status: 422,
                reason: "Send either tags or add_tags/remove_tags, not both".into(),
            });
        }
        Ok(())
    }
    fn tags(&self, old: &[String]) -> Vec<String> {
        let removed: HashSet<_> = self.remove_tags.iter().flatten().collect();
        let mut seen = HashSet::new();
        if let Some(tags) = &self.tags {
            tags.iter()
                .filter(|tag| seen.insert(*tag))
                .cloned()
                .collect()
        } else {
            old.iter()
                .filter(|tag| !removed.contains(tag))
                .chain(self.add_tags.iter().flatten())
                .filter(|tag| seen.insert(*tag))
                .cloned()
                .collect()
        }
    }
}

/// Every supplied selector matches; an empty selector is forbidden.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct DocumentSelector {
    pub document_ids: Option<Vec<String>>,
    pub id_prefix: Option<String>,
    pub tags: Option<Vec<String>>,
    pub tags_match: TagsMatch,
    pub metadata: Option<BTreeMap<String, String>>,
    pub start_date: Option<String>,
    pub end_date: Option<String>,
}
impl Default for DocumentSelector {
    fn default() -> Self {
        Self {
            document_ids: None,
            id_prefix: None,
            tags: None,
            tags_match: TagsMatch::AnyStrict,
            metadata: None,
            start_date: None,
            end_date: None,
        }
    }
}
impl DocumentSelector {
    /// Reject missing selectors and malformed time bounds.
    /// # Errors
    /// Rejects an empty selector or invalid range.
    pub fn validate(&self) -> Result<()> {
        if self.id_prefix.as_ref().is_some_and(String::is_empty)
            || (self.document_ids.as_ref().is_none_or(Vec::is_empty)
                && self.id_prefix.is_none()
                && self.tags.as_ref().is_none_or(Vec::is_empty)
                && self.metadata.as_ref().is_none_or(BTreeMap::is_empty)
                && self.start_date.is_none()
                && self.end_date.is_none())
        {
            return Err(Error::BadRequest(
                "Select documents by document_ids, id_prefix, tags, metadata or date range".into(),
            ));
        }
        crate::TimeBounds::parse(self.start_date.as_deref(), self.end_date.as_deref())?;
        Ok(())
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DocumentDeleteCounts {
    pub documents: usize,
    pub memory_units: usize,
    pub observations: usize,
    pub sources_requeued: usize,
}
/// A durable receipt for the original selector and the processed batches.
#[derive(Debug)]
pub struct DocumentDeleteProgress {
    pub counts: DocumentDeleteCounts,
    pub selected: usize,
    pub pending: bool,
    pub finalized: bool,
    pub retired_files: Vec<String>,
}
#[derive(sqlx::FromRow)]
struct DeleteRun {
    documents_selected: i64,
    documents: i64,
    memory_units: i64,
    observations: i64,
    sources_requeued: i64,
    finalized: bool,
    pending: bool,
}
impl TryFrom<DeleteRun> for DocumentDeleteProgress {
    type Error = Error;
    fn try_from(run: DeleteRun) -> Result<Self> {
        let count = |n: i64| usize::try_from(n).map_err(anyhow::Error::from);
        Ok(Self {
            counts: DocumentDeleteCounts {
                documents: count(run.documents)?,
                memory_units: count(run.memory_units)?,
                observations: count(run.observations)?,
                sources_requeued: count(run.sources_requeued)?,
            },
            selected: count(run.documents_selected)?,
            pending: run.pending,
            finalized: run.finalized,
            retired_files: Vec::new(),
        })
    }
}

#[derive(Default)]
struct DocumentDeleteBatch {
    pub documents: usize,
    pub memory_units: usize,
    pub source_ids: Vec<MemoryId>,
    pub affected_ids: Vec<MemoryId>,
    pub observation_ids: Vec<MemoryId>,
    pub co_sources: Vec<MemoryId>,
}
fn label_tag_keys(labels: Option<&EntityLabels>) -> HashSet<String> {
    let groups = labels.map_or(&[][..], EntityLabels::groups);
    groups
        .iter()
        .filter(|group| group["tag"] == true)
        .filter_map(|group| group["key"].as_str().map(str::to_lowercase))
        .collect()
}
struct DocumentTagChange<'a> {
    previous: HashSet<&'a String>,
    new: HashSet<&'a String>,
    added: Vec<&'a String>,
    rename: Option<(&'a String, &'a String)>,
    labels: &'a HashSet<String>,
    changed: bool,
}
impl<'a> DocumentTagChange<'a> {
    fn new(
        previous: &'a [String],
        new: &'a [String],
        labels: &'a HashSet<String>,
        changed: bool,
    ) -> Self {
        let previous: HashSet<_> = previous.iter().collect();
        let new_set: HashSet<_> = new.iter().collect();
        let added: Vec<_> = new.iter().filter(|tag| !previous.contains(tag)).collect();
        let removed: Vec<_> = previous.difference(&new_set).copied().collect();
        let unique_added: Vec<_> = new_set.difference(&previous).copied().collect();
        let rename = match (removed.as_slice(), unique_added.as_slice()) {
            ([old], [new]) => Some((*old, *new)),
            _ => None,
        };
        Self {
            previous,
            new: new_set,
            added,
            rename,
            labels,
            changed,
        }
    }
    fn tags(&self, existing: &[String]) -> Vec<String> {
        if !self.changed {
            return existing.to_vec();
        }
        let mut seen = HashSet::new();
        existing
            .iter()
            .filter(|tag| {
                !self.previous.contains(tag)
                    || self.new.contains(tag)
                    || tag
                        .split_once(':')
                        .is_some_and(|(key, _)| self.labels.contains(&key.to_lowercase()))
            })
            .chain(self.added.iter().copied())
            .filter(|tag| seen.insert(*tag))
            .cloned()
            .collect()
    }
    fn scopes(&self, scopes: Option<ObservationScopes>) -> Option<ObservationScopes> {
        let mut scopes = scopes?;
        if let Some((old, new)) = self.rename
            && let ObservationScopes::Scopes(groups) = &mut scopes
        {
            for tag in groups.iter_mut().flatten() {
                if tag == old {
                    tag.clone_from(new);
                }
            }
        }
        Some(scopes)
    }
}

fn plan_tag_scope(
    tags: &[String],
    stored: Option<&Value>,
    patch: &DocumentPatch,
    change: &DocumentTagChange<'_>,
    ctx: &RequestContext,
) -> Result<(Vec<String>, Option<Value>, bool)> {
    let changed = change.tags(tags);
    let old = parse_write_scopes(stored)?;
    let scopes = patch
        .observation_scopes
        .clone()
        .or_else(|| change.scopes(old.clone()));
    check_write_tags(ctx, &changed)?;
    check_observation_write_scopes(ctx, &changed, scopes.as_ref())?;
    if !TagFilter::matches_groups(&ctx.tag_scope, Some(&changed)) {
        return Err(Error::Forbidden(
            "Memory tags are outside the caller's read scope".into(),
        ));
    }
    let moved =
        write_scopes_typed(tags, old.as_ref())? != write_scopes_typed(&changed, scopes.as_ref())?;
    Ok((changed, scopes.map(|value| json!(value)), moved))
}
#[derive(Serialize)]
struct UnitRetag {
    id: MemoryId,
    tags: Vec<String>,
    scopes: Option<Value>,
    metadata: Value,
    context: Option<String>,
    requeue: bool,
}

#[derive(sqlx::FromRow)]
struct RetagSource {
    id: MemoryId,
    tags: Vec<String>,
    observation_scopes: Option<Value>,
    metadata: Value,
    context: Option<String>,
}

fn plan_unit_changes(
    rows: Vec<RetagSource>,
    patch: &DocumentPatch,
    change: &DocumentTagChange<'_>,
    ctx: &RequestContext,
) -> Result<(Vec<UnitRetag>, Vec<MemoryId>)> {
    let mut changes = Vec::with_capacity(rows.len());
    let mut requeue = Vec::new();
    let metadata = patch.metadata.as_ref().map(|value| json!(value));
    let context = patch
        .context
        .as_ref()
        .map(|text| (!text.is_empty()).then_some(text.as_str()));
    for row in rows {
        let (tags, scopes, scope_moved) = plan_tag_scope(
            &row.tags,
            row.observation_scopes.as_ref(),
            patch,
            change,
            ctx,
        )?;
        let context_changed = context.is_some_and(|value| row.context.as_deref() != value);
        let moved = scope_moved || context_changed;
        if moved {
            requeue.push(row.id);
        }
        if moved
            || row.tags != tags
            || row.observation_scopes != scopes
            || metadata
                .as_ref()
                .is_some_and(|value| *value != row.metadata)
        {
            changes.push(UnitRetag {
                id: row.id,
                tags,
                scopes,
                metadata: metadata.clone().unwrap_or(row.metadata),
                context: context.map_or(row.context, |value| value.map(str::to_owned)),
                requeue: moved,
            });
        }
    }
    Ok((changes, requeue))
}

// A metadata-only update preserves the fact scope. Validate each distinct
// stored tag/scope combination with the same Rust predicate and allowlist as
// the row planner, including explicit scopes and fan-out limits. A legacy
// encoding that the row planner would canonicalize must take that path.
async fn patch_metadata_units(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    document: &str,
    metadata: &BTreeMap<String, String>,
    ctx: &RequestContext,
) -> Result<bool> {
    let units = s.qualify("memory_units");
    let affected = affected_document_units_sql(s, "m.id");
    let prefix = format!("WITH selected AS (SELECT $2::text AS id), affected AS ({affected})");
    let groups:Vec<(Vec<String>,Option<Value>)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("{prefix} SELECT DISTINCT m.tags,m.observation_scopes FROM affected a JOIN {units} m ON m.bank_id=$1 AND m.id=a.id")))
        .bind(bank).bind(document).fetch_all(&mut *conn).await.map_err(db)?;
    for (tags, stored) in groups {
        let scopes = parse_write_scopes(stored.as_ref())?;
        check_write_tags(ctx, &tags)?;
        check_observation_write_scopes(ctx, &tags, scopes.as_ref())?;
        if !TagFilter::matches_groups(&ctx.tag_scope, Some(&tags)) {
            return Err(Error::Forbidden(
                "Memory tags are outside the caller's read scope".into(),
            ));
        }
        if scopes.map(|value| json!(value)) != stored {
            return Ok(false);
        }
    }
    sqlx::query(sqlx::AssertSqlSafe(format!("{prefix} UPDATE {units} m SET metadata=$3,updated_at=clock_timestamp() FROM affected a WHERE m.bank_id=$1 AND m.id=a.id AND m.metadata IS DISTINCT FROM $3")))
        .bind(bank).bind(document).bind(json!(metadata)).execute(conn).await.map_err(db)?;
    Ok(true)
}

#[derive(Serialize)]
struct RetagGroup {
    old_tags: Vec<String>,
    old_scopes: Option<Value>,
    tags: Vec<String>,
    scopes: Option<Value>,
    requeue: bool,
}

#[allow(clippy::too_many_arguments)] // Keep the transaction, patch and trusted scope explicit.
async fn patch_grouped_units(
    store: &PgStore,
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    document: &str,
    patch: &DocumentPatch,
    change: &DocumentTagChange<'_>,
    ctx: &RequestContext,
) -> Result<Option<(Vec<MemoryId>, Vec<MemoryId>)>> {
    let units = s.qualify("memory_units");
    let affected = affected_document_units_sql(s, "m.id");
    let prefix = format!("WITH selected AS (SELECT $2::text AS id), affected AS ({affected})");
    let rows:Vec<(Vec<String>,Option<Value>)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("{prefix} SELECT DISTINCT m.tags,m.observation_scopes FROM affected a JOIN {units} m ON m.bank_id=$1 AND m.id=a.id LIMIT 1025")))
        .bind(bank).bind(document).fetch_all(&mut **tx).await.map_err(db)?;
    if rows.len() > 1024 {
        return Ok(None);
    }
    let mut groups = Vec::with_capacity(rows.len());
    for (old_tags, old_scopes) in rows {
        // Preserve the row planner's normalization for legacy encodings, including JSON null.
        if parse_write_scopes(old_scopes.as_ref())?.map(|value| json!(value)) != old_scopes {
            return Ok(None);
        }
        let (tags, scopes, requeue) =
            plan_tag_scope(&old_tags, old_scopes.as_ref(), patch, change, ctx)?;
        groups.push(RetagGroup {
            old_tags,
            old_scopes,
            tags,
            scopes,
            requeue,
        });
    }
    if groups.is_empty() {
        return Ok(Some((Vec::new(), Vec::new())));
    }
    let context = patch.context.as_deref().filter(|text| !text.is_empty());
    let set_context = patch.context.is_some();
    let metadata = patch.metadata.as_ref().map(|value| json!(value));
    let from = format!(
        " FROM affected a JOIN {units} m ON m.bank_id=$1 AND m.id=a.id JOIN jsonb_to_recordset($3::jsonb) g(old_tags varchar[],old_scopes jsonb,tags varchar[],scopes jsonb,requeue bool) ON m.tags=g.old_tags AND m.observation_scopes IS NOT DISTINCT FROM g.old_scopes"
    );
    let moved = "(g.requeue OR ($4 AND m.context IS DISTINCT FROM $5::text))";
    let requeue = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "{prefix} SELECT m.id{from} WHERE {moved}"
    )))
    .bind(bank)
    .bind(document)
    .bind(sqlx::types::Json(&groups))
    .bind(set_context)
    .bind(context)
    .fetch_all(&mut **tx)
    .await
    .map_err(db)?;
    let stale = crate::retain::invalidate_retain_observations(tx, s, bank, &requeue).await?;
    let sv =
        crate::units::search_vector("$7", "u.fact_type", "u.text", "n.context", "u.text_signals");
    sqlx::query(sqlx::AssertSqlSafe(format!("{prefix}, target AS (SELECT m.id,g.tags,g.scopes,coalesce($6::jsonb,m.metadata) AS metadata,CASE WHEN $4 THEN $5::text ELSE m.context END AS context,{moved} AS requeue{from}) UPDATE {units} u SET tags=n.tags,observation_scopes=n.scopes,metadata=n.metadata,context=n.context,search_vector=CASE WHEN u.context IS DISTINCT FROM n.context THEN {sv} ELSE u.search_vector END,updated_at=clock_timestamp(),consolidated_at=CASE WHEN n.requeue THEN NULL ELSE consolidated_at END,consolidation_failed_at=CASE WHEN n.requeue THEN NULL ELSE consolidation_failed_at END,consolidation_outage_failures=CASE WHEN n.requeue THEN NULL ELSE consolidation_outage_failures END,consolidation_outage_at=CASE WHEN n.requeue THEN NULL ELSE consolidation_outage_at END FROM target n WHERE u.bank_id=$1 AND u.id=n.id AND (n.requeue OR u.tags IS DISTINCT FROM n.tags OR u.observation_scopes IS DISTINCT FROM n.scopes OR u.metadata IS DISTINCT FROM n.metadata OR u.context IS DISTINCT FROM n.context)")))
        .bind(bank).bind(document).bind(sqlx::types::Json(&groups)).bind(set_context).bind(context).bind(metadata).bind(&store.text_search_language).execute(&mut **tx).await.map_err(db)?;
    Ok(Some((requeue, stale)))
}

fn deletion_filter(selector: &DocumentSelector) -> TagFilter {
    TagFilter {
        tags: selector.tags.clone().unwrap_or_default(),
        mode: selector.tags_match,
        groups: Vec::new(),
    }
}

fn push_selected_documents<'a>(
    sql: &mut QueryBuilder<Postgres>,
    s: &Schema<'_>,
    bank: &'a str,
    selector: &'a DocumentSelector,
    filter: &'a TagFilter,
) -> Result<()> {
    selector.validate()?;
    sql.push(format!(
        "SELECT id FROM {} WHERE bank_id=",
        s.qualify("documents")
    ));
    sql.push_bind(bank);
    if let Some(ids) = &selector.document_ids
        && !ids.is_empty()
    {
        sql.push(" AND id=ANY(").push_bind(ids).push(")");
    }
    if let Some(prefix) = &selector.id_prefix {
        sql.push(" AND starts_with(id,").push_bind(prefix).push(")");
    }
    if selector.tags.as_ref().is_some_and(|tags| !tags.is_empty()) {
        filter.push_sql(sql, "tags")?;
    }
    if let Some(metadata) = &selector.metadata
        && !metadata.is_empty()
    {
        sql.push(" AND retain_params->'metadata' @> ")
            .push_bind(json!(metadata))
            .push("::jsonb");
    }
    for (operator, value) in [
        (" >= ", selector.start_date.as_deref()),
        (" < ", selector.end_date.as_deref()),
    ] {
        if let Some(raw) = value {
            sql.push(" AND created_at")
                .push(operator)
                .push_bind(to_pg_time(hs_core::time::parse_iso(
                    raw,
                    &jiff::tz::TimeZone::UTC,
                )?)?);
        }
    }
    Ok(())
}

async fn require_delete_operation(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    operation: OperationId,
    ctx: &RequestContext,
) -> Result<()> {
    ctx.check_cancelled()?;
    let mut sql = QueryBuilder::new(format!(
        "SELECT true FROM {} o WHERE bank_id=",
        s.qualify("async_operations")
    ));
    sql.push_bind(bank)
        .push(" AND operation_id=")
        .push_bind(operation)
        .push(" AND operation_type='delete_documents'");
    if let Some(claim) = &ctx.worker_claim {
        if claim.operation_id != operation {
            return Err(Error::Cancelled);
        }
        sql.push(" AND status='processing' AND worker_id=")
            .push_bind(&claim.worker_id)
            .push(" AND claimed_at=")
            .push_bind(to_pg_time(claim.claimed_at)?);
    } else {
        // Unstamped calls are internal and still require a live operation.
        sql.push(format!(" AND (status IN ('pending','processing') OR (status='completed' AND EXISTS(SELECT 1 FROM {} r WHERE r.operation_id=o.operation_id AND r.finalized)))",s.qualify("document_delete_runs")));
    }
    sql.push(" FOR UPDATE");
    let live: Option<bool> = sql
        .build_query_scalar()
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?;
    if live.is_none() {
        return Err(Error::Cancelled);
    }
    Ok(())
}
async fn initialize_delete_selection(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    operation: OperationId,
    selector: &DocumentSelector,
) -> Result<()> {
    let runs = s.qualify("document_delete_runs");
    // The operation row is locked. Only the first durable resolution inserts
    // a run row; subsequent batches read their remaining targets directly.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {runs}(operation_id) VALUES($1)"
    )))
    .bind(operation)
    .execute(&mut **tx)
    .await
    .map_err(db)?;
    let filter = deletion_filter(selector);
    let mut sql = QueryBuilder::new(format!(
        "INSERT INTO {}(operation_id,document_id) SELECT ",
        s.qualify("document_delete_targets")
    ));
    sql.push_bind(operation).push(", selected.id FROM (");
    push_selected_documents(&mut sql, s, bank, selector, &filter)?;
    sql.push(") selected");
    let selected = sql
        .build()
        .execute(&mut **tx)
        .await
        .map_err(db)?
        .rows_affected();
    let selected = i64::try_from(selected).map_err(anyhow::Error::from)?;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {runs} SET documents_selected=$2 WHERE operation_id=$1"
    )))
    .bind(operation)
    .bind(selected)
    .execute(&mut **tx)
    .await
    .map_err(db)?;
    Ok(())
}
async fn pending_delete_targets(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    operation: OperationId,
    limit: i64,
) -> Result<Option<Vec<String>>> {
    sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT ARRAY(SELECT document_id FROM {} t WHERE t.operation_id=r.operation_id ORDER BY document_id LIMIT $2) FROM {} r WHERE r.operation_id=$1",s.qualify("document_delete_targets"),s.qualify("document_delete_runs"))))
        .bind(operation).bind(limit).fetch_optional(conn).await.map_err(db)
}
async fn read_delete_progress(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    operation: OperationId,
) -> Result<DocumentDeleteProgress> {
    let run:DeleteRun=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT documents_selected,documents,memory_units,observations,sources_requeued,finalized,EXISTS(SELECT 1 FROM {} t WHERE t.operation_id=r.operation_id) AS pending FROM {} r WHERE r.operation_id=$1",s.qualify("document_delete_targets"),s.qualify("document_delete_runs"))))
        .bind(operation).fetch_one(conn).await.map_err(db)?;
    run.try_into()
}
async fn checkpoint_delete_batch(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    operation: OperationId,
    ids: &[String],
    batch: &DocumentDeleteBatch,
) -> Result<DocumentDeleteProgress> {
    let evidence = s.qualify("document_delete_evidence");
    let runs = s.qualify("document_delete_runs");
    let targets = s.qualify("document_delete_targets");
    let operations = s.qualify("async_operations");
    // PG18 returns both row versions after the upsert. Only transitions in
    // the evidence flags contribute to the distinct counters. A previously
    // requeued co-source that is itself deleted subtracts one from the tally.
    // The target and receipt updates use the same locked statement; its reads
    // see the pre-delete target snapshot so exclude the just-retired IDs.
    let run:DeleteRun=sqlx::query_as(sqlx::AssertSqlSafe(format!("WITH flags AS (
        SELECT id,bit_or(flag)::smallint AS flags FROM (
            SELECT unnest($2::uuid[]) AS id,1 AS flag UNION ALL
            SELECT unnest($3::uuid[]) AS id,2 AS flag UNION ALL
            SELECT unnest($4::uuid[]) AS id,4 AS flag
        ) evidence GROUP BY id
    ), changed AS (
        INSERT INTO {evidence} AS e(operation_id,memory_id,flags)
        SELECT $1,id,flags FROM flags
        ON CONFLICT(operation_id,memory_id) DO UPDATE SET flags=e.flags | EXCLUDED.flags
        WHERE e.flags <> (e.flags | EXCLUDED.flags)
        RETURNING ((NEW.flags & 2) <> 0)::integer-coalesce(((OLD.flags & 2) <> 0)::integer,0) AS observation_delta,
                  ((NEW.flags & 5) = 4)::integer-coalesce(((OLD.flags & 5) = 4)::integer,0) AS source_delta
    ), updated AS (
        UPDATE {runs} SET documents=documents+$5,memory_units=memory_units+$6,
        observations=observations+coalesce((SELECT sum(observation_delta) FROM changed),0),
        sources_requeued=sources_requeued+coalesce((SELECT sum(source_delta) FROM changed),0)
        WHERE operation_id=$1
        RETURNING documents_selected,documents,memory_units,observations,sources_requeued,finalized
    ), retired AS (
        DELETE FROM {targets} WHERE operation_id=$1 AND document_id=ANY($7) RETURNING document_id
    ), reported AS (
        UPDATE {operations} o SET result_metadata=coalesce(o.result_metadata,'{{}}')||jsonb_build_object(
            'documents_selected',r.documents_selected,'documents',r.documents,'memory_units',r.memory_units,
            'observations',r.observations,'sources_requeued',r.sources_requeued),updated_at=clock_timestamp()
        FROM updated r WHERE o.operation_id=$1 AND o.bank_id=$8 RETURNING true
    ) SELECT r.*, EXISTS(SELECT 1 FROM {targets} t WHERE t.operation_id=$1 AND NOT t.document_id=ANY($7)) AS pending
      FROM updated r CROSS JOIN reported")))
        .bind(operation).bind(&batch.source_ids).bind(&batch.observation_ids).bind(&batch.co_sources)
        .bind(i64::try_from(batch.documents).map_err(anyhow::Error::from)?)
        .bind(i64::try_from(batch.memory_units).map_err(anyhow::Error::from)?).bind(ids).bind(bank).fetch_one(&mut **tx).await.map_err(db)?;
    run.try_into()
}
async fn write_delete_operation_progress(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    operation: OperationId,
    counts: &DocumentDeleteCounts,
    selected: usize,
) -> Result<()> {
    let mut value = serde_json::to_value(counts).map_err(anyhow::Error::from)?;
    value["documents_selected"] = json!(selected);
    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET result_metadata=coalesce(result_metadata,'{{}}') || $3,updated_at=clock_timestamp() WHERE bank_id=$1 AND operation_id=$2",s.qualify("async_operations"))))
        .bind(bank).bind(operation).bind(value).execute(&mut **tx).await.map_err(db)?;
    Ok(())
}

impl PgStore {
    /// Count the entire deletion selection using a single consistent database snapshot.
    /// # Errors
    /// Rejects invalid selectors and propagates database errors.
    pub async fn preview_document_delete(
        &self,
        s: &Schema<'_>,
        bank: &str,
        selector: &DocumentSelector,
    ) -> Result<DocumentDeleteCounts> {
        let filter = deletion_filter(selector);
        let mut sql = QueryBuilder::new("WITH selected AS MATERIALIZED (");
        push_selected_documents(&mut sql, s, bank, selector, &filter)?;
        let units = s.qualify("memory_units");
        sql.push("), affected AS MATERIALIZED (")
            .push(affected_document_units_sql(s,"m.id,m.fact_type"))
            .push("),
            sources AS MATERIALIZED (SELECT id FROM affected WHERE fact_type IN ('world','experience')),
            source_count AS MATERIALIZED (SELECT count(*)<=512 AS small FROM sources), ");
        // An indexed overlap probe is fast for a small selection. Large arrays
        // make the overlap probe increasingly expensive, so use the set join then.
        sql.push(format!(
            "observations AS MATERIALIZED (
            SELECT o.id,o.source_memory_ids FROM {units} o WHERE o.bank_id="
        ));
        sql.push_bind(bank).push(
            " AND o.fact_type='observation'
            AND (SELECT small FROM source_count)
            AND o.source_memory_ids && ARRAY(SELECT id FROM sources)
            UNION ALL ",
        );
        sql.push(format!(
            "SELECT DISTINCT o.id,o.source_memory_ids FROM {units} o
            CROSS JOIN LATERAL unnest(o.source_memory_ids) AS ref(id)
            JOIN sources s ON s.id=ref.id WHERE o.bank_id="
        ));
        sql.push_bind(bank).push(
            " AND o.fact_type='observation' AND NOT (SELECT small FROM source_count))
            SELECT (SELECT count(*) FROM selected),
                   (SELECT count(*) FROM affected),
                   (SELECT count(*) FROM observations),
                   (SELECT count(DISTINCT source) FROM observations o
                    CROSS JOIN LATERAL unnest(o.source_memory_ids) AS source
                    WHERE NOT EXISTS (SELECT 1 FROM sources s WHERE s.id=source))",
        );
        let (documents, memory_units, observations, sources_requeued): (i64, i64, i64, i64) = sql
            .build_query_as()
            .fetch_one(self.pool())
            .await
            .map_err(db)?;
        let count = |value| usize::try_from(value).map_err(anyhow::Error::from);
        Ok(DocumentDeleteCounts {
            documents: count(documents)?,
            memory_units: count(memory_units)?,
            observations: count(observations)?,
            sources_requeued: count(sources_requeued)?,
        })
    }

    /// Freeze the selection once, delete one target batch, and checkpoint its
    /// distinct counts atomically with the delete. A retry reads only remaining
    /// target IDs; recreating a previously processed document cannot delete it twice.
    /// # Errors
    /// Rejects a stale claim or invalid selector and propagates storage errors.
    pub async fn advance_document_delete(
        &self,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        selector: &DocumentSelector,
        limit: i64,
        ctx: &RequestContext,
    ) -> Result<DocumentDeleteProgress> {
        if !(1..=100).contains(&limit) {
            return Err(Error::BadRequest(
                "Invalid document-delete batch size".into(),
            ));
        }
        if self.llm_trace_delete_with_document == crate::pool::TraceDeletion::WithDocument {
            self.flush_observability().await?;
        }
        self.with_bank_commit(s, bank, async |tx| {
            require_delete_operation(tx, s, bank, operation, ctx).await?;
            let (ids, initialized) =
                if let Some(ids) = pending_delete_targets(tx, s, operation, limit).await? {
                    (ids, false)
                } else {
                    initialize_delete_selection(tx, s, bank, operation, selector).await?;
                    (
                        pending_delete_targets(tx, s, operation, limit)
                            .await?
                            .ok_or(Error::Replan)?,
                        true,
                    )
                };
            if ids.is_empty() {
                let progress = read_delete_progress(tx, s, operation).await?;
                if initialized {
                    write_delete_operation_progress(
                        tx,
                        s,
                        bank,
                        operation,
                        &progress.counts,
                        progress.selected,
                    )
                    .await?;
                }
                return Ok(progress);
            }
            let (mut batch, stale) = read_delete_batch(tx, s, bank, &ids).await?;
            let retired_files = if self.native_file_storage {
                Vec::new()
            } else {
                Self::document_file_keys_in(tx, s, bank, &ids).await?
            };
            batch.documents = usize::try_from(
                Self::delete_document_ids_with_stale_in(
                    tx,
                    s,
                    bank,
                    &ids,
                    &batch.affected_ids,
                    Some(&stale),
                )
                .await?,
            )
            .map_err(anyhow::Error::from)?;
            if self.llm_trace_delete_with_document == crate::pool::TraceDeletion::WithDocument
                && batch.documents > 0
            {
                Self::delete_document_traces_in(tx, s, bank, &ids, &batch.affected_ids).await?;
            }
            let mut progress =
                checkpoint_delete_batch(tx, s, bank, operation, &ids, &batch).await?;
            Self::queue_cloud_cleanup_in(tx, s, bank, &retired_files).await?;
            progress.retired_files = retired_files;
            Ok(progress)
        })
        .await
    }

    /// Persist completion and its optional consolidation operation once. The
    /// scalar receipt survives operation retries; the evidence rows are no longer needed.
    /// # Errors
    /// Rejects a stale claim or an incomplete selection and propagates storage errors.
    pub async fn finish_document_delete(
        &self,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        auto_consolidate: bool,
        ctx: &RequestContext,
    ) -> Result<DocumentDeleteProgress> {
        self.with_bank_commit(s, bank, async |tx| {
            require_delete_operation(tx, s, bank, operation, ctx).await?;
            let mut progress = read_delete_progress(tx, s, operation).await?;
            if progress.pending {
                return Err(Error::Replan);
            }
            if !progress.finalized {
                if auto_consolidate && progress.counts.memory_units > 0 {
                    Self::enqueue_consolidation_in(
                        tx,
                        s,
                        bank,
                        &crate::ConsolidationTask::default(),
                    )
                    .await?;
                }
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "DELETE FROM {} WHERE operation_id=$1",
                    s.qualify("document_delete_evidence")
                )))
                .bind(operation)
                .execute(&mut **tx)
                .await
                .map_err(db)?;
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "UPDATE {} SET finalized=true WHERE operation_id=$1",
                    s.qualify("document_delete_runs")
                )))
                .bind(operation)
                .execute(&mut **tx)
                .await
                .map_err(db)?;
                progress.finalized = true;
            }
            Ok(progress)
        })
        .await
    }

    /// Apply tag/metadata/scope updates atomically and invalidate only moved scopes.
    /// # Errors
    /// Returns missing/unauthorized document or invalid scope errors.
    pub async fn patch_document(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        patch: &DocumentPatch,
        config: &HindsightConfig,
        ctx: &RequestContext,
    ) -> Result<bool> {
        self.patch_document_impl(s, bank, document, patch, config, ctx, true)
            .await
    }

    #[allow(clippy::too_many_arguments)] // The strategy flag permits paired tests against the same transaction and row planner.
    async fn patch_document_impl(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        patch: &DocumentPatch,
        config: &HindsightConfig,
        ctx: &RequestContext,
        set_based_metadata: bool,
    ) -> Result<bool> {
        patch.validate()?;
        let result=self.with_bank_commit(s,bank,async |tx| {
            if !Self::document_write_visible_in(tx,s,bank,document,ctx).await? { return Ok(None); }
            let docs=s.qualify("documents");let units=s.qualify("memory_units");
            let Some((old_tags,params))=sqlx::query_as::<_,(Vec<String>,Option<Value>)>(sqlx::AssertSqlSafe(format!("SELECT tags,retain_params FROM {docs} WHERE bank_id=$1 AND id=$2")))
                .bind(bank).bind(document).fetch_optional(&mut **tx).await.map_err(db)? else { return Ok(None); };
            let new_tags=patch.tags(&old_tags);check_write_tags(ctx,&new_tags)?;
            if !TagFilter::matches_groups(&ctx.tag_scope,Some(&new_tags)) { return Err(Error::Forbidden("Document tags are outside the caller's read scope".into())); }
            let tag_changes=old_tags.iter().collect::<HashSet<_>>()!=new_tags.iter().collect();
            let label_keys=label_tag_keys(config.entity_labels.as_ref());
            let change=DocumentTagChange::new(&old_tags,&new_tags,&label_keys,tag_changes);
            if !tag_changes && patch.observation_scopes.is_none() && patch.metadata.is_none() && patch.context.is_none() { return Ok(Some(false)); }
            let mut params=params.filter(Value::is_object).unwrap_or_else(||json!({}));
            if let Some(scopes)=&patch.observation_scopes { params["observation_scopes"]=json!(scopes); }
            else if tag_changes && let Some(scopes)=change.scopes(parse_write_scopes(params.get("observation_scopes"))?) { params["observation_scopes"]=json!(scopes); }
            if let Some(metadata)=&patch.metadata { params["metadata"]=json!(metadata); }
            if let Some(context)=&patch.context { params["context"]=json!(context); }
            let metadata_updated=set_based_metadata && !tag_changes && patch.observation_scopes.is_none() && patch.context.is_none() && if let Some(metadata)=&patch.metadata {patch_metadata_units(tx,s,bank,document,metadata,ctx).await?} else { false };
            let (requeue,stale)=if metadata_updated {
                (Vec::new(),Vec::new())
            } else if set_based_metadata && let Some(result)=patch_grouped_units(self,tx,s,bank,document,patch,&change,ctx).await? {result} else {
            let affected=affected_document_units_sql(s,"m.id");
            let rows:Vec<RetagSource>=sqlx::query_as(sqlx::AssertSqlSafe(format!("WITH selected AS (SELECT $2::text AS id), affected AS ({affected}) SELECT m.id,m.tags,m.observation_scopes,m.metadata,m.context FROM affected a JOIN {units} m ON m.bank_id=$1 AND m.id=a.id ORDER BY m.id")))
                .bind(bank).bind(document).fetch_all(&mut **tx).await.map_err(db)?;
            let (changes,requeue)=plan_unit_changes(rows,patch,&change,ctx)?;
            let stale=crate::retain::invalidate_retain_observations(tx,s,bank,&requeue).await?;
            let sv=crate::units::search_vector("$3","u.fact_type","u.text","n.context","u.text_signals");
            for batch in changes.chunks(512) {
                sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {units} u SET tags=n.tags,observation_scopes=n.scopes,metadata=n.metadata,context=n.context,search_vector=CASE WHEN u.context IS DISTINCT FROM n.context THEN {sv} ELSE u.search_vector END,updated_at=clock_timestamp(),consolidated_at=CASE WHEN n.requeue THEN NULL ELSE consolidated_at END,consolidation_failed_at=CASE WHEN n.requeue THEN NULL ELSE consolidation_failed_at END,consolidation_outage_failures=CASE WHEN n.requeue THEN NULL ELSE consolidation_outage_failures END,consolidation_outage_at=CASE WHEN n.requeue THEN NULL ELSE consolidation_outage_at END FROM jsonb_to_recordset($2::jsonb)n(id uuid,tags varchar[],scopes jsonb,metadata jsonb,context text,requeue bool) WHERE u.bank_id=$1 AND u.id=n.id")))
                    .bind(bank).bind(serde_json::to_value(batch).map_err(anyhow::Error::from)?).bind(&self.text_search_language).execute(&mut **tx).await.map_err(db)?;
            }
            (requeue,stale)
            };
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {docs} SET tags=$3,retain_params=$4,updated_at=clock_timestamp() WHERE bank_id=$1 AND id=$2"))).bind(bank).bind(document).bind(new_tags).bind(params).execute(&mut **tx).await.map_err(db)?;
            if !requeue.is_empty() && config.enable_auto_consolidation {
                let op=Self::enqueue_consolidation_in(tx,s,bank,&crate::ConsolidationTask::default()).await?;
                let mut event=crate::DocumentEvent::new(document,"retag");event.observations_removed=crate::ObservationIdSample::of(stale);
                Self::append_document_event_in(tx,s,bank,op,&event).await?;
            }
            Ok(Some(!requeue.is_empty()))
        }).await?;
        if result == Some(true)
            && let Err(error) = self
                .queue_retracted_mental_models_configured(s, bank, Some(config.enable_observations))
                .await
        {
            tracing::warn!(%error,"Could not queue mental models after document update");
        }
        Ok(result.is_some())
    }
}

// Select the affected rows and the complete stale observation set once. The
// deletion receipt counts observations overlapping the source facts, exactly
// as the original preview did (including legacy non-source references).
async fn read_delete_batch(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    ids: &[String],
) -> Result<(DocumentDeleteBatch, Vec<MemoryId>)> {
    let units = s.qualify("memory_units");
    let affected = affected_document_units_sql(s, "m.id,m.fact_type");
    let rows: Vec<(MemoryId, String)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "WITH selected AS (SELECT unnest($2::text[]) AS id) {affected}"
    )))
    .bind(bank)
    .bind(ids)
    .fetch_all(&mut *conn)
    .await
    .map_err(db)?;
    let memory_units = rows.len();
    let affected_ids: Vec<_> = rows.iter().map(|(id, _)| *id).collect();
    let sources: Vec<_> = rows
        .into_iter()
        .filter(|(_, kind)| kind == "world" || kind == "experience")
        .map(|(id, _)| id)
        .collect();
    let source_set: HashSet<_> = sources.iter().copied().collect();
    let observations: Vec<(MemoryId, Vec<MemoryId>)> = sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT id,source_memory_ids FROM {units} WHERE bank_id=$1 AND fact_type='observation' AND source_memory_ids && $2")))
        .bind(bank).bind(&affected_ids).fetch_all(conn).await.map_err(db)?;
    let stale = observations.iter().map(|(id, _)| *id).collect();
    let mut observation_ids = Vec::new();
    let mut co_sources = Vec::new();
    for (id, evidence) in observations {
        if evidence.iter().any(|source| source_set.contains(source)) {
            observation_ids.push(id);
            co_sources.extend(evidence);
        }
    }
    Ok((
        DocumentDeleteBatch {
            documents: 0,
            memory_units,
            source_ids: sources,
            affected_ids,
            observation_ids,
            co_sources,
        },
        stale,
    ))
}

#[cfg(test)]
mod benchmarks;

#[cfg(test)]
mod metadata_benchmarks {
    use super::*;
    use hs_core::types::{TagGroup, TagResolution};
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };
    use uuid::Uuid;

    async fn seed(store: &PgStore, s: &Schema<'_>) {
        store
            .ensure_bank(s, "bank", &crate::BankDefaults::default())
            .await
            .unwrap();
        let docs = s.qualify("documents");
        let chunks = s.qualify("chunks");
        let units = s.qualify("memory_units");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {docs}(id,bank_id,tags,retain_params) SELECT id,'bank',ARRAY['project:common'],jsonb_build_object('metadata',jsonb_build_object('payload',repeat('x',1024))) FROM unnest(ARRAY['old','new']) id")))
            .execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {chunks}(chunk_id,bank_id,document_id,chunk_index,chunk_text) SELECT 'chunk-'||id,'bank',id,0,'content' FROM {docs}")))
            .execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,document_id,chunk_id,text,fact_type,tags,observation_scopes,metadata,context,consolidated_at) SELECT 'bank',CASE WHEN i%3<>0 THEN d.id END,CASE WHEN i%2=0 OR i%3=0 THEN 'chunk-'||d.id END,'fact','world',ARRAY['project:common','project:'||(i%16)::text],jsonb_build_array(jsonb_build_array('project:common')),jsonb_build_object('payload',repeat('x',1024)),'context',clock_timestamp() FROM {docs} d CROSS JOIN generate_series(1,4000)i")))
            .execute(store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {units}")))
            .execute(store.pool())
            .await
            .unwrap();
    }
    async fn signature(store: &PgStore, s: &Schema<'_>, document: &str) -> (Value, i64) {
        let affected = affected_document_units_sql(s, "m.id");
        let units = s.qualify("memory_units");
        sqlx::query_as(sqlx::AssertSqlSafe(format!("WITH selected AS(SELECT $2::text AS id),affected AS({affected}),groups AS (SELECT tags,observation_scopes,metadata,context,consolidated_at IS NOT NULL AS consolidated,count(*) AS n FROM affected a JOIN {units} m ON m.bank_id=$1 AND m.id=a.id GROUP BY tags,observation_scopes,metadata,context,consolidated_at IS NOT NULL) SELECT jsonb_agg(to_jsonb(groups) ORDER BY tags),(SELECT count(*) FROM affected) FROM groups")))
            .bind("bank").bind(document).fetch_one(store.pool()).await.unwrap()
    }
    fn median(samples: &mut [Duration]) -> Duration {
        samples.sort_unstable();
        samples[samples.len() / 2]
    }
    #[tokio::test]
    #[ignore = "paired release-mode PostgreSQL 18 metadata mutation benchmark"]
    async fn benchmark_doc14_metadata_patch() {
        let config = HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let name = format!("hs_metadata_bench_{}", Uuid::new_v4().simple());
        let s = Schema::new(&name).unwrap();
        store.migrate(&s).await.unwrap();
        seed(&store, &s).await;
        let ctx = RequestContext {
            tag_scope: vec![TagGroup::Leaf {
                tags: vec!["project:common".into()],
                r#match: TagsMatch::AllStrict,
                resolve: TagResolution::Exact,
            }]
            .into(),
            write_tag_scope: Some(vec!["project:*".into()].into()),
            ..Default::default()
        };
        let mut old = Vec::new();
        let mut new = Vec::new();
        let mut old_noop = Vec::new();
        let mut new_noop = Vec::new();
        for round in 0..11 {
            let patch = DocumentPatch {
                metadata: Some(
                    [
                        ("revision".into(), round.to_string()),
                        ("payload".into(), "x".repeat(1024)),
                    ]
                    .into_iter()
                    .collect(),
                ),
                ..Default::default()
            };
            for baseline in [round % 2 == 0, round % 2 != 0] {
                let document = if baseline { "old" } else { "new" };
                for noop in [false, true] {
                    let start = Instant::now();
                    assert!(black_box(
                        store
                            .patch_document_impl(
                                &s, "bank", document, &patch, &config, &ctx, !baseline
                            )
                            .await
                            .unwrap()
                    ));
                    let elapsed = start.elapsed();
                    if round > 1 {
                        match (baseline, noop) {
                            (true, false) => old.push(elapsed),
                            (false, false) => new.push(elapsed),
                            (true, true) => old_noop.push(elapsed),
                            (false, true) => new_noop.push(elapsed),
                        }
                    }
                }
            }
            let previous = signature(&store, &s, "old").await;
            assert_eq!(previous, signature(&store, &s, "new").await);
            assert_eq!(previous.1, 4000);
        }
        eprintln!(
            "14 metadata patch, 4,000 mixed direct/legacy facts: {:?} -> {:?}; same-value patch: {:?} -> {:?}",
            median(&mut old),
            median(&mut new),
            median(&mut old_noop),
            median(&mut new_noop)
        );
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            crate::quote_ident(s.as_str())
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
}
