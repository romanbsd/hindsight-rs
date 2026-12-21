//! Operation-scoped document history compatible with Python metadata (D-104).
use crate::{PgStore, PgTx, Schema, db, tags::TagFilter};
use hs_core::{
    Result,
    types::{MemoryId, OperationId},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ObservationIdSample {
    pub count: usize,
    pub ids: Vec<MemoryId>,
}
impl ObservationIdSample {
    #[must_use]
    pub fn of(mut ids: Vec<MemoryId>) -> Self {
        ids.sort_unstable();
        ids.dedup();
        let count = ids.len();
        ids.truncate(100);
        Self { count, ids }
    }
}
/// A non-content-bearing history event stored on its durable operation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocumentEvent {
    pub document_id: String,
    pub kind: String,
    pub created_at: String,
    pub operation_id: Option<OperationId>,
    pub fact_id: Option<MemoryId>,
    pub facts_added: usize,
    pub facts_removed: usize,
    pub observations_created: ObservationIdSample,
    pub observations_updated: ObservationIdSample,
    pub observations_removed: ObservationIdSample,
}
impl DocumentEvent {
    #[must_use]
    pub fn new(document: &str, kind: &str) -> Self {
        Self {
            document_id: document.into(),
            kind: kind.into(),
            created_at: hs_core::time::isoformat_utc(jiff::Timestamp::now()),
            operation_id: None,
            fact_id: None,
            facts_added: 0,
            facts_removed: 0,
            observations_created: ObservationIdSample::default(),
            observations_updated: ObservationIdSample::default(),
            observations_removed: ObservationIdSample::default(),
        }
    }
    #[must_use]
    pub fn fact(document: &str, kind: &str, id: MemoryId) -> Self {
        let mut event = Self::new(document, kind);
        event.fact_id = Some(id);
        event
    }
}
#[derive(Debug, Serialize)]
pub struct DocumentHistory {
    pub document_id: String,
    pub total: i64,
    pub limit: i64,
    pub offset: i64,
    pub items: Vec<DocumentEvent>,
}
/// Source associations of one committed observation action.
#[derive(Serialize)]
pub struct ObservationHistoryChange {
    pub id: MemoryId,
    pub sources: Vec<MemoryId>,
    pub kind: ObservationHistoryKind,
}
#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ObservationHistoryKind {
    Created,
    Updated,
    Removed,
}

impl PgStore {
    /// Append history in the same commit as the event's fact or document changes.
    /// # Errors
    /// Propagates database and encoding errors.
    pub async fn append_document_event_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        event: &DocumentEvent,
    ) -> Result<()> {
        Self::append_document_events_in(tx, s, bank, operation, std::slice::from_ref(event)).await
    }

    async fn append_document_events_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        events: &[DocumentEvent],
    ) -> Result<()> {
        if !events.is_empty() {
            let events = serde_json::to_value(events).map_err(anyhow::Error::from)?;
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET result_metadata=jsonb_set(coalesce(result_metadata,'{{}}'), '{{document_events}}',coalesce(result_metadata->'document_events','[]') || $3::jsonb) WHERE bank_id=$1 AND operation_id=$2",s.qualify("async_operations"))))
                .bind(bank).bind(operation).bind(events).execute(&mut **tx).await.map_err(db)?;
        }
        Ok(())
    }

    /// Attach observation actions to their source documents in the committing operation.
    /// # Errors
    /// Propagates storage and encoding errors.
    pub async fn append_consolidation_document_events_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        operation: OperationId,
        changes: &[ObservationHistoryChange],
    ) -> Result<()> {
        if changes.is_empty() {
            return Ok(());
        }
        let rows:Vec<(String,String,Vec<MemoryId>)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT m.document_id,c.kind,array_agg(DISTINCT c.id ORDER BY c.id) FROM jsonb_to_recordset($2::jsonb) c(id uuid,sources uuid[],kind text) JOIN {} m ON m.id=ANY(c.sources) AND m.bank_id=$1 WHERE m.document_id IS NOT NULL GROUP BY m.document_id,c.kind",s.qualify("memory_units"))))
            .bind(bank).bind(serde_json::to_value(changes).map_err(anyhow::Error::from)?).fetch_all(&mut **tx).await.map_err(db)?;
        let mut events = std::collections::BTreeMap::new();
        for (document, kind, ids) in rows {
            let event = events
                .entry(document.clone())
                .or_insert_with(|| DocumentEvent::new(&document, "consolidation"));
            let sample = ObservationIdSample::of(ids);
            match kind.as_str() {
                "created" => event.observations_created = sample,
                "updated" => event.observations_updated = sample,
                "removed" => event.observations_removed = sample,
                _ => {}
            }
        }
        Self::append_document_events_in(
            tx,
            s,
            bank,
            operation,
            &events.into_values().collect::<Vec<_>>(),
        )
        .await
    }

    /// Read document history with the same paginated operation count as Python.
    /// # Errors
    /// Propagates authorization and database failures.
    pub async fn document_history(
        &self,
        s: &Schema<'_>,
        bank: &str,
        document: &str,
        scope: &TagFilter,
        limit: i64,
        offset: i64,
    ) -> Result<Option<DocumentHistory>> {
        let docs = s.qualify("documents");
        let ops = s.qualify("async_operations");
        let mut query = sqlx::QueryBuilder::new("WITH visible AS (SELECT 1");
        if !scope.groups.is_empty() || !scope.tags.is_empty() {
            query.push(format!(" FROM {docs} WHERE bank_id="));
            query.push_bind(bank).push(" AND id=").push_bind(document);
            scope.push_sql(&mut query, "tags")?;
        }
        query.push(format!("), matched AS (SELECT operation_id,created_at,result_metadata FROM {ops} WHERE bank_id="));
        query.push_bind(bank).push(" AND result_metadata @> ").push_bind(json!({"document_events":[{"document_id":document}]})).push("::jsonb), paged AS (SELECT operation_id,created_at,result_metadata FROM matched ORDER BY created_at DESC,operation_id DESC LIMIT ").push_bind(limit).push(" OFFSET ").push_bind(offset).push(") SELECT EXISTS(SELECT 1 FROM visible), (SELECT count(*) FROM matched), coalesce((SELECT jsonb_agg(jsonb_set(e,'{operation_id}',to_jsonb(operation_id)) ORDER BY (e->>'created_at')::timestamptz DESC,operation_id DESC) FROM paged CROSS JOIN LATERAL jsonb_array_elements(result_metadata->'document_events') e WHERE e->>'document_id'=").push_bind(document).push("),'[]'::jsonb)");
        let (visible, total, items): (bool, i64, Value) = query
            .build_query_as()
            .fetch_one(self.pool())
            .await
            .map_err(db)?;
        if !visible {
            return Ok(None);
        }
        let items = serde_json::from_value(items).map_err(anyhow::Error::from)?;
        Ok(Some(DocumentHistory {
            document_id: document.into(),
            total,
            limit,
            offset,
            items,
        }))
    }
}
