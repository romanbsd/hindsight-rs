//! Logical transfer archives, using the version-one Python wire vocabulary.
use futures_util::TryStreamExt;
use hs_core::{
    Error, Result,
    types::{FactType, LinkType, MemoryId},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sqlx::{PgConnection, Row, types::Json};
use std::collections::{BTreeMap, HashMap};
use uuid::Uuid;

use crate::{PgStore, Schema, db};

/// Archive scope, shared between bank export and restore.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct TransferScope {
    pub data: bool,
    pub bank_config: bool,
    pub history: bool,
}
impl Default for TransferScope {
    fn default() -> Self {
        Self {
            data: true,
            bank_config: true,
            history: false,
        }
    }
}
impl TransferScope {
    /// Reject a scope with no selected component.
    /// # Errors
    /// Returns a bad request if all components are disabled.
    pub fn validate(self) -> Result<Self> {
        if self.data || self.bank_config || self.history {
            Ok(self)
        } else {
            Err(Error::BadRequest(
                "A transfer must include at least one of data, bank_config or history".into(),
            ))
        }
    }
    #[must_use]
    pub fn intersection(self, other: Self) -> Self {
        Self {
            data: self.data && other.data,
            bank_config: self.bank_config && other.bank_config,
            history: self.history && other.history,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ArchiveType {
    #[default]
    Documents,
    Bank,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransferManifest {
    pub schema_version: u32,
    pub source_bank_id: String,
    #[serde(default)]
    pub exported_at: Option<String>,
    #[serde(default)]
    pub archive_type: ArchiveType,
    #[serde(default)]
    pub document_count: usize,
    #[serde(default)]
    pub fact_count: usize,
    #[serde(default)]
    pub observation_count: usize,
    #[serde(default)]
    pub mental_model_count: usize,
    #[serde(default)]
    pub knowledge_page_count: usize,
    #[serde(default)]
    pub directive_count: usize,
    #[serde(default)]
    pub webhook_count: usize,
    #[serde(default)]
    pub includes_history: bool,
    #[serde(default)]
    pub scope: Option<TransferScope>,
    #[serde(default)]
    pub attachment_count: usize,
    #[serde(default)]
    pub operation_count: usize,
    #[serde(default)]
    pub invalidated_memory_count: usize,
    #[serde(default)]
    pub bank_rows_json_encoding: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransferDocument {
    pub id: String,
    #[serde(default)]
    pub original_text: Option<String>,
    #[serde(default)]
    pub retain_params: Option<Value>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub chunks: Vec<TransferChunk>,
    #[serde(default)]
    pub facts: Vec<TransferFact>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransferChunk {
    pub chunk_index: i32,
    pub chunk_text: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransferFact {
    pub text: String,
    #[serde(default)]
    pub source_id: Option<Uuid>,
    pub fact_type: FactType,
    #[serde(default)]
    pub context: Option<String>,
    #[serde(default)]
    pub event_date: Option<String>,
    #[serde(default)]
    pub occurred_start: Option<String>,
    #[serde(default)]
    pub occurred_end: Option<String>,
    #[serde(default)]
    pub mentioned_at: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub observation_scopes: Option<Value>,
    #[serde(default)]
    pub chunk_index: Option<i32>,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub causal_relations: Vec<TransferCausalRelation>,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub consolidated_at: Option<String>,
    #[serde(default)]
    pub consolidation_failed_at: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransferCausalRelation {
    pub relation_type: LinkType,
    pub target_fact_index: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransferObservationSource {
    pub document_id: String,
    pub fact_index: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransferObservation {
    #[serde(default)]
    pub source_id: Option<Uuid>,
    pub text: String,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub event_date: Option<String>,
    #[serde(default)]
    pub occurred_start: Option<String>,
    #[serde(default)]
    pub occurred_end: Option<String>,
    #[serde(default)]
    pub mentioned_at: Option<String>,
    #[serde(default)]
    pub observation_scopes: Option<Value>,
    #[serde(default = "one")]
    pub proof_count: i32,
    #[serde(default)]
    pub sources: Vec<TransferObservationSource>,
}
const fn one() -> i32 {
    1
}
#[derive(Clone, Debug)]
pub struct ExportSelection {
    pub document_ids: Option<Vec<String>>,
    pub scope: Option<TransferScope>,
    pub observations: bool,
    pub knowledge_base: bool,
}

/// Data read from a single repeatable-read snapshot.
#[derive(Default)]
pub struct TransferRows {
    pub documents: Vec<TransferDocument>,
    pub observations: Vec<TransferObservation>,
    /// File stems or section paths, e.g. `mental_models` or `data/async_operations`.
    pub sections: BTreeMap<String, Vec<Value>>,
}
pub const MAX_TRANSFER_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_TRANSFER_ROWS: usize = 250_000;

struct ArchiveBudget {
    rows: usize,
    bytes: usize,
}
impl Default for ArchiveBudget {
    fn default() -> Self {
        Self {
            rows: MAX_TRANSFER_ROWS,
            bytes: MAX_TRANSFER_BYTES,
        }
    }
}
impl ArchiveBudget {
    fn charge(&mut self, value: &Value) -> Result<()> {
        let within_budget = hs_core::cpu::charge_value(&mut self.bytes, value);
        self.charge_row(within_budget)
    }

    // Match the former JSON object budget field-for-field, without first
    // building a Value tree for an already typed fact projection.
    fn charge_fact(&mut self, fact: &TransferFact) -> Result<()> {
        use hs_core::cpu::charge;
        let fields = [
            "text",
            "source_id",
            "fact_type",
            "context",
            "event_date",
            "occurred_start",
            "occurred_end",
            "mentioned_at",
            "tags",
            "observation_scopes",
            "created_at",
            "consolidated_at",
            "consolidation_failed_at",
            "entities",
            "metadata",
        ];
        let mut cost = 8usize + fields.iter().map(|key| key.len() + 8).sum::<usize>();
        cost = cost
            .saturating_add(fact.text.len())
            .saturating_add(36)
            .saturating_add(fact.fact_type.as_str().len());
        for text in [
            fact.context.as_deref(),
            fact.event_date.as_deref(),
            fact.occurred_start.as_deref(),
            fact.occurred_end.as_deref(),
            fact.mentioned_at.as_deref(),
            fact.created_at.as_deref(),
            fact.consolidated_at.as_deref(),
            fact.consolidation_failed_at.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            cost = cost.saturating_add(text.len());
        }
        for text in fact.tags.iter().chain(&fact.entities) {
            cost = cost.saturating_add(8).saturating_add(text.len());
        }
        for (key, value) in &fact.metadata {
            cost = cost
                .saturating_add(key.len())
                .saturating_add(8)
                .saturating_add(value.len());
        }
        if fact.chunk_index.is_some() {
            cost = cost.saturating_add("chunk_index".len() + 8);
        }
        let mut within = charge(&mut self.bytes, cost);
        // The base value charge for observation_scopes is already included.
        if let Some(scope) = &fact.observation_scopes {
            self.bytes = self.bytes.saturating_add(8);
            within = within && hs_core::cpu::charge_value(&mut self.bytes, scope);
        }
        self.charge_row(within)
    }

    fn charge_relation(&mut self) -> Result<()> {
        let within_budget = hs_core::cpu::charge(&mut self.bytes, 64);
        self.charge_row(within_budget)
    }

    fn charge_row(&mut self, within_budget: bool) -> Result<()> {
        if self.rows == 0 || !within_budget {
            return Err(Error::BadRequest(
                "Transfer exceeds the supported archive size".into(),
            ));
        }
        self.rows -= 1;
        Ok(())
    }
}
fn decode<T: serde::de::DeserializeOwned>(value: Value) -> Result<T> {
    serde_json::from_value(value)
        .map_err(anyhow::Error::from)
        .map_err(Error::from)
}

impl PgStore {
    /// Read logical transfer rows within one bounded snapshot.
    ///
    /// # Errors
    /// Returns database and archive size errors, or bank-not-found.
    #[allow(clippy::too_many_lines)] // Keep the repeatable-read snapshot, scope selection and section projections together.
    pub async fn export_transfer(
        &self,
        s: &Schema<'_>,
        bank: &str,
        selection: &ExportSelection,
    ) -> Result<TransferRows> {
        let mut tx = self.pool().begin().await.map_err(db)?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let exists: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND kind='memory')",
            s.qualify("banks")
        )))
        .bind(bank)
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if !exists {
            return Err(Error::NotFound("Bank not found".into()));
        }
        let mut budget = ArchiveBudget::default();
        let mut rows = TransferRows::default();
        let data = selection.scope.is_none_or(|scope| scope.data);
        if data {
            let locations =
                read_documents(&mut tx, s, bank, selection, &mut rows, &mut budget).await?;
            if selection.observations || selection.scope.is_some() {
                read_observations(
                    &mut tx,
                    s,
                    bank,
                    &locations,
                    &mut rows,
                    &mut budget,
                    selection.document_ids.is_some(),
                )
                .await?;
            }
        }
        let mut sections = Vec::new();
        if selection.scope.is_some_and(|scope| scope.bank_config) {
            sections.extend([
                RestoreSection::Bank,
                RestoreSection::Directive,
                RestoreSection::Webhook,
            ]);
        }
        if selection.knowledge_base || selection.scope.is_some_and(|scope| scope.data) {
            sections.extend([RestoreSection::MentalModel, RestoreSection::Page]);
        }
        if selection.scope.is_some_and(|scope| scope.data) {
            sections.extend([
                RestoreSection::ModelHistory,
                RestoreSection::Operations,
                RestoreSection::GraphQueue,
                RestoreSection::EntityQueue,
                RestoreSection::Archived,
                RestoreSection::Attachment,
                RestoreSection::Session,
                RestoreSection::SessionTurn,
                RestoreSection::SessionMoment,
            ]);
        }
        if selection.scope.is_some_and(|scope| scope.history) {
            sections.extend([RestoreSection::Audit, RestoreSection::Llm]);
        }
        for section in sections {
            let table = section.table();
            let section = section.path();
            let mut values = Vec::new();
            let projection = match table {
                "mental_models" => "to_jsonb(t)-'embedding'-'search_vector'",
                // A finished operation is history, not a runnable task or copied credential.
                "async_operations" => {
                    "jsonb_set(to_jsonb(t)-'task_payload'-'worker_id'-'claimed_at','{result_metadata}',CASE WHEN jsonb_typeof(t.result_metadata)='object' THEN t.result_metadata-'file_conversion_checkpoint' ELSE t.result_metadata END)"
                }
                "invalidated_memory_units" => {
                    "to_jsonb(t)-'embedding'-'search_vector'-'entity_ids'-'id'"
                }
                "session_turns" => "to_jsonb(t)-'search_vector'",
                _ => "to_jsonb(t)",
            };
            let (from, condition) = match table {
                "async_operations" => (
                    format!("{} t", s.qualify(table)),
                    " AND status NOT IN ('pending','processing')",
                ),
                "entity_maintenance_queue" => (
                    format!(
                        "{} t JOIN {} e ON e.id=t.entity_id AND e.bank_id=t.bank_id",
                        s.qualify(table),
                        s.qualify("entities")
                    ),
                    "",
                ),
                _ => (format!("{} t", s.qualify(table)), ""),
            };
            let projection = match table {
                "entity_maintenance_queue" => {
                    "to_jsonb(t)||jsonb_build_object('canonical_name',e.canonical_name)".into()
                }
                "invalidated_memory_units" => format!(
                    "{projection} || jsonb_build_object('entity_names', ARRAY(SELECT e.canonical_name FROM {} e WHERE e.bank_id=t.bank_id AND e.id=ANY(t.entity_ids) ORDER BY e.canonical_name))",
                    s.qualify("entities")
                ),
                _ => projection.to_owned(),
            };
            let order = match table {
                "banks" => "t.bank_id",
                "attachments" => "t.document_id,t.attachment_hash",
                "async_operations" => "t.operation_id",
                "graph_maintenance_queue" => "t.unit_id",
                "entity_maintenance_queue" => "t.entity_id",
                "sessions" => "t.session_id",
                "session_turns" | "session_moments" => "t.session_id,t.seq",
                _ => "t.id",
            };
            let statement = format!(
                "SELECT {projection} FROM {from} WHERE t.bank_id=$1{condition} ORDER BY {order}"
            );
            let mut query =
                sqlx::query_scalar::<_, Json<Value>>(sqlx::AssertSqlSafe(statement.clone()))
                    .bind(bank)
                    .fetch(&mut *tx);
            while let Some(Json(mut value)) = query.try_next().await.map_err(db)? {
                if table == "invalidated_memory_units"
                    && let Some(object) = value.as_object_mut()
                {
                    let index = object
                        .remove("chunk_id")
                        .and_then(|chunk| chunk.as_str()?.rsplit('_').next()?.parse::<i32>().ok());
                    object.insert("chunk_index".into(), serde_json::json!(index));
                }
                budget.charge(&value)?;
                values.push(value);
            }
            rows.sections.insert(section.into(), values);
        }
        tx.commit().await.map_err(db)?;
        Ok(rows)
    }
}

type Locations = HashMap<MemoryId, (usize, usize)>;

#[allow(clippy::too_many_lines)] // The document, chunk, fact and edge streams share the ordinal maps.
async fn read_documents(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    selection: &ExportSelection,
    rows: &mut TransferRows,
    budget: &mut ArchiveBudget,
) -> Result<Locations> {
    let mut ids = HashMap::new();
    let docs = s.qualify("documents");
    let statement = format!(
        "SELECT jsonb_build_object('id',id,'original_text',original_text,'retain_params',retain_params,'tags',coalesce(tags,'{{}}'),'created_at',created_at) FROM {docs} WHERE bank_id=$1 AND ($2::text[] IS NULL OR id=ANY($2)) ORDER BY created_at,id"
    );
    let mut read = sqlx::query_scalar::<_, Json<Value>>(sqlx::AssertSqlSafe(statement.clone()))
        .bind(bank)
        .bind(selection.document_ids.as_deref())
        .fetch(&mut *conn);
    while let Some(Json(value)) = read.try_next().await.map_err(db)? {
        budget.charge(&value)?;
        let doc: TransferDocument = decode(value)?;
        ids.insert(doc.id.clone(), rows.documents.len());
        rows.documents.push(doc);
    }
    drop(read);
    if ids.is_empty() {
        return Ok(HashMap::new());
    }
    let selected: Vec<_> = ids.keys().cloned().collect();
    let chunks = s.qualify("chunks");
    let statement = format!(
        "SELECT document_id,jsonb_build_object('chunk_index',chunk_index,'chunk_text',chunk_text) AS payload FROM {chunks} WHERE bank_id=$1 AND document_id=ANY($2) ORDER BY document_id,chunk_index"
    );
    let mut read = sqlx::query(sqlx::AssertSqlSafe(statement.clone()))
        .bind(bank)
        .bind(&selected)
        .fetch(&mut *conn);
    while let Some(row) = read.try_next().await.map_err(db)? {
        let doc: String = row.try_get("document_id").map_err(db)?;
        let Json(value): Json<Value> = row.try_get("payload").map_err(db)?;
        budget.charge(&value)?;
        rows.documents[ids[&doc]].chunks.push(decode(value)?);
    }
    drop(read);
    let units = s.qualify("memory_units");
    let entities = s.qualify("entities");
    let joins = s.qualify("unit_entities");
    let lifecycle = selection.observations || selection.scope.is_some_and(|scope| scope.data);
    let entity_names = format!(
        "ARRAY(SELECT DISTINCT e.canonical_name FROM {joins} ue JOIN {entities} e ON e.id=ue.entity_id AND e.bank_id=m.bank_id WHERE ue.unit_id=m.id ORDER BY e.canonical_name)"
    );
    let statement=format!("SELECT m.document_id,m.id,m.metadata,m.chunk_id,m.text,m.fact_type,m.context,
      to_jsonb(m.event_date)#>>'{{}}' AS event_date,to_jsonb(m.occurred_start)#>>'{{}}' AS occurred_start,to_jsonb(m.occurred_end)#>>'{{}}' AS occurred_end,to_jsonb(m.mentioned_at)#>>'{{}}' AS mentioned_at,m.tags,m.observation_scopes,
      CASE WHEN $3 THEN to_jsonb(m.created_at)#>>'{{}}' END AS created_at,
      CASE WHEN $3 THEN to_jsonb(m.consolidated_at)#>>'{{}}' END AS consolidated_at,
      CASE WHEN $3 THEN to_jsonb(m.consolidation_failed_at)#>>'{{}}' END AS consolidation_failed_at,{entity_names} AS entities
      FROM {units} m WHERE m.bank_id=$1 AND m.document_id=ANY($2) AND m.fact_type IN ('world','experience') ORDER BY m.document_id,m.created_at,m.id");
    let mut read = sqlx::query(sqlx::AssertSqlSafe(statement.clone()))
        .bind(bank)
        .bind(&selected)
        .bind(lifecycle)
        .fetch(&mut *conn);
    let mut locations = Locations::new();
    while let Some(row) = read.try_next().await.map_err(db)? {
        let doc: String = row.try_get("document_id").map_err(db)?;
        let id: Uuid = row.try_get("id").map_err(db)?;
        let Json(metadata): Json<Map<String, Value>> = row.try_get("metadata").map_err(db)?;
        let chunk: Option<String> = row.try_get("chunk_id").map_err(db)?;
        let chunk_index = chunk
            .as_deref()
            .and_then(|chunk| chunk.rsplit('_').next())
            .and_then(|index| index.parse::<i32>().ok());
        let fact = TransferFact {
            text: row.try_get("text").map_err(db)?,
            source_id: Some(id),
            fact_type: row
                .try_get::<crate::PgFactType, _>("fact_type")
                .map_err(db)?
                .0,
            context: row.try_get("context").map_err(db)?,
            event_date: row.try_get("event_date").map_err(db)?,
            occurred_start: row.try_get("occurred_start").map_err(db)?,
            occurred_end: row.try_get("occurred_end").map_err(db)?,
            mentioned_at: row.try_get("mentioned_at").map_err(db)?,
            metadata: metadata
                .into_iter()
                .map(|(key, value)| {
                    let text = match value {
                        Value::String(text) => text,
                        _ => value.to_string(),
                    };
                    (key, text)
                })
                .collect(),
            tags: row.try_get("tags").map_err(db)?,
            observation_scopes: crate::types::optional_json(&row, "observation_scopes")?,
            chunk_index,
            entities: row.try_get("entities").map_err(db)?,
            causal_relations: Vec::new(),
            created_at: row.try_get("created_at").map_err(db)?,
            consolidated_at: row.try_get("consolidated_at").map_err(db)?,
            consolidation_failed_at: row.try_get("consolidation_failed_at").map_err(db)?,
        };
        budget.charge_fact(&fact)?;
        let facts = &mut rows.documents[ids[&doc]].facts;
        locations.insert(id, (ids[&doc], facts.len()));
        facts.push(fact);
    }
    drop(read);
    let links = s.qualify("memory_links");
    let selected_facts: Option<Vec<Uuid>> = selection
        .document_ids
        .as_ref()
        .map(|_| locations.keys().copied().collect());
    let condition = if selected_facts.is_some() {
        " AND from_unit_id=ANY($2) AND to_unit_id=ANY($2)"
    } else {
        ""
    };
    let statement = format!(
        "SELECT from_unit_id,to_unit_id,link_type FROM {links} WHERE bank_id=$1 AND link_type IN ('causes','caused_by','enables','prevents'){condition} ORDER BY from_unit_id,to_unit_id,link_type"
    );
    let query = sqlx::query(sqlx::AssertSqlSafe(statement.clone())).bind(bank);
    let query = if let Some(ids) = &selected_facts {
        query.bind(ids)
    } else {
        query
    };
    let mut read = query.fetch(&mut *conn);
    while let Some(row) = read.try_next().await.map_err(db)? {
        let from: Uuid = row.try_get("from_unit_id").map_err(db)?;
        let to: Uuid = row.try_get("to_unit_id").map_err(db)?;
        if let (Some(&(from_doc, from_fact)), Some(&(to_doc, to_fact))) =
            (locations.get(&from), locations.get(&to))
            && from_doc == to_doc
        {
            budget.charge_relation()?;
            let kind: String = row.try_get("link_type").map_err(db)?;
            let relation_type = decode(Value::String(kind))?;
            rows.documents[from_doc].facts[from_fact]
                .causal_relations
                .push(TransferCausalRelation {
                    relation_type,
                    target_fact_index: to_fact,
                });
        }
    }
    Ok(locations)
}
async fn read_observations(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    locations: &Locations,
    rows: &mut TransferRows,
    budget: &mut ArchiveBudget,
    selected_documents: bool,
) -> Result<()> {
    if locations.is_empty() {
        return Ok(());
    }
    let units = s.qualify("memory_units");
    let selected_facts: Option<Vec<Uuid>> =
        selected_documents.then(|| locations.keys().copied().collect());
    let condition = if selected_documents {
        " AND source_memory_ids && $2 AND source_memory_ids <@ $2"
    } else {
        ""
    };
    let statement = format!(
        "SELECT source_memory_ids,jsonb_build_object('source_id',id,'text',text,'created_at',created_at,'tags',tags,'event_date',event_date,'occurred_start',occurred_start,'occurred_end',occurred_end,'mentioned_at',mentioned_at,'observation_scopes',observation_scopes,'proof_count',coalesce(proof_count,cardinality(source_memory_ids))) AS payload FROM {units} WHERE bank_id=$1 AND fact_type='observation'{condition} ORDER BY created_at,id"
    );
    let query = sqlx::query(sqlx::AssertSqlSafe(statement.clone())).bind(bank);
    let query = if let Some(ids) = &selected_facts {
        query.bind(ids)
    } else {
        query
    };
    let mut read = query.fetch(conn);
    while let Some(row) = read.try_next().await.map_err(db)? {
        let ids: Option<Vec<Uuid>> = row.try_get("source_memory_ids").map_err(db)?;
        let Some(ids) = ids.filter(|ids| !ids.is_empty()) else {
            continue;
        };
        let Some(sources) = ids
            .iter()
            .map(|id| {
                locations
                    .get(id)
                    .map(|&(doc, fact)| TransferObservationSource {
                        document_id: rows.documents[doc].id.clone(),
                        fact_index: fact,
                    })
            })
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let Json(mut value): Json<Value> = row.try_get("payload").map_err(db)?;
        value["sources"] = serde_json::to_value(sources).map_err(anyhow::Error::from)?;
        budget.charge(&value)?;
        rows.observations.push(decode(value)?);
    }
    Ok(())
}

mod restore;
pub use restore::{ImportConflict, RestoreLifecycle, RestoreSection};

/// Narrow template projection; no generated mental-model content or embeddings.
pub struct TemplateRows {
    pub config: Map<String, Value>,
    pub mental_models: Vec<Value>,
    pub directives: Vec<Value>,
}
impl PgStore {
    /// Read a bank template from a single committed snapshot.
    ///
    /// # Errors
    /// Propagates storage and decoding errors.
    pub async fn transfer_template_rows(&self, s: &Schema<'_>, bank: &str) -> Result<TemplateRows> {
        let mut tx = self.pool().begin().await.map_err(db)?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let Json(config): Json<Map<String, Value>> =
            sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT config FROM {} WHERE bank_id=$1 AND kind='memory'",
                s.qualify("banks")
            )))
            .bind(bank)
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?
            .ok_or_else(|| Error::NotFound("Bank not found".into()))?;
        let models = s.qualify("mental_models");
        let pages = s.qualify("knowledge_pages");
        let mental_models:Vec<Json<Value>>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT jsonb_build_object('id',m.id,'name',m.name,'source_query',m.source_query,'tags',coalesce(m.tags,'{{}}'),'max_tokens',m.max_tokens,'trigger',m.trigger) FROM {models} m WHERE m.bank_id=$1 AND NOT EXISTS(SELECT 1 FROM {pages} p WHERE p.bank_id=m.bank_id AND p.mental_model_id=m.id) ORDER BY m.id LIMIT 10001")))
            .bind(bank).fetch_all(&mut *tx).await.map_err(db)?;
        let directives:Vec<Json<Value>>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT jsonb_build_object('id',id,'name',name,'content',content,'priority',priority,'is_active',is_active,'tags',coalesce(tags,'{{}}')) FROM {} WHERE bank_id=$1 ORDER BY name,id LIMIT 10001",s.qualify("directives"))))
            .bind(bank).fetch_all(&mut *tx).await.map_err(db)?;
        tx.commit().await.map_err(db)?;
        if mental_models.len() > 10000 || directives.len() > 10000 {
            return Err(Error::BadRequest(
                "Bank template exceeds the supported size".into(),
            ));
        }
        Ok(TemplateRows {
            config,
            mental_models: mental_models.into_iter().map(|Json(value)| value).collect(),
            directives: directives.into_iter().map(|Json(value)| value).collect(),
        })
    }
}

#[cfg(test)]
mod typed_projection_tests {
    use super::*;

    #[test]
    fn typed_fact_charge_matches_previous_json_projection() {
        for scope in [None, Some(serde_json::json!([["a", "b"]]))] {
            for chunk in [None, Some(2)] {
                let fact = TransferFact {
                    text: "text with unicode 漢 and quote \"".into(),
                    source_id: Some(Uuid::nil()),
                    fact_type: hs_core::types::FactType::World,
                    context: Some("context".into()),
                    event_date: Some("2025-01-01T00:00:00+00:00".into()),
                    occurred_start: None,
                    occurred_end: None,
                    mentioned_at: None,
                    metadata: BTreeMap::from([("key".into(), "{\"v\":[1,2]}".into())]),
                    tags: vec!["a".into(), "b".into()],
                    observation_scopes: scope.clone(),
                    chunk_index: chunk,
                    entities: vec!["Entity".into()],
                    causal_relations: Vec::new(),
                    created_at: None,
                    consolidated_at: None,
                    consolidation_failed_at: None,
                };
                let mut value = serde_json::to_value(&fact).unwrap();
                let object = value.as_object_mut().unwrap();
                object.remove("causal_relations");
                if chunk.is_none() {
                    object.remove("chunk_index");
                }
                let mut previous = ArchiveBudget::default();
                previous.charge(&value).unwrap();
                let mut typed = ArchiveBudget::default();
                typed.charge_fact(&fact).unwrap();
                assert_eq!((previous.bytes, previous.rows), (typed.bytes, typed.rows));
                let mut tight = ArchiveBudget {
                    bytes: MAX_TRANSFER_BYTES - typed.bytes - 1,
                    rows: 1,
                };
                assert!(tight.charge_fact(&fact).is_err());
            }
        }
    }
}

#[cfg(test)]
mod benchmarks;
