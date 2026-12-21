//! Atomic memory curation and archive restoration (D-104).
use crate::{
    PgFactType, PgStore, PgTx, Schema, Vector, db,
    tags::TagFilter,
    to_pg_time,
    types::{moment, optional_json, optional_moment},
    units::{ARCHIVE_UNIT_FIELDS, archive_units, search_vector},
};
use hs_core::{
    Error, RequestContext, Result,
    types::{EntityId, FactType, MemoryId},
};
use sqlx::{PgConnection, Row, types::Json};
use std::borrow::Cow;

/// Values materialized by a curation edit. Unchanged text and tags borrow the
/// original snapshot rather than cloning its embedding, metadata and attachments.
pub struct CurationValues<'a> {
    pub id: MemoryId,
    pub text: Cow<'a, str>,
    pub context: Option<Cow<'a, str>>,
    pub event_date: Option<jiff::Timestamp>,
    pub occurred_start: Option<jiff::Timestamp>,
    pub occurred_end: Option<jiff::Timestamp>,
    pub mentioned_at: Option<jiff::Timestamp>,
    pub fact_type: FactType,
    pub tags: Cow<'a, [String]>,
}

impl<'a> From<&'a CurationUnit> for CurationValues<'a> {
    fn from(unit: &'a CurationUnit) -> Self {
        Self {
            id: unit.id,
            text: Cow::Borrowed(&unit.text),
            context: unit.context.as_deref().map(Cow::Borrowed),
            event_date: unit.event_date,
            occurred_start: unit.occurred_start,
            occurred_end: unit.occurred_end,
            mentioned_at: unit.mentioned_at,
            fact_type: unit.fact_type,
            tags: Cow::Borrowed(&unit.tags),
        }
    }
}

/// The fields curation needs for planning and optimistic revalidation.
#[derive(Clone, Debug)]
pub struct CurationUnit {
    pub id: MemoryId,
    pub document_id: Option<String>,
    pub text: String,
    pub context: Option<String>,
    pub event_date: Option<jiff::Timestamp>,
    pub occurred_start: Option<jiff::Timestamp>,
    pub occurred_end: Option<jiff::Timestamp>,
    pub mentioned_at: Option<jiff::Timestamp>,
    pub fact_type: FactType,
    pub tags: Vec<String>,
    pub observation_scopes: Option<serde_json::Value>,
    pub updated_at: jiff::Timestamp,
}

/// The live or archived state and surviving entity postings used for re-embedding.
#[derive(Clone, Debug)]
pub struct CurationSnapshot {
    pub unit: CurationUnit,
    pub archived: bool,
    pub entities: Vec<(EntityId, String)>,
}

impl CurationSnapshot {
    /// Check both visibility and writability before reading or changing a fact.
    /// # Errors
    /// Rejects any unauthorized tag or non-curatable fact.
    pub fn authorize(&self, ctx: &RequestContext) -> Result<()> {
        authorize_fact(ctx, self.unit.fact_type, &self.unit.tags)
    }
}

fn authorize_fact(ctx: &RequestContext, kind: FactType, tags: &[String]) -> Result<()> {
    if !TagFilter::matches_groups(&ctx.tag_scope, Some(tags)) {
        return Err(Error::NotFound("Memory unit not found".into()));
    }
    hs_core::scopes::check_write_tags(ctx, tags)?;
    if !matches!(kind, FactType::World | FactType::Experience) {
        return Err(Error::BadRequest(
            "Only world/experience facts can be curated; observations are derived".into(),
        ));
    }
    Ok(())
}

// Resolve the live row before falling back to the archive, with entity
// identities read in the same database snapshot as the selected row.
fn snapshot_sql(s: &Schema<'_>, columns: &str) -> String {
    let live = s.qualify("memory_units");
    let archive = s.qualify("invalidated_memory_units");
    let relations = s.qualify("unit_entities");
    let entities = s.qualify("entities");
    format!(
        "WITH live AS MATERIALIZED (SELECT {columns},false AS archived,ARRAY(SELECT entity_id FROM {relations} WHERE unit_id=$2) AS entity_ids FROM {live} WHERE bank_id=$1 AND id=$2), selected AS (SELECT * FROM live UNION ALL SELECT {columns},true,entity_ids FROM {archive} WHERE bank_id=$1 AND id=$2 AND NOT EXISTS(SELECT 1 FROM live)) SELECT m.*,coalesce((SELECT jsonb_agg(jsonb_build_array(e.id,e.canonical_name) ORDER BY e.id) FROM {entities} e WHERE e.bank_id=$1 AND e.id=ANY(m.entity_ids)),'[]'::jsonb) AS entities FROM selected m"
    )
}

async fn read_snapshot(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    id: MemoryId,
) -> Result<Option<CurationSnapshot>> {
    let Some(row)=sqlx::query(sqlx::AssertSqlSafe(snapshot_sql(s,"id,document_id,text,context,event_date,occurred_start,occurred_end,mentioned_at,fact_type,tags,observation_scopes,updated_at").clone()))
        .bind(bank).bind(id).fetch_optional(conn).await.map_err(db)? else {return Ok(None);};
    let Json(entities): Json<Vec<(EntityId, String)>> = row.try_get("entities").map_err(db)?;
    Ok(Some(CurationSnapshot {
        unit: CurationUnit {
            id,
            document_id: row.try_get("document_id").map_err(db)?,
            text: row.try_get("text").map_err(db)?,
            context: row.try_get("context").map_err(db)?,
            event_date: optional_moment(&row, "event_date")?,
            occurred_start: optional_moment(&row, "occurred_start")?,
            occurred_end: optional_moment(&row, "occurred_end")?,
            mentioned_at: optional_moment(&row, "mentioned_at")?,
            fact_type: row.try_get::<PgFactType, _>("fact_type").map_err(db)?.0,
            tags: row.try_get("tags").map_err(db)?,
            observation_scopes: optional_json(&row, "observation_scopes")?,
            updated_at: moment(&row, "updated_at")?,
        },
        archived: row.try_get("archived").map_err(db)?,
        entities,
    }))
}

impl PgStore {
    /// Read the state for planning a curation edit without holding the bank lock.
    /// # Errors
    /// Propagates storage errors.
    pub async fn curation_snapshot(
        &self,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
    ) -> Result<Option<CurationSnapshot>> {
        let mut conn = self.acquire().await?;
        read_snapshot(&mut conn, s, bank, id).await
    }

    /// Revalidate the snapshot under the bank commit lock before applying a plan.
    /// # Errors
    /// Returns Replan if the snapshot changed, or authorization/storage errors.
    pub async fn require_curation_snapshot_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        prior: &CurationSnapshot,
        ctx: &RequestContext,
    ) -> Result<()> {
        let row = sqlx::query(sqlx::AssertSqlSafe(
            snapshot_sql(s, "updated_at,fact_type,tags").clone(),
        ))
        .bind(bank)
        .bind(prior.unit.id)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db)?
        .ok_or(Error::Replan)?;
        let kind: PgFactType = row.try_get("fact_type").map_err(db)?;
        let tags: Vec<String> = row.try_get("tags").map_err(db)?;
        authorize_fact(ctx, kind.0, &tags)?;
        let archived: bool = row.try_get("archived").map_err(db)?;
        let Json(entities): Json<Vec<(EntityId, String)>> = row.try_get("entities").map_err(db)?;
        if archived != prior.archived
            || moment(&row, "updated_at")? != prior.unit.updated_at
            || entities != prior.entities
        {
            return Err(Error::Replan);
        }
        Ok(())
    }

    /// Preserve the edit's previous row and prepare graph/observation repair.
    /// # Errors
    /// Propagates storage errors.
    pub async fn prepare_curation_edit_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        archive_previous: bool,
    ) -> Result<Vec<MemoryId>> {
        if archive_previous {
            archive_units(tx, s, bank, &[id], None).await?;
        }
        Self::queue_graph_victims_in(tx, s, bank, &[id]).await?;
        crate::retain::invalidate_retain_observations(tx, s, bank, &[id]).await
    }

    /// Apply a borrowed or corrected curation projection and its vector.
    /// # Errors
    /// Propagates storage errors.
    pub async fn apply_curation_values_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        unit: &CurationValues<'_>,
        vector: &Vector,
        entities: Option<&[EntityId]>,
    ) -> Result<()> {
        let table = s.qualify("memory_units");
        let sv = search_vector("$11", "$7", "$3", "$4", "text_signals");
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET text=$3,context=$4,occurred_start=$5,occurred_end=$6,fact_type=$7,event_date=$8,mentioned_at=$9,embedding=$10,search_vector={sv},edited_at=clock_timestamp(),updated_at=clock_timestamp(),consolidated_at=NULL,consolidation_failed_at=NULL,consolidation_outage_failures=NULL,consolidation_outage_at=NULL,tags=$12 WHERE bank_id=$1 AND id=$2")))
            .bind(bank).bind(unit.id).bind(unit.text.as_ref()).bind(unit.context.as_deref()).bind(unit.occurred_start.map(to_pg_time).transpose()?).bind(unit.occurred_end.map(to_pg_time).transpose()?).bind(unit.fact_type.as_str()).bind(unit.event_date.map(to_pg_time).transpose()?).bind(unit.mentioned_at.map(to_pg_time).transpose()?).bind(vector).bind(&self.text_search_language).bind(unit.tags.as_ref()).execute(&mut **tx).await.map_err(db)?;
        if let Some(ids) = entities {
            Self::release_curation_mentions_in(tx, s, bank, unit.id).await?;
            let relation = s.qualify("unit_entities");
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DELETE FROM {relation} WHERE unit_id=$1"
            )))
            .bind(unit.id)
            .execute(&mut **tx)
            .await
            .map_err(db)?;
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {relation}(unit_id,entity_id) SELECT $1,e FROM unnest($2::uuid[]) e ON CONFLICT DO NOTHING")))
                .bind(unit.id).bind(ids).execute(&mut **tx).await.map_err(db)?;
        }
        let links = s.qualify("memory_links");
        sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {links} WHERE bank_id=$1 AND (from_unit_id=$2 OR to_unit_id=$2) AND link_type IN ('semantic','temporal')")))
            .bind(bank).bind(unit.id).execute(&mut **tx).await.map_err(db)?;
        Self::queue_graph_units_in(tx, s, bank, &[unit.id]).await?;
        self.enqueue_vector_indexes_in(tx, s, bank, &[unit.fact_type])
            .await?;
        Ok(())
    }

    /// Move a live fact into its archive with causal edges and entity identities.
    /// # Errors
    /// Propagates storage errors.
    pub async fn invalidate_curated_unit_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        reason: Option<&str>,
    ) -> Result<Vec<MemoryId>> {
        Self::queue_graph_victims_in(tx, s, bank, &[id]).await?;
        let removed = crate::retain::invalidate_retain_observations(tx, s, bank, &[id]).await?;
        Self::archive_curated_unit_in(tx, s, bank, id, reason).await?;
        Ok(removed)
    }

    /// Archive an edited unit whose dependent observations have already been retracted.
    /// # Errors
    /// Propagates storage errors.
    pub async fn invalidate_edited_curated_unit_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        reason: Option<&str>,
    ) -> Result<()> {
        Self::queue_graph_victims_in(tx, s, bank, &[id]).await?;
        Self::archive_curated_unit_in(tx, s, bank, id, reason).await
    }

    async fn archive_curated_unit_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        reason: Option<&str>,
    ) -> Result<()> {
        archive_units(tx, s, bank, &[id], reason).await?;
        Self::release_curation_mentions_in(tx, s, bank, id).await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {} WHERE bank_id=$1 AND id=$2",
            s.qualify("memory_units")
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn release_curation_mentions_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
    ) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} e SET mention_count=greatest(0,mention_count-1) WHERE e.bank_id=$1 AND e.id IN (SELECT entity_id FROM {} WHERE unit_id=$2)",s.qualify("entities"),s.qualify("unit_entities")))).bind(bank).bind(id).execute(&mut **tx).await.map_err(db)?;
        Ok(())
    }

    /// Update only the reason on an already invalidated fact.
    /// # Errors
    /// Propagates storage errors.
    pub async fn set_curation_reason_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        reason: &str,
    ) -> Result<()> {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET invalidation_reason=$3 WHERE bank_id=$1 AND id=$2",
            s.qualify("invalidated_memory_units")
        )))
        .bind(bank)
        .bind(id)
        .bind(reason)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Ok(())
    }

    /// Restore archived content, live entity postings and surviving causal edges.
    /// # Errors
    /// Propagates storage errors.
    pub async fn restore_curated_unit_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        id: MemoryId,
        kind: FactType,
        vector: &Vector,
    ) -> Result<()> {
        let table = s.qualify("memory_units");
        let archive = s.qualify("invalidated_memory_units");
        let columns = ARCHIVE_UNIT_FIELDS.join(", ");
        let values = ARCHIVE_UNIT_FIELDS
            .iter()
            .map(|column| match *column {
                "updated_at" => "clock_timestamp()",
                "consolidated_at"
                | "consolidation_failed_at"
                | "consolidation_outage_failures"
                | "consolidation_outage_at" => "NULL",
                name => name,
            })
            .collect::<Vec<_>>()
            .join(", ");
        let sv = search_vector("$4", "fact_type", "text", "context", "text_signals");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(id,{columns},embedding,search_vector) SELECT id,{values},$3,{sv} FROM {archive} WHERE bank_id=$1 AND id=$2")))
            .bind(bank).bind(id).bind(vector).bind(&self.text_search_language).execute(&mut **tx).await.map_err(db)?;
        let entities = s.qualify("entities");
        let relation = s.qualify("unit_entities");
        sqlx::query(sqlx::AssertSqlSafe(format!("WITH postings AS (INSERT INTO {relation}(unit_id,entity_id) SELECT $2,e.id FROM {archive} a JOIN {entities} e ON e.bank_id=a.bank_id AND e.id=ANY(a.entity_ids) WHERE a.bank_id=$1 AND a.id=$2 ON CONFLICT DO NOTHING RETURNING entity_id) UPDATE {entities} e SET mention_count=mention_count+1,last_seen=clock_timestamp() FROM postings p WHERE e.id=p.entity_id")))
            .bind(bank).bind(id).execute(&mut **tx).await.map_err(db)?;
        let links = s.qualify("memory_links");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {links}(bank_id,from_unit_id,to_unit_id,link_type,weight) SELECT $1,d.from_unit_id,d.to_unit_id,d.link_type,d.weight FROM {archive} a CROSS JOIN LATERAL jsonb_to_recordset(a.causal_links) AS d(from_unit_id uuid,to_unit_id uuid,link_type text,weight float8) JOIN {table} f ON f.id=d.from_unit_id AND f.bank_id=$1 JOIN {table} t ON t.id=d.to_unit_id AND t.bank_id=$1 WHERE a.bank_id=$1 AND a.id=$2 AND d.link_type IN ('causes','caused_by','enables','prevents') ON CONFLICT DO NOTHING")))
            .bind(bank).bind(id).execute(&mut **tx).await.map_err(db)?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DELETE FROM {archive} WHERE bank_id=$1 AND id=$2"
        )))
        .bind(bank)
        .bind(id)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
        Self::queue_graph_units_in(tx, s, bank, &[id]).await?;
        self.enqueue_vector_indexes_in(tx, s, bank, &[kind]).await?;
        Ok(())
    }
}
