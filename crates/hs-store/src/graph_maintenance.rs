//! Durable, bank-scoped maintenance of semantic links and orphaned entities (D-092).
use crate::{NewOperation, PgStore, PgTx, Schema, db};
use hs_core::{
    Result, WorkerClaim,
    types::{FactType, MemoryId},
};
use serde::Serialize;
use uuid::Uuid;

#[derive(Debug, Default, Serialize)]
pub struct GraphMaintenanceBatch {
    pub relink_units_processed: usize,
    pub relink_links_added: usize,
    pub entities_examined: usize,
    pub orphan_entities_pruned: u64,
    pub stale_cooccurrences_pruned: u64,
    pub queues_drained: bool,
}

impl PgStore {
    /// Enqueue affected neighbours and entities before deleting their source units.
    /// # Errors
    /// Propagates storage errors.
    pub async fn queue_graph_victims_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        deleted: &[MemoryId],
    ) -> Result<()> {
        if deleted.is_empty() {
            return Ok(());
        }
        let links = s.qualify("memory_links");
        let graph = s.qualify("graph_maintenance_queue");
        let entities = s.qualify("entity_maintenance_queue");
        let relations = s.qualify("unit_entities");
        let units = s.qualify("memory_units");
        let queued: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "WITH graph_queued AS (
                INSERT INTO {graph}(bank_id,unit_id)
                SELECT $1,neighbor FROM (SELECT to_unit_id AS neighbor FROM {links}
                  WHERE bank_id=$1 AND link_type='semantic' AND from_unit_id=ANY($2)
                  UNION SELECT from_unit_id FROM {links}
                  WHERE bank_id=$1 AND link_type='semantic' AND to_unit_id=ANY($2)) n
                WHERE NOT(neighbor=ANY($2))
                ON CONFLICT(bank_id,unit_id) DO UPDATE SET enqueued_at=clock_timestamp(),claimed_at=NULL
                RETURNING 1
             ), entities_queued AS (
                INSERT INTO {entities}(bank_id,entity_id)
                SELECT DISTINCT $1,r.entity_id FROM {relations} r JOIN {units} u ON u.id=r.unit_id
                WHERE u.bank_id=$1 AND u.id=ANY($2)
                ON CONFLICT(bank_id,entity_id) DO UPDATE SET enqueued_at=clock_timestamp()
                RETURNING 1
             ) SELECT EXISTS(SELECT 1 FROM graph_queued) OR EXISTS(SELECT 1 FROM entities_queued)"
        ))).bind(bank).bind(deleted).fetch_one(&mut **tx).await.map_err(db)?;
        if queued {
            queue_job(tx, s, bank).await?;
        }
        Ok(())
    }

    /// Queue live facts whose outgoing links need rebuilding after curation.
    /// # Errors
    /// Propagates storage errors.
    pub async fn queue_graph_units_in(
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        ids: &[MemoryId],
    ) -> Result<()> {
        if !ids.is_empty() {
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,unit_id) SELECT $1,id FROM unnest($2::uuid[]) id ON CONFLICT(bank_id,unit_id) DO UPDATE SET enqueued_at=clock_timestamp(),claimed_at=NULL",s.qualify("graph_maintenance_queue")))).bind(bank).bind(ids).execute(&mut **tx).await.map_err(db)?;
            queue_job(tx, s, bank).await?;
        }
        Ok(())
    }

    /// Find and re-enqueue maintenance queues left without pending operations.
    /// # Errors
    /// Propagates database errors.
    pub async fn reconcile_graph_maintenance(&self, s: &Schema<'_>) -> Result<usize> {
        let mut conn = self.acquire().await?;
        let graph = s.qualify("graph_maintenance_queue");
        let entities = s.qualify("entity_maintenance_queue");
        let operations = s.qualify("async_operations");
        let banks:Vec<String>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT q.bank_id FROM (SELECT bank_id FROM {graph} UNION SELECT bank_id FROM {entities}) q JOIN {} b ON b.bank_id=q.bank_id WHERE NOT EXISTS(SELECT 1 FROM {operations} o WHERE o.bank_id=q.bank_id AND o.operation_type='graph_maintenance' AND o.status IN ('pending','processing')) ORDER BY q.bank_id LIMIT 1000",s.qualify("banks")))).fetch_all(&mut *conn).await.map_err(db)?;
        drop(conn);
        let mut count = 0;
        for bank in banks {
            count += usize::from(
                crate::bank_commit!(self, s, &bank, async |tx| queue_job(tx, s, &bank).await)
                    .await?,
            );
        }
        Ok(count)
    }

    /// Process a bounded graph queue batch. Re-enqueue clears its claim stamp,
    /// so a deletion concurrent with an ANN read cannot be lost.
    /// # Errors
    /// Propagates cancelled claims, database and ANN errors.
    pub async fn graph_maintenance_batch(
        &self,
        s: &Schema<'_>,
        bank: &str,
        claim: Option<&WorkerClaim>,
        minimum: f64,
    ) -> Result<GraphMaintenanceBatch> {
        let graph = s.qualify("graph_maintenance_queue");
        let units = s.qualify("memory_units");
        let work = crate::bank_commit!(self, s,bank,async |tx|{
            Self::require_worker_claim_in(tx,s,bank,claim).await?;
            let seeds: Vec<(MemoryId, time::OffsetDateTime, Option<String>)> = sqlx::query_as(sqlx::AssertSqlSafe(format!("WITH selected AS (SELECT unit_id FROM {graph} WHERE bank_id=$1 ORDER BY enqueued_at,unit_id LIMIT 128 FOR UPDATE), stamp AS MATERIALIZED(SELECT clock_timestamp() AS at), claimed AS (UPDATE {graph} q SET claimed_at=stamp.at FROM selected,stamp WHERE q.bank_id=$1 AND q.unit_id=selected.unit_id RETURNING q.unit_id,q.claimed_at) SELECT c.unit_id,c.claimed_at,u.fact_type FROM claimed c LEFT JOIN {units} u ON u.bank_id=$1 AND u.id=c.unit_id")))
                .bind(bank).fetch_all(&mut **tx).await.map_err(db)?;
            let Some((_, stamp, _)) = seeds.first() else {
                return Ok(GraphWork::Complete(cleanup_entities(tx, s, bank, GraphMaintenanceBatch::default()).await?));
            };
            let facts = crate::vectors::FACT_TYPES.into_iter().filter(|kind|
                seeds.iter().any(|(_, _, fact)| fact.as_deref() == Some(kind.as_str()))
            ).collect();
            let stamp = *stamp;
            Ok(GraphWork::Seeds { ids: seeds.into_iter().map(|(id, _, _)| id).collect(), stamp, facts })
        }).await?;
        let (ids, stamp, facts) = match work {
            GraphWork::Complete(batch) => return Ok(batch),
            GraphWork::Seeds { ids, stamp, facts } => (ids, stamp, facts),
        };
        let links = self
            .retain_semantic_links_for_types(s, bank, &ids, &[], minimum, true, &facts)
            .await?;
        crate::bank_commit!(self, s,bank,async |tx|{
            Self::require_worker_claim_in(tx,s,bank,claim).await?;
            // Only publish links originating from a still-claimed victim. A fresh
            // deletion can invalidate the read without losing the new queue row.
            let active: Vec<MemoryId> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("DELETE FROM {graph} WHERE bank_id=$1 AND unit_id=ANY($2) AND claimed_at=$3 RETURNING unit_id")))
                .bind(bank).bind(&ids).bind(stamp).fetch_all(&mut **tx).await.map_err(db)?;
            let processed = active.len();
            let active=active.into_iter().collect::<std::collections::HashSet<_>>();
            let links=links.into_iter().filter(|link|active.contains(&link.from_unit_id)).collect::<Vec<_>>();
            Self::insert_retain_links_in(tx,s,bank,&links).await?;
            cleanup_entities(tx, s, bank, GraphMaintenanceBatch {
                relink_units_processed: processed,
                relink_links_added: links.len(),
                ..Default::default()
            }).await
        }).await
    }
}
enum GraphWork {
    Complete(GraphMaintenanceBatch),
    Seeds {
        ids: Vec<MemoryId>,
        stamp: time::OffsetDateTime,
        facts: Vec<FactType>,
    },
}

async fn cleanup_entities(
    tx: &mut PgTx,
    s: &Schema<'_>,
    bank: &str,
    mut batch: GraphMaintenanceBatch,
) -> Result<GraphMaintenanceBatch> {
    let graph = s.qualify("graph_maintenance_queue");
    let entities = s.qualify("entity_maintenance_queue");
    let relation = s.qualify("unit_entities");
    let entity_table = s.qualify("entities");
    let pairs = s.qualify("entity_cooccurrences");
    let candidates: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("DELETE FROM {entities} WHERE bank_id=$1 AND entity_id IN (SELECT entity_id FROM {entities} WHERE bank_id=$1 ORDER BY enqueued_at,entity_id LIMIT 128 FOR UPDATE) RETURNING entity_id")))
        .bind(bank).fetch_all(&mut **tx).await.map_err(db)?;
    batch.entities_examined = candidates.len();
    if !candidates.is_empty() {
        batch.stale_cooccurrences_pruned = sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {pairs} p WHERE (p.entity_id_1=ANY($1) OR p.entity_id_2=ANY($1)) AND NOT EXISTS(SELECT 1 FROM {relation} a JOIN {relation} b USING(unit_id) WHERE a.entity_id=p.entity_id_1 AND b.entity_id=p.entity_id_2)")))
            .bind(&candidates).execute(&mut **tx).await.map_err(db)?.rows_affected();
        // Recount only the entities queued by removed links. One indexed
        // posting count drives both disjoint writes; unchanged survivors stay
        // untouched and bank commit serialization excludes concurrent retains.
        let pruned: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "WITH counts AS MATERIALIZED (
                SELECT e.id,c.n FROM {entity_table} e
                CROSS JOIN LATERAL (SELECT count(*)::integer AS n FROM {relation} r WHERE r.entity_id=e.id) c
                WHERE e.bank_id=$1 AND e.id=ANY($2)
             ), repaired AS (
                UPDATE {entity_table} e SET mention_count=c.n FROM counts c
                WHERE e.id=c.id AND c.n>0 AND e.mention_count<>c.n
             ), removed AS (
                DELETE FROM {entity_table} e USING counts c WHERE e.id=c.id AND c.n=0 RETURNING 1
             ) SELECT count(*) FROM removed")))
            .bind(bank).bind(&candidates).fetch_one(&mut **tx).await.map_err(db)?;
        batch.orphan_entities_pruned = u64::try_from(pruned).map_err(anyhow::Error::from)?;
    }
    let more: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {graph} WHERE bank_id=$1) OR EXISTS(SELECT 1 FROM {entities} WHERE bank_id=$1)")))
        .bind(bank).fetch_one(&mut **tx).await.map_err(db)?;
    batch.queues_drained = !more;
    Ok(batch)
}

async fn queue_job(tx: &mut PgTx, s: &Schema<'_>, bank: &str) -> Result<bool> {
    let exists:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {} WHERE bank_id=$1 AND operation_type='graph_maintenance' AND status IN ('pending','processing'))",s.qualify("async_operations")))).bind(bank).fetch_one(&mut **tx).await.map_err(db)?;
    if exists {
        return Ok(false);
    }
    let operation = NewOperation::maintenance(bank, "graph_maintenance");
    PgStore::insert_operations_in(tx, s, bank, &[operation]).await?;
    Ok(true)
}
