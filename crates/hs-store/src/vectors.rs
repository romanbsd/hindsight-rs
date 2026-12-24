use hs_core::{Result, types::FactType};
use sqlx::PgConnection;
use uuid::Uuid;

use crate::{NewOperation, PgFactType, PgStore, PgTx, Schema, db};

pub(crate) const FACT_TYPES: [FactType; 3] =
    [FactType::World, FactType::Experience, FactType::Observation];

// D-020: pgvector can store wider vectors, but HNSW's vector operator class
// indexes only dimensions up to 2000. Wider vectors use the same exact query.
pub(crate) const HNSW_MAX_DIMENSIONS: i32 = 2000;
const EMBEDDING_DIMENSIONS: &str = "SELECT atttypmod FROM pg_catalog.pg_attribute
     WHERE attrelid = $1::regclass AND attname = 'embedding' AND NOT attisdropped";

pub(crate) async fn supports_hnsw(conn: &mut PgConnection, s: &Schema<'_>) -> Result<bool> {
    let dimensions: i32 = sqlx::query_scalar(sqlx::AssertSqlSafe(EMBEDDING_DIMENSIONS))
        .bind(s.qualify("memory_units"))
        .fetch_one(conn)
        .await
        .map_err(db)?;
    Ok((1..=HNSW_MAX_DIMENSIONS).contains(&dimensions))
}

/// The Python-compatible name for a bank partition's HNSW index.
#[must_use]
pub fn bank_index_name(fact: FactType, internal_id: Uuid) -> String {
    format!("{}{:016x}", index_prefix(fact), internal_id.as_u128() >> 64)
}

fn index_prefix(fact: FactType) -> &'static str {
    match fact {
        FactType::World => "idx_mu_emb_worl_",
        FactType::Experience => "idx_mu_emb_expr_",
        FactType::Observation => "idx_mu_emb_obsv_",
    }
}

pub(crate) async fn create_index(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    bank: &str,
    id: Uuid,
    fact: FactType,
    concurrently: bool,
) -> Result<()> {
    let index = bank_index_name(fact, id);
    let table = s.qualify("memory_units");
    let parallel = if concurrently { "CONCURRENTLY " } else { "" };
    // Index predicates are DDL and cannot take driver parameters. PostgreSQL
    // quotes the bound literals according to this connection's SQL settings.
    let sql: String = sqlx::query_scalar(
        "SELECT format('CREATE INDEX %sIF NOT EXISTS %I ON %s USING hnsw (embedding public.vector_cosine_ops)
                        WHERE fact_type = %L AND bank_id = %L', $1::text, $2::text, $3::text, $4::text, $5::text)",
    )
    .bind(parallel).bind(&index).bind(table).bind(fact.as_str()).bind(bank)
    .fetch_one(&mut *conn).await.map_err(db)?;
    sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
        .persistent(false)
        .execute(conn)
        .await
        .map_err(db)?;
    Ok(())
}

const VECTOR_MAINTENANCE: &str = "vector_index_maintenance";

impl PgStore {
    pub(crate) async fn enqueue_vector_indexes_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        facts: &[FactType],
    ) -> Result<()> {
        self.enqueue_vector_maintenance_in(tx, s, bank, facts, false)
            .await
    }

    pub(crate) async fn enqueue_vector_maintenance_in(
        &self,
        tx: &mut PgTx,
        s: &Schema<'_>,
        bank: &str,
        facts: &[FactType],
        allow_shrink: bool,
    ) -> Result<()> {
        if self.vector_index_min_rows == 0
            || facts.is_empty()
            || self
                .index_candidates(tx, s, Some(bank), facts, true, allow_shrink)
                .await?
                .is_empty()
        {
            return Ok(());
        }
        let operation = NewOperation::maintenance(bank, VECTOR_MAINTENANCE);
        Self::insert_operations_in(tx, s, bank, &[operation]).await?;
        Ok(())
    }

    async fn index_candidates(
        &self,
        conn: &mut PgConnection,
        s: &Schema<'_>,
        bank: Option<&str>,
        facts: &[FactType],
        for_enqueue: bool,
        allow_shrink: bool,
    ) -> Result<Vec<(String, Uuid, PgFactType, Option<bool>)>> {
        let table = s.qualify("memory_units");
        let banks = s.qualify("banks");
        let operations = s.qualify("async_operations");
        let fact_types: Vec<_> = facts.iter().map(|fact| fact.as_str()).collect();
        let prefixes: Vec<_> = facts.iter().copied().map(index_prefix).collect();
        // Keep the common bank-specific enqueue/DDL lookup indexable even
        // with a generic prepared plan. The sweep uses a separate SQL shape.
        let bank_filter = if bank.is_some() {
            "b.bank_id = $2"
        } else {
            "$2::text IS NULL"
        };
        sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "WITH target AS MATERIALIZED (
                SELECT b.bank_id, b.internal_id FROM {banks} b WHERE {bank_filter}
                  AND ({EMBEDDING_DIMENSIONS}) BETWEEN 1 AND $3
                  AND (NOT $4 OR NOT EXISTS (
                      SELECT 1 FROM {operations} o WHERE o.bank_id = b.bank_id AND operation_type = $5
                        AND status IN ('pending', 'processing')
                  ))
             )
             SELECT target.bank_id, target.internal_id, request.fact_type, i.indisvalid
             FROM target CROSS JOIN unnest($6::text[], $7::text[]) request(fact_type, prefix)
             LEFT JOIN pg_catalog.pg_index i ON i.indrelid = $1::regclass
               AND i.indexrelid = to_regclass(format('%I.%I', $8::text,
                   request.prefix || left(replace(target.internal_id::text, '-', ''), 16)))
             WHERE CASE WHEN i.indisvalid IS TRUE THEN CASE WHEN $11 THEN
                 (SELECT count(*) FROM (SELECT 1 FROM {table}
                     WHERE bank_id = target.bank_id AND fact_type = request.fact_type AND embedding IS NOT NULL
                     LIMIT $12) eligible) < $12 ELSE false END ELSE
                 (SELECT count(*) FROM (SELECT 1 FROM {table}
                     WHERE bank_id = target.bank_id AND fact_type = request.fact_type AND embedding IS NOT NULL
                     LIMIT $9) eligible) >= $9
               END
             LIMIT $10",
        )))
        .bind(&table)
        .bind(bank)
        .bind(HNSW_MAX_DIMENSIONS)
        .bind(for_enqueue)
        .bind(VECTOR_MAINTENANCE)
        .bind(&fact_types)
        .bind(&prefixes)
        .bind(s.as_str())
        .bind(self.vector_index_min_rows)
        .bind((for_enqueue && bank.is_some()).then_some(1_i64))
        .bind(allow_shrink)
        .bind(self.vector_index_min_rows / 2 + self.vector_index_min_rows % 2)
        .fetch_all(conn)
        .await
        .map_err(db)
    }

    /// Reconcile banks with a missing, invalid, or substantially undersized index.
    /// Recheck eligibility under each bank's commit lock before scheduling.
    /// # Errors
    /// Propagates database errors.
    pub async fn reconcile_vector_maintenance(&self, s: &Schema<'_>) -> Result<()> {
        if self.vector_index_min_rows == 0 {
            return Ok(());
        }
        let banks = {
            let mut conn = self.acquire().await?;
            self.index_candidates(&mut conn, s, None, &FACT_TYPES, true, true)
                .await?
                .into_iter()
                .map(|(bank, _, _, _)| bank)
                .collect::<std::collections::BTreeSet<_>>()
        };
        for bank in banks {
            crate::bank_commit!(self, s, &bank, async |tx| {
                self.enqueue_vector_maintenance_in(tx, s, &bank, &FACT_TYPES, true)
                    .await
            })
            .await?;
        }
        Ok(())
    }

    /// Build missing eligible vector indexes and reclaim indexes below half the cutoff (D-020).
    ///
    /// # Errors
    ///
    /// Propagates PostgreSQL DDL errors. An interrupted build is repairable on retry.
    pub async fn maintain_vector_indexes(&self, s: &Schema<'_>, bank: &str) -> Result<usize> {
        let mut conn = self.acquire().await?;
        conn.close_on_drop();
        let lock_key = format!("vector-index:{}:{bank}", s.as_str());
        let acquired: bool = sqlx::query_scalar("SELECT pg_try_advisory_lock(hashtext($1))")
            .bind(lock_key)
            .fetch_one(&mut *conn)
            .await
            .map_err(db)?;
        if !acquired {
            return Ok(0);
        }
        let candidates = self
            .index_candidates(
                &mut conn,
                s,
                Some(bank),
                &FACT_TYPES,
                false,
                self.vector_index_min_rows > 0,
            )
            .await?;
        let mut built = 0;
        for (_, id, PgFactType(fact), valid) in candidates {
            let index = bank_index_name(fact, id);
            if valid.is_some() {
                drop_index(&mut conn, s, &index).await?;
            }
            if valid == Some(true) {
                continue;
            }
            create_index(&mut conn, s, bank, id, fact, true).await?;
            if bank_uuid(&mut conn, s, bank).await? != Some(id) {
                drop_index(&mut conn, s, &index).await?;
                break;
            }
            built += 1;
        }
        Ok(built)
    }
}

async fn bank_uuid(conn: &mut PgConnection, s: &Schema<'_>, bank: &str) -> Result<Option<Uuid>> {
    sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT internal_id FROM {} WHERE bank_id = $1",
        s.qualify("banks")
    )))
    .bind(bank)
    .fetch_optional(conn)
    .await
    .map_err(db)
}

async fn drop_index(conn: &mut PgConnection, s: &Schema<'_>, name: &str) -> Result<()> {
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "DROP INDEX CONCURRENTLY IF EXISTS {}",
        s.qualify(name)
    )))
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

pub(crate) async fn set_ann_tuning(
    conn: &mut PgConnection,
    budget: i64,
    scan_tuples: Option<i32>,
) -> Result<()> {
    // These settings are local to the transaction serving the ANN query.
    sqlx::query(
        "SELECT set_config('hnsw.ef_search', $1, true),
                set_config('hnsw.iterative_scan', $2, true),
                CASE WHEN $3::text IS NOT NULL THEN set_config('hnsw.max_scan_tuples', $3, true) END",
    )
        .bind(budget.clamp(1, 1000).to_string())
        .bind(if scan_tuples.is_some() { "strict_order" } else { "off" })
        .bind(scan_tuples.map(|tuples| tuples.to_string()))
        .execute(conn).await.map_err(db)?;
    Ok(())
}
