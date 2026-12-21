use futures_util::{StreamExt, TryStreamExt, stream};
use hs_core::Result;
use jiff::Timestamp;
use sqlx::{Connection, FromRow, PgConnection, postgres::PgRow};

use crate::{PgStore, Schema, db, quote_ident, to_pg_time, types::optional_moment};

/// A bank selected for a background task.
#[derive(Debug, FromRow)]
pub struct BankWork {
    pub schema_name: String,
    pub bank_id: String,
}

/// A mental model with one or both scheduled refresh modes.
#[derive(Debug)]
pub struct CronModel {
    pub bank: BankWork,
    pub mental_model_id: String,
    pub refresh_cron: Option<String>,
    pub last_refreshed_at: Option<Timestamp>,
    pub full_refresh_cron: Option<String>,
    pub last_full_refreshed_at: Option<Timestamp>,
}

impl PgStore {
    /// Discover banks with unconsolidated facts and no pending consolidation.
    ///
    /// # Errors
    /// Propagates any database error.
    pub async fn banks_needing_consolidation(&self) -> Result<Vec<BankWork>> {
        self.discover_consolidation_parallel(4).await
    }

    async fn discover_consolidation_parallel(&self, parallelism: usize) -> Result<Vec<BankWork>> {
        let schemas = {
            let mut conn = self.acquire().await?;
            consolidation_schemas(&mut conn).await?
        };
        stream::iter(schemas)
            .map(|schema| async move {
                let mut conn = self.acquire().await?;
                discover_consolidation(&mut conn, &schema).await
            })
            .buffered(parallelism)
            .try_fold(Vec::new(), |mut banks, rows| async move {
                banks.extend(rows);
                Ok(banks)
            })
            .await
    }

    /// Discover only the requested tenant's consolidation backlog.
    /// # Errors
    /// Propagates database errors apart from temporarily unavailable schemas.
    pub async fn banks_needing_consolidation_in(
        &self,
        schema: &Schema<'_>,
    ) -> Result<Vec<BankWork>> {
        let mut conn = self.acquire().await?;
        discover_consolidation(&mut conn, schema.as_str()).await
    }

    /// Discover banks with attachments created in the half-open time window.
    ///
    /// # Errors
    /// Propagates invalid timestamps and database errors.
    pub async fn banks_with_attachments_in_window(
        &self,
        after: Timestamp,
        before: Timestamp,
    ) -> Result<Vec<BankWork>> {
        let mut conn = self.acquire().await?;
        sqlx::query_as("SELECT * FROM public.banks_with_attachments_in_window($1, $2)")
            .bind(to_pg_time(after)?)
            .bind(to_pg_time(before)?)
            .fetch_all(&mut *conn)
            .await
            .map_err(db)
    }

    /// Discover configured cron refreshes with no corresponding operation in flight.
    ///
    /// # Errors
    /// Propagates database and timestamp decoding errors.
    pub async fn mental_models_with_cron(&self) -> Result<Vec<CronModel>> {
        let schemas = {
            let mut conn = self.acquire().await?;
            schemas_with_table(&mut conn, "mental_models").await?
        };
        stream::iter(schemas)
            .map(|schema| async move {
                let mut conn = self.acquire().await?;
                let mut tx = conn.begin().await.map_err(db)?;
                sqlx::query("SET LOCAL lock_timeout = '250ms'")
                    .execute(&mut *tx)
                    .await
                    .map_err(db)?;
                match cron_rows(&mut tx, &schema).await {
                    Ok(rows) => {
                        tx.commit().await.map_err(db)?;
                        rows.iter()
                            .map(decode_cron_model)
                            .collect::<Result<Vec<_>>>()
                    }
                    Err(error) if skippable_discovery_error(&error) => {
                        tx.rollback().await.map_err(db)?;
                        Ok(Vec::new())
                    }
                    Err(error) => Err(db(error)),
                }
            })
            .buffered(4)
            .try_fold(Vec::new(), |mut models, rows| async move {
                models.extend(rows);
                Ok(models)
            })
            .await
    }
    /// Discover scheduled models only within the requested tenant schema.
    /// # Errors
    /// Propagates database or decoding failures.
    pub async fn mental_models_with_cron_in(&self, s: &Schema<'_>) -> Result<Vec<CronModel>> {
        let mut conn = self.acquire().await?;
        cron_rows(&mut conn, s.as_str())
            .await
            .map_err(db)?
            .iter()
            .map(decode_cron_model)
            .collect()
    }
}

async fn consolidation_schemas(conn: &mut PgConnection) -> Result<Vec<String>> {
    schemas_with_table(conn, "memory_units").await
}
async fn schemas_with_table(conn: &mut PgConnection, table: &str) -> Result<Vec<String>> {
    sqlx::query_scalar("SELECT n.nspname FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace WHERE c.relname=$1 AND c.relkind='r'").bind(table).fetch_all(conn).await.map_err(db)
}
async fn cron_rows(
    conn: &mut PgConnection,
    schema: &str,
) -> std::result::Result<Vec<PgRow>, sqlx::Error> {
    let quoted = quote_ident(schema);
    let available =
        crate::mental_models::no_refresh_in_flight(&format!("{quoted}.async_operations"));
    sqlx::query(sqlx::AssertSqlSafe(format!("SELECT $1::text AS schema_name,m.bank_id,m.id AS mental_model_id,m.trigger->>'refresh_cron' AS refresh_cron,m.last_refreshed_at,m.trigger->>'full_refresh_cron' AS full_refresh_cron,m.last_full_refreshed_at FROM {quoted}.mental_models m WHERE (coalesce(m.trigger->>'refresh_cron','')<>'' OR coalesce(m.trigger->>'full_refresh_cron','')<>'') AND {available}")))
        .persistent(false).bind(schema).fetch_all(conn).await
}
fn skippable_discovery_error(error: &sqlx::Error) -> bool {
    error
        .as_database_error()
        .and_then(sqlx::error::DatabaseError::code)
        .is_some_and(|code| {
            matches!(
                code.as_ref(),
                "42P01" | "3F000" | "42703" | "55P03" | "40P01"
            )
        })
}

// D-086: release relation locks after each tenant. The reference's eligibility
// heuristic and its skip-on-DDL policy remain the same.
async fn discover_consolidation(conn: &mut PgConnection, schema: &str) -> Result<Vec<BankWork>> {
    let quoted = quote_ident(schema);
    let mut tx = conn.begin().await.map_err(db)?;
    sqlx::query("SET LOCAL lock_timeout = '250ms'")
        .execute(&mut *tx)
        .await
        .map_err(db)?;
    let result = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT $1::text AS schema_name,b.bank_id
         FROM {quoted}.banks b
         WHERE COALESCE(b.config -> 'enable_auto_consolidation','true'::jsonb) <> 'false'::jsonb
           AND NOT EXISTS(SELECT 1 FROM {quoted}.async_operations o
               WHERE o.bank_id=b.bank_id AND o.operation_type='consolidation' AND o.status IN ('pending','processing'))
           AND EXISTS(SELECT 1 FROM {quoted}.memory_units m WHERE m.bank_id=b.bank_id AND m.consolidated_at IS NULL AND m.fact_type IN ('experience','world'))
           AND (
             EXISTS(SELECT 1 FROM (
               SELECT m.consolidation_failed_at FROM {quoted}.memory_units m WHERE m.bank_id=b.bank_id
                  AND m.consolidated_at IS NULL AND m.fact_type IN ('experience','world')
               ORDER BY m.created_at DESC LIMIT 100
             ) newest WHERE newest.consolidation_failed_at IS NULL)
             OR (SELECT count(*) FROM {quoted}.memory_units m
                   WHERE m.bank_id=b.bank_id AND m.consolidated_at IS NULL AND m.fact_type IN ('experience','world'))
                > (SELECT count(*) FROM {quoted}.memory_units f
                   WHERE f.bank_id=b.bank_id AND f.consolidation_failed_at IS NOT NULL AND f.fact_type IN ('experience','world'))
           )"
    ))).persistent(false).bind(schema).fetch_all(&mut *tx).await;
    match result {
        Ok(banks) => {
            tx.commit().await.map_err(db)?;
            Ok(banks)
        }
        Err(error) if skippable_discovery_error(&error) => {
            tx.rollback().await.map_err(db)?;
            Ok(Vec::new())
        }
        Err(error) => Err(db(error)),
    }
}

fn decode_cron_model(row: &PgRow) -> Result<CronModel> {
    use sqlx::Row;

    Ok(CronModel {
        bank: BankWork::from_row(row).map_err(db)?,
        mental_model_id: row.try_get("mental_model_id").map_err(db)?,
        refresh_cron: row.try_get("refresh_cron").map_err(db)?,
        last_refreshed_at: optional_moment(row, "last_refreshed_at")?,
        full_refresh_cron: row.try_get("full_refresh_cron").map_err(db)?,
        last_full_refreshed_at: optional_moment(row, "last_full_refreshed_at")?,
    })
}

#[cfg(test)]
mod discovery_benchmark {
    use super::*;
    use hs_core::config::HindsightConfig;
    use std::time::{Duration, Instant};

    async fn discover_sequential(store: &PgStore) -> Result<Vec<BankWork>> {
        let mut conn = store.acquire().await?;
        let schemas = consolidation_schemas(&mut conn).await?;
        let mut banks = Vec::new();
        for schema in schemas {
            banks.extend(discover_consolidation(&mut conn, &schema).await?);
        }
        Ok(banks)
    }

    fn report(label: &str, mut old: Vec<Duration>, mut new: Vec<Duration>) {
        old.sort_unstable();
        new.sort_unstable();
        eprintln!(
            "{label}: baseline {:?}, candidate {:?}",
            old[old.len() / 2],
            new[new.len() / 2]
        );
    }
    #[tokio::test]
    #[ignore = "release bounded global consolidation discovery comparison against a disposable many-tenant database"]
    async fn benchmark_parallel_discovery() {
        let config = HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let count: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM pg_catalog.pg_class WHERE relname='memory_units' AND relkind='r'",
        )
        .fetch_one(store.pool())
        .await
        .unwrap();
        for parallelism in [2, 4, 8] {
            let mut baseline = Vec::new();
            let mut candidate = Vec::new();
            let mut expected = None;
            for trial in 0..5 {
                for parallel in [trial % 2 == 0, trial % 2 != 0] {
                    let start = Instant::now();
                    let rows = if parallel {
                        store
                            .discover_consolidation_parallel(parallelism)
                            .await
                            .unwrap()
                    } else {
                        discover_sequential(&store).await.unwrap()
                    };
                    let elapsed = start.elapsed();
                    let mut banks: Vec<_> = rows
                        .into_iter()
                        .map(|row| (row.schema_name, row.bank_id))
                        .collect();
                    banks.sort_unstable();
                    assert_eq!(&banks, expected.get_or_insert_with(|| banks.clone()));
                    if trial > 0 {
                        if parallel {
                            candidate.push(elapsed);
                        } else {
                            baseline.push(elapsed);
                        }
                    }
                }
            }
            report(
                &format!("global discovery tenants={count} concurrency={parallelism}"),
                baseline,
                candidate,
            );
        }
    }
}
