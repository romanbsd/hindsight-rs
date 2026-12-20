use std::time::Duration;

use hs_core::{Error, Result, config::HindsightConfig};
use sqlx::{
    PgConnection, PgPool, Postgres, Transaction,
    postgres::{PgConnectOptions, PgPoolOptions},
};

use crate::{db, schema::Schema};

/// PostgreSQL transaction passed to repository write steps.
pub type PgTx = Transaction<'static, Postgres>;

/// Schema-qualified PostgreSQL repositories over one connection pool.
#[derive(Clone)]
pub struct PgStore {
    pub(crate) pool: PgPool,
    pub(crate) native_file_storage: bool,
    pub(crate) vector_index_min_rows: i64,
    pub(crate) text_search_language: String,
    pub(crate) entity_candidate_limit: i64,
    pub(crate) entity_candidate_batch: usize,
    pub(crate) max_term_doc_frequency: f64,
    pub(crate) bm25_max_query_terms: usize,
    pub(crate) bm25_selective_terms: bool,
    pub(crate) ann_scan_tuples: Option<i32>,
    pub(crate) observation_history: bool,
    pub(crate) observation_history_limit: i64,
    pub(crate) global_webhook_events: Option<Vec<String>>,
}

#[derive(Clone, Copy)]
struct SessionSettings {
    statement_timeout_ms: i64,
    parallel_workers: Option<i64>,
    trigram_threshold: f64,
}

impl SessionSettings {
    async fn apply(self, conn: &mut PgConnection) -> sqlx::Result<()> {
        sqlx::query(
            "SELECT set_config('statement_timeout', $1, false),
                    set_config('jit', 'off', false),
                    set_config('pg_trgm.similarity_threshold', $2, false),
                    CASE WHEN $3::text IS NOT NULL THEN
                         set_config('max_parallel_workers_per_gather', $3, false)
                    END",
        )
        .bind(self.statement_timeout_ms.to_string())
        .bind(self.trigram_threshold.to_string())
        .bind(self.parallel_workers.map(|workers| workers.to_string()))
        .execute(conn)
        .await?;
        Ok(())
    }
}

impl PgStore {
    /// Connect with the configured pool limits and verify PostgreSQL 18.
    ///
    /// # Errors
    ///
    /// Returns config errors for invalid pool settings and typed database errors on connection failure.
    pub async fn connect(config: &HindsightConfig) -> Result<Self> {
        config
            .text_search_extension
            .parse::<crate::TextSearchBackend>()?
            .require_supported()?;
        if config.vector_extension != "pgvector" {
            // D-015
            return Err(Error::BadRequest(
                "PostgreSQL storage requires the pgvector backend".into(),
            ));
        }
        let url = config
            .database_url
            .as_deref()
            .ok_or_else(|| Error::BadRequest("HINDSIGHT_API_DATABASE_URL is required".into()))?;
        let connection: PgConnectOptions = url.parse().map_err(db)?;
        let invalid = || Error::BadRequest("Invalid PostgreSQL pool limits or timeouts".into());
        let min = u32::try_from(config.db_pool_min_size).map_err(|_| invalid())?;
        let max = u32::try_from(config.db_pool_max_size).map_err(|_| invalid())?;
        let acquire = u64::try_from(config.db_acquire_timeout).map_err(|_| invalid())?;
        let entity_candidate_batch = usize::try_from(config.retain_entity_resolution_batch_size)
            .ok()
            .filter(|size| *size > 0)
            .ok_or_else(invalid)?;
        let max_query_terms =
            usize::try_from(config.bm25_max_query_terms).map_err(|_| invalid())?;
        let statement = config.db_statement_timeout;
        let command = config.db_command_timeout;
        let ann_scan_tuples = ann_scan_tuples(config)?;
        if max == 0
            || min > max
            || acquire == 0
            || statement < 0
            || command < 0
            || config.vector_index_min_rows < 0
            || !config.entity_trgm_similarity_threshold.is_finite()
            || !(0.0..=1.0).contains(&config.entity_trgm_similarity_threshold)
            || config
                .db_max_parallel_workers_per_gather
                .is_some_and(|value| value < 0)
            || config.retain_entity_resolution_max_candidates < 1
            || !(0.0..=1.0).contains(&config.text_search_extension_native_max_term_doc_freq)
        {
            return Err(invalid());
        }
        // D-023: let PostgreSQL cancel the query at the shorter active deadline.
        let deadline = match (statement, command) {
            (0, timeout) | (timeout, 0) => timeout,
            (server, client) => server.min(client),
        };
        let settings = SessionSettings {
            statement_timeout_ms: deadline
                .checked_mul(1000)
                .filter(|ms| i32::try_from(*ms).is_ok())
                .ok_or_else(invalid)?,
            parallel_workers: config.db_max_parallel_workers_per_gather,
            trigram_threshold: config.entity_trgm_similarity_threshold,
        };
        let reapply = config.db_session_setup_on_acquire;
        let pool = PgPoolOptions::new()
            .min_connections(min)
            .max_connections(max)
            .acquire_timeout(Duration::from_secs(acquire))
            .after_connect(move |conn, _| Box::pin(settings.apply(conn)))
            .before_acquire(move |conn, _| {
                Box::pin(async move {
                    if reapply {
                        settings.apply(conn).await?;
                    }
                    Ok(true)
                })
            })
            .connect_with(connection)
            .await
            .map_err(db)?;
        let mut conn = pool.acquire().await.map_err(db)?;
        require_postgres_18(&mut conn).await?;
        drop(conn);
        Ok(Self {
            pool,
            native_file_storage: config.file_storage_type == "native",
            vector_index_min_rows: config.vector_index_min_rows,
            text_search_language: config.text_search_extension_native_language.clone(),
            entity_candidate_limit: config.retain_entity_resolution_max_candidates,
            entity_candidate_batch,
            max_term_doc_frequency: config.text_search_extension_native_max_term_doc_freq,
            bm25_max_query_terms: if max_query_terms == 0 {
                usize::MAX
            } else {
                max_query_terms
            },
            bm25_selective_terms: config.bm25_selective_terms,
            ann_scan_tuples,
            observation_history: config.enable_observation_history,
            observation_history_limit: config.observation_history_max_entries.max(0),
            global_webhook_events: config
                .webhook_url
                .as_ref()
                .filter(|url| !url.is_empty())
                .map(|_| config.webhook_event_types.clone()),
        })
    }

    /// The shared pool, for direct integration with the PostgreSQL worker.
    #[must_use]
    pub const fn pool(&self) -> &PgPool {
        &self.pool
    }

    pub(crate) async fn acquire(&self) -> Result<sqlx::pool::PoolConnection<Postgres>> {
        let start = std::time::Instant::now();
        for attempt in 0.. {
            match self.pool.acquire().await {
                Ok(connection) => {
                    if start.elapsed() > Duration::from_secs(1) {
                        tracing::warn!(elapsed = ?start.elapsed(), "Slow PostgreSQL connection acquisition");
                    }
                    return Ok(connection);
                }
                Err(error) if attempt < 3 && transient_acquire(&error) => {
                    let ceiling = 500_u64 << attempt;
                    let jitter = u64::from(uuid::Uuid::new_v4().as_u128().to_le_bytes()[0]);
                    tokio::time::sleep(Duration::from_millis(ceiling / 2 + ceiling * jitter / 512))
                        .await;
                }
                Err(error) => return Err(db(error)),
            }
        }
        unreachable!("unbounded retry loop returns on its last attempt")
    }

    /// Run a short bank write transaction under the D-030 advisory lock.
    ///
    /// # Errors
    ///
    /// Propagates storage failures and closure errors, including `Error::Replan`.
    pub async fn with_bank_commit<T>(
        &self,
        schema: &Schema<'_>,
        bank: &str,
        write: impl for<'t> AsyncFnOnce(&'t mut PgTx) -> Result<T>,
    ) -> Result<T> {
        let mut tx = self.begin_bank_commit(schema, bank).await?;
        let value = write(&mut tx).await?;
        tx.commit().await.map_err(db)?;
        Ok(value)
    }

    pub(crate) async fn begin_bank_commit(&self, schema: &Schema<'_>, bank: &str) -> Result<PgTx> {
        let connection = self.acquire().await?;
        let mut tx = Transaction::begin(connection, None).await.map_err(db)?;
        sqlx::query("SELECT pg_advisory_xact_lock(hashtext('bank:' || $1 || ':' || $2))")
            .bind(schema.as_str())
            .bind(bank)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        Ok(tx)
    }
}

fn ann_scan_tuples(config: &HindsightConfig) -> Result<Option<i32>> {
    if !config.ann_iterative_scan {
        return Ok(None);
    }
    let tuples = i32::try_from(config.ann_max_scan_tuples)
        .ok()
        .filter(|tuples| *tuples > 0)
        .ok_or_else(|| Error::BadRequest("Invalid ANN max scan tuples".into()))?;
    Ok(Some(tuples))
}

fn transient_acquire(error: &sqlx::Error) -> bool {
    match error {
        sqlx::Error::Io(_) | sqlx::Error::PoolTimedOut => true,
        sqlx::Error::Database(error) => error.code().is_some_and(|code| {
            code.starts_with("08") || matches!(code.as_ref(), "53300" | "57P03" | "40P01")
        }),
        _ => false,
    }
}

pub(crate) async fn require_postgres_18(conn: &mut PgConnection) -> Result<()> {
    // D-014: storage has a single supported major version.
    let major: i32 =
        sqlx::query_scalar("SELECT current_setting('server_version_num')::integer / 10000")
            .fetch_one(conn)
            .await
            .map_err(db)?;
    if major != 18 {
        return Err(Error::BadRequest(format!(
            "Hindsight storage requires PostgreSQL 18, found {major}"
        )));
    }
    Ok(())
}
