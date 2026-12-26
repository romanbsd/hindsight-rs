use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use hs_core::{Error, Result, config::HindsightConfig};
use sqlx::{
    PgConnection, PgPool, Postgres, Transaction,
    postgres::{PgConnectOptions, PgPoolOptions},
};

use crate::{db, schema::Schema};

/// PostgreSQL transaction passed to repository write steps.
pub type PgTx = Transaction<'static, Postgres>;

/// Schema-qualified PostgreSQL repositories with optional replica retrieval.
#[derive(Clone)]
pub struct PgStore {
    pub(crate) pool: PgPool,
    read_pool: Option<PgPool>,
    acquire_timeout: Duration,
    pub(crate) telemetry: Arc<hs_core::telemetry::Telemetry>,
    pub(crate) observability: Arc<crate::observability::ObservabilityWriter>,
    runtime_monitor: Arc<Mutex<Option<hs_core::telemetry::RuntimeMonitor>>>,
    backlog_monitor: Arc<Mutex<Option<crate::observability::BacklogMonitor>>>,
    pub(crate) llm_trace_delete_with_document: TraceDeletion,
    pub(crate) embedding_model_id: Option<String>,
    pub(crate) native_file_storage: bool,
    pub(crate) vector_index_min_rows: i64,
    pub(crate) text_search_language: String,
    pub(crate) entity_candidate_limit: i64,
    pub(crate) entity_candidate_batch: usize,
    pub(crate) max_term_doc_frequency: f64,
    pub(crate) bm25_max_query_terms: usize,
    pub(crate) bm25_selective_terms: bool,
    pub(crate) ann_scan_tuples: Option<i32>,
    pub(crate) enable_observations: bool,
    pub(crate) observation_history_limit: Option<i64>,
    pub(crate) global_webhook_events: Option<Vec<String>>,
    default_bank_template: Option<Arc<hs_core::config::bank_template::BankTemplateManifest>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TraceDeletion {
    WithDocument,
    Retention,
}
#[derive(Clone, Copy)]
struct SessionSettings {
    statement_timeout_ms: i64,
    parallel_workers: Option<i64>,
    trigram_threshold: f64,
    cloud_files: bool,
}

impl SessionSettings {
    async fn apply(self, conn: &mut PgConnection, model: Option<&str>) -> sqlx::Result<()> {
        sqlx::query(
            "SELECT set_config('statement_timeout', $1, false),
                    set_config('jit', 'off', false),
                    set_config('pg_trgm.similarity_threshold', $2, false),
                    CASE WHEN $3::text IS NOT NULL THEN
                         set_config('max_parallel_workers_per_gather', $3, false)
                    END, CASE WHEN $4::text IS NOT NULL THEN set_config('hindsight.embedding_model',$4,false) END,
                    set_config('hindsight.cloud_files',$5,false)",
        )
        .bind(self.statement_timeout_ms.to_string())
        .bind(self.trigram_threshold.to_string())
        .bind(self.parallel_workers.map(|workers| workers.to_string()))
        .bind(model)
        .bind(if self.cloud_files { "on" } else { "off" })
        .execute(conn)
        .await?;
        Ok(())
    }
}

async fn connect_pool(
    connection: PgConnectOptions,
    limits: (u32, u32),
    acquire_timeout: Duration,
    settings: SessionSettings,
    reapply: bool,
    model: Option<&str>,
) -> Result<PgPool> {
    let (min, max) = limits;
    let connect_model = model.map(Arc::<str>::from);
    let acquire_model = connect_model.clone();
    let pool = PgPoolOptions::new()
        .min_connections(min)
        .max_connections(max)
        .acquire_timeout(acquire_timeout)
        .after_connect(move |conn, _| {
            let model = connect_model.clone();
            Box::pin(async move { settings.apply(conn, model.as_deref()).await })
        })
        .before_acquire(move |conn, _| {
            let model = acquire_model.clone();
            Box::pin(async move {
                if reapply {
                    settings.apply(conn, model.as_deref()).await?;
                }
                Ok(true)
            })
        })
        .connect_with(connection)
        .await
        .map_err(db)?;
    require_postgres_18(&mut *pool.acquire().await.map_err(db)?).await?;
    Ok(pool)
}

impl PgStore {
    /// Connect with the configured pool limits and verify PostgreSQL 18.
    ///
    /// # Errors
    ///
    /// Returns config errors for invalid pool settings and typed database errors on connection failure.
    pub async fn connect(config: &HindsightConfig) -> Result<Self> {
        Self::connect_with_embedding_model(config, None).await
    }
    /// Tag connections with the passage embedding model for re-embedding rollout fences.
    /// # Errors
    /// Returns the same configuration and database failures as connect.
    #[allow(clippy::too_many_lines)] // Connection setup and validated pool settings share one startup boundary.
    pub async fn connect_with_embedding_model(
        config: &HindsightConfig,
        model: Option<&str>,
    ) -> Result<Self> {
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
            cloud_files: config.file_storage_type != "native",
        };
        let acquire_timeout = Duration::from_secs(acquire);
        let reapply = config.db_session_setup_on_acquire;
        let pool = connect_pool(
            connection,
            (min, max),
            acquire_timeout,
            settings,
            reapply,
            model,
        )
        .await?;
        let read_pool = if let Some(url) = config
            .read_database_url
            .as_deref()
            .filter(|url| !url.is_empty())
        {
            let min = u32::try_from(config.read_db_pool_min_size).map_err(|_| invalid())?;
            let max = u32::try_from(config.read_db_pool_max_size).map_err(|_| invalid())?;
            if max == 0 || min > max {
                return Err(invalid());
            }
            Some(
                connect_pool(
                    url.parse().map_err(db)?,
                    (min, max),
                    acquire_timeout,
                    settings,
                    reapply,
                    model,
                )
                .await?,
            )
        } else {
            None
        };
        let telemetry = Arc::new(hs_core::telemetry::Telemetry::new(config)?);
        let observability =
            crate::observability::ObservabilityWriter::start(pool.clone(), telemetry.clone());
        Ok(Self {
            pool,
            read_pool,
            acquire_timeout,
            telemetry,
            observability,
            runtime_monitor: Arc::new(Mutex::new(None)),
            backlog_monitor: Arc::new(Mutex::new(None)),
            llm_trace_delete_with_document: if config.llm_trace_delete_with_document {
                TraceDeletion::WithDocument
            } else {
                TraceDeletion::Retention
            },
            embedding_model_id: model.map(str::to_owned),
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
            enable_observations: config.enable_observations,
            observation_history_limit: config
                .enable_observation_history
                .then_some(config.observation_history_max_entries.max(0)),
            global_webhook_events: config
                .webhook_url
                .as_ref()
                .filter(|url| !url.is_empty())
                .map(|_| config.webhook_event_types.clone()),
            default_bank_template: match hs_core::config::bank_template::load_default_bank_template(
                config,
            ) {
                Ok(manifest) => manifest.map(Arc::new),
                Err(error) => {
                    tracing::warn!(%error,"Ignoring invalid DEFAULT_BANK_TEMPLATE");
                    None
                }
            },
        })
    }

    /// Validated server-owned settings and definitions for new memory banks.
    #[must_use]
    pub fn default_bank_template(
        &self,
    ) -> Option<&hs_core::config::bank_template::BankTemplateManifest> {
        self.default_bank_template.as_deref()
    }

    /// The shared pool, for direct integration with the PostgreSQL worker.
    #[must_use]
    pub const fn pool(&self) -> &PgPool {
        &self.pool
    }

    /// The shared metrics registry for HTTP, model calls and the worker.
    #[must_use]
    pub fn telemetry(&self) -> &Arc<hs_core::telemetry::Telemetry> {
        &self.telemetry
    }
    /// Enqueue audit rows without stalling the request on storage I/O.
    #[must_use]
    pub fn enqueue_audit(&self, s: &Schema<'_>, row: &crate::observability::AuditRecord) -> bool {
        self.observability.audit(s.as_str(), row)
    }
    /// Non-blocking destination for model call traces.
    #[must_use]
    pub fn trace_sink(&self) -> Arc<dyn hs_core::telemetry::TraceSink> {
        self.observability.clone()
    }
    /// Flush rows already accepted into the observability writer.
    /// # Errors
    /// Returns a failure if the writer has stopped unexpectedly.
    pub async fn flush_observability(&self) -> Result<()> {
        self.observability.flush().await
    }
    /// Start runtime monitors once per store runtime.
    /// # Errors
    /// Propagates invalid settings and watchdog thread startup failures.
    pub fn start_runtime_monitor(&self, config: &HindsightConfig) -> Result<()> {
        let mut monitor = self
            .runtime_monitor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if monitor.is_none() {
            *monitor = Some(hs_core::telemetry::RuntimeMonitor::start(
                self.telemetry.clone(),
                config,
            )?);
        }
        if config.metrics_backlog_enabled {
            let mut monitor = self
                .backlog_monitor
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if monitor.is_none() {
                *monitor = Some(crate::observability::BacklogMonitor::start(
                    self.pool.clone(),
                    self.telemetry.clone(),
                    config.metrics_include_bank_id,
                ));
            }
        }
        Ok(())
    }
    /// Drain accepted telemetry before closing the pool.
    /// # Errors
    /// Propagates writer task failure.
    pub async fn shutdown_observability(&self) -> Result<()> {
        let monitor = self
            .runtime_monitor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(monitor) = monitor {
            monitor.shutdown().await;
        }
        let backlog = self
            .backlog_monitor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(backlog) = backlog {
            backlog.shutdown().await;
        }
        self.observability.shutdown().await
    }
    /// Refresh pool and runtime gauges prior to rendering the shared registry.
    #[allow(clippy::cast_precision_loss)] // Connection and task counters are observational.
    #[must_use]
    pub fn render_metrics(&self) -> String {
        self.telemetry
            .gauge("hindsight_db_pool_size", &[], f64::from(self.pool.size()));
        self.telemetry
            .gauge("hindsight_db_pool_idle", &[], self.pool.num_idle() as f64);
        self.telemetry.gauge(
            "hindsight_db_pool_min",
            &[],
            f64::from(self.pool.options().get_min_connections()),
        );
        self.telemetry.gauge(
            "hindsight_db_pool_max",
            &[],
            f64::from(self.pool.options().get_max_connections()),
        );
        self.telemetry.gauge(
            "hindsight_db_pool_waiting",
            &[],
            self.telemetry.pool_waiting() as f64,
        );
        self.telemetry.refresh_runtime_gauges();
        self.telemetry.render()
    }

    pub(crate) async fn acquire(&self) -> Result<sqlx::pool::PoolConnection<Postgres>> {
        self.acquire_from(&self.pool).await
    }

    /// D-113: only candidate retrieval uses the optional read pool; final hydration and
    /// authorization use the primary to enforce current visibility and deletion state.
    pub(crate) async fn acquire_recall(&self) -> Result<sqlx::pool::PoolConnection<Postgres>> {
        self.acquire_from(self.read_pool.as_ref().unwrap_or(&self.pool))
            .await
    }

    /// Verify that the configured replica can serve recall queries.
    /// # Errors
    /// Propagates acquisition or database errors from the secondary pool.
    pub async fn ping_recall_replica(&self) -> Result<()> {
        if let Some(pool) = &self.read_pool {
            let mut connection = self.acquire_from(pool).await?;
            sqlx::query("SELECT 1")
                .execute(&mut *connection)
                .await
                .map_err(db)?;
        }
        Ok(())
    }

    async fn acquire_from(&self, pool: &PgPool) -> Result<sqlx::pool::PoolConnection<Postgres>> {
        let _metric = self.telemetry.pool_wait();
        let start = std::time::Instant::now();
        // D-023: bound all acquisition attempts and backoff by one configured deadline.
        let deadline = tokio::time::Instant::now()
            .checked_add(self.acquire_timeout)
            .ok_or_else(|| Error::BadRequest("Invalid PostgreSQL acquire timeout".into()))?;
        for attempt in 0.. {
            let result = tokio::time::timeout_at(deadline, pool.acquire())
                .await
                .map_err(|_| db(sqlx::Error::PoolTimedOut))?;
            match result {
                Ok(connection) => {
                    if start.elapsed() > Duration::from_secs(1) {
                        tracing::warn!(elapsed = ?start.elapsed(), "Slow PostgreSQL connection acquisition");
                    }
                    return Ok(connection);
                }
                Err(error) if attempt < 3 && transient_acquire(&error) => {
                    let ceiling = 500_u64 << attempt;
                    let jitter = u64::from(uuid::Uuid::new_v4().as_u128().to_le_bytes()[0]);
                    let delay = Duration::from_millis(ceiling / 2 + ceiling * jitter / 512);
                    tokio::time::sleep_until(deadline.min(tokio::time::Instant::now() + delay))
                        .await;
                    if tokio::time::Instant::now() >= deadline {
                        return Err(db(error));
                    }
                }
                Err(error) => return Err(db(error)),
            }
        }
        unreachable!("unbounded retry loop returns on its last attempt")
    }

    /// Begin a short bank write transaction under the D-030 advisory lock.
    ///
    /// Dropping the transaction rolls it back. Prefer [`bank_commit!`](crate::bank_commit),
    /// which cannot forget the commit; otherwise end with [`Self::finish_bank_commit`].
    ///
    /// # Errors
    ///
    /// Propagates storage failures.
    pub async fn begin_bank_commit(&self, schema: &Schema<'_>, bank: &str) -> Result<PgTx> {
        let connection = self.acquire().await?;
        let begin = std::time::Instant::now();
        let mut tx = Transaction::begin(connection, None).await.map_err(db)?;
        hs_core::telemetry::OperationTrace::phase("pg.begin", begin.elapsed().as_secs_f64());
        let lock = std::time::Instant::now();
        sqlx::query("SELECT pg_advisory_xact_lock(hashtext('bank:' || $1 || ':' || $2))")
            .bind(schema.as_str())
            .bind(bank)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        hs_core::telemetry::OperationTrace::phase("pg.bank_lock", lock.elapsed().as_secs_f64());
        Ok(tx)
    }

    /// Commit when `result` is successful, otherwise roll back and return its error.
    ///
    /// # Errors
    ///
    /// Propagates the write error, including `Error::Replan`, or a commit failure.
    pub async fn finish_bank_commit<T>(tx: PgTx, result: Result<T>) -> Result<T> {
        let value = result?;
        let start = std::time::Instant::now();
        tx.commit().await.map_err(db)?;
        hs_core::telemetry::OperationTrace::phase("pg.commit", start.elapsed().as_secs_f64());
        Ok(value)
    }
}

#[doc(hidden)]
pub fn observe_bank_write(start: std::time::Instant) {
    hs_core::telemetry::OperationTrace::phase("pg.body", start.elapsed().as_secs_f64());
}

/// Run a short write in one bank transaction holding the D-030 advisory lock.
///
/// `bank_commit!(store, schema, bank, async |tx| { ... }).await` commits when the body
/// yields `Ok` (including through an early `return`) and rolls back when it yields `Err`
/// or is dropped. Keep the body short: no LLM, embedding or HTTP calls.
///
/// This is a macro because stable Rust cannot require a `Send` future from a callback
/// that borrows the transaction; an expanded `async` block is `Send` by inference.
#[macro_export]
macro_rules! bank_commit {
    ($store:expr, $schema:expr, $bank:expr, async |$tx:pat_param| $body:expr $(,)?) => {
        async {
            let mut guard = $store.begin_bank_commit($schema, $bank).await?;
            let start = std::time::Instant::now();
            let result = async {
                let $tx = &mut guard;
                $body
            }
            .await;
            $crate::observe_bank_write(start);
            $crate::PgStore::finish_bank_commit(guard, result).await
        }
    };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    #[ignore = "requires PostgreSQL 18 with pgvector"]
    async fn configured_recall_pool_is_distinct_and_primary_remains_writable() {
        let url = std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap();
        let replica = format!(
            "{url}{}application_name=hs_test_recall_replica",
            if url.contains('?') { "&" } else { "?" }
        );
        let config = HindsightConfig {
            database_url: Some(url),
            read_database_url: Some(replica),
            db_pool_min_size: 0,
            read_db_pool_min_size: 0,
            read_db_pool_max_size: 2,
            ..Default::default()
        };
        let store = PgStore::connect(&config).await.unwrap();
        let primary: String = sqlx::query_scalar("SELECT current_setting('application_name')")
            .fetch_one(&mut *store.acquire().await.unwrap())
            .await
            .unwrap();
        let secondary: String = sqlx::query_scalar("SELECT current_setting('application_name')")
            .fetch_one(&mut *store.acquire_recall().await.unwrap())
            .await
            .unwrap();
        assert_ne!(primary, secondary);
        assert_eq!(secondary, "hs_test_recall_replica");
        assert_eq!(
            store
                .read_pool
                .as_ref()
                .unwrap()
                .options()
                .get_max_connections(),
            2
        );
        store.ping_recall_replica().await.unwrap();
        store.shutdown_observability().await.unwrap();
        store.read_pool.as_ref().unwrap().close().await;
        store.pool.close().await;
    }
}
