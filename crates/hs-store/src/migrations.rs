use std::time::Instant;

use hs_core::{Error, Result, config::HindsightConfig};
use sha2::{Digest, Sha256};
use sqlx::{Connection, PgConnection, Postgres, Transaction, migrate::Migrator};

use crate::{
    PgStore, Schema, db, pool::require_postgres_18, quote_ident, vectors::HNSW_MAX_DIMENSIONS,
};

static MIGRATIONS: Migrator = sqlx::migrate!("../../migrations");
const ALEMBIC_HEAD: &str = "d8f3b1a6c2e9";
const ALEMBIC_COMPAT: &str = include_str!("../../../migrations/alembic_compat.txt");
const EXTENSIONS: [&str; 3] = ["vector", "pg_trgm", "btree_gin"];

/// Bootstrap, adopt, or upgrade the selected schema through the direct migration URL.
///
/// # Errors
///
/// Rejects unsupported PostgreSQL versions, incompatible Alembic revisions, and
/// integrity failures in the migration ledger. Database errors preserve their source.
pub async fn run_migrations(config: &HindsightConfig, schema: &Schema<'_>) -> Result<()> {
    let url = config
        .migration_database_url
        .as_deref()
        .or(config.database_url.as_deref())
        .ok_or_else(|| Error::BadRequest("HINDSIGHT_API_DATABASE_URL is required".into()))?;
    let mut connection = PgConnection::connect(url).await.map_err(db)?;
    migrate(&mut connection, schema).await
}

impl PgStore {
    /// Initialize storage and verify the active embedder's dimension.
    ///
    /// # Errors
    ///
    /// Propagates connection, migration, and dimension errors.
    pub async fn start(
        config: &HindsightConfig,
        s: &Schema<'_>,
        dimensions: usize,
    ) -> Result<Self> {
        let store = Self::connect(config).await?;
        if config.run_migrations_on_startup {
            run_migrations(config, s).await?;
        }
        store.ensure_embedding_dimension(s, dimensions).await?;
        Ok(store)
    }

    /// Migrate a schema using the store's pool.
    ///
    /// # Errors
    ///
    /// Propagates migration and database errors.
    pub async fn migrate(&self, schema: &Schema<'_>) -> Result<()> {
        let mut connection = self.acquire().await?;
        migrate(&mut connection, schema).await
    }

    /// Verify or resize the memory and mental model embedding columns at startup.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions and a mismatch in any populated table.
    pub async fn ensure_embedding_dimension(
        &self,
        schema: &Schema<'_>,
        dimension: usize,
    ) -> Result<()> {
        if !(1..=16_000).contains(&dimension) {
            return Err(Error::BadRequest(
                "Unsupported pgvector embedding dimension".into(),
            ));
        }
        let expected = i32::try_from(dimension)
            .map_err(|_| Error::BadRequest("Unsupported pgvector embedding dimension".into()))?;
        let connection = self.acquire().await?;
        let mut tx = Transaction::begin(connection, None).await.map_err(db)?;
        schema_lock(&mut tx, schema).await?;
        for table in ["memory_units", "mental_models"] {
            let relation = schema.qualify(table);
            let current: i32 = sqlx::query_scalar(
                "SELECT atttypmod FROM pg_catalog.pg_attribute
                   WHERE attrelid = $1::regclass AND attname = 'embedding' AND NOT attisdropped",
            )
            .bind(&relation)
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
            if current == expected {
                if let Some(model) = self.embedding_model_id.as_deref() {
                    crate::reembed::require_model_in(&mut tx, schema, table, model).await?;
                }
                continue;
            }
            // Hold the same lock ALTER TABLE needs before checking that there are no rows.
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "LOCK TABLE {relation} IN ACCESS EXCLUSIVE MODE"
            )))
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            let populated: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT EXISTS (SELECT 1 FROM {relation})"
            )))
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
            if populated {
                return Err(Error::Conflict(format!(
                    "{relation}.embedding is vector({current}), expected vector({expected}); run hindsight-admin reembed"
                )));
            }
            let model_index = "idx_mental_models_embedding";
            if table == "mental_models" && expected > HNSW_MAX_DIMENSIONS {
                // D-020: the empty models table can switch to exact vector search.
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "DROP INDEX IF EXISTS {}",
                    schema.qualify(model_index)
                )))
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            }
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "ALTER TABLE {relation} ALTER COLUMN embedding TYPE public.vector({expected})"
            )))
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            if table == "mental_models"
                && current > HNSW_MAX_DIMENSIONS
                && expected <= HNSW_MAX_DIMENSIONS
            {
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "CREATE INDEX IF NOT EXISTS {model_index} ON {relation}
                     USING hnsw (embedding public.vector_cosine_ops)"
                )))
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            }
        }
        tx.commit().await.map_err(db)
    }
}

async fn migrate(connection: &mut PgConnection, schema: &Schema<'_>) -> Result<()> {
    require_postgres_18(connection).await?;
    bootstrap_extensions(connection).await?;
    let mut tx = connection.begin().await.map_err(db)?;
    schema_lock(&mut tx, schema).await?;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "CREATE SCHEMA IF NOT EXISTS {}",
        quote_ident(schema.as_str())
    )))
    .execute(&mut *tx)
    .await
    .map_err(db)?;
    let search_path = format!("{}, public", quote_ident(schema.as_str()));
    sqlx::query("SELECT set_config('search_path', $1, true)")
        .bind(search_path)
        .execute(&mut *tx)
        .await
        .map_err(db)?;

    let version_table = schema.qualify("alembic_version");
    let has_version: bool = sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL")
        .bind(&version_table)
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
    if has_version {
        let revisions: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT version_num FROM {version_table}"
        )))
        .fetch_all(&mut *tx)
        .await
        .map_err(db)?;
        if !matches!(revisions.as_slice(), [revision] if ALEMBIC_COMPAT.lines().any(|acceptable| acceptable == revision))
        {
            return Err(Error::Conflict(format!(
                "Database is at Alembic revision {}; run the Python hindsight-admin run-db-migration to head {ALEMBIC_HEAD} first",
                if revisions.is_empty() {
                    "(missing)".into()
                } else {
                    revisions.join(", ")
                }
            )));
        }
    }
    run_ledger(&mut tx, schema, has_version).await?;
    tx.commit().await.map_err(db)
}

async fn run_ledger(
    tx: &mut Transaction<'_, Postgres>,
    schema: &Schema<'_>,
    adopt: bool,
) -> Result<()> {
    let ledger = schema.qualify("_sqlx_migrations");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "CREATE TABLE IF NOT EXISTS {ledger} (
            version BIGINT PRIMARY KEY,
            description TEXT NOT NULL,
            installed_on TIMESTAMPTZ NOT NULL DEFAULT now(),
            success BOOLEAN NOT NULL,
            checksum BYTEA NOT NULL,
            execution_time BIGINT NOT NULL
        )",
    )))
    .execute(&mut **tx)
    .await
    .map_err(db)?;
    let applied: Vec<(i64, bool, Vec<u8>)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT version, success, checksum FROM {ledger} ORDER BY version"
    )))
    .fetch_all(&mut **tx)
    .await
    .map_err(db)?;
    for (version, success, checksum) in &applied {
        let valid = *success
            && MIGRATIONS.iter().any(|migration| {
                !migration.migration_type.is_down_migration()
                    && migration.version == *version
                    && migration.checksum.as_ref() == checksum
            });
        if !valid {
            return Err(Error::Conflict(format!(
                "Invalid SQLx migration ledger entry {version}"
            )));
        }
    }
    for migration in MIGRATIONS
        .iter()
        .filter(|migration| !migration.migration_type.is_down_migration())
    {
        if applied
            .iter()
            .any(|(version, _, _)| *version == migration.version)
        {
            continue;
        }
        let started = Instant::now();
        if !(adopt && migration.version == 1) {
            if migration.no_tx {
                return Err(Error::BadRequest(
                    "Tenant migrations must be transactional".into(),
                ));
            }
            sqlx::raw_sql(migration.sql.clone())
                .execute(&mut **tx)
                .await
                .map_err(db)?;
        }
        let elapsed = i64::try_from(started.elapsed().as_nanos()).unwrap_or(i64::MAX);
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {ledger} (version, description, success, checksum, execution_time)
             VALUES ($1, $2, true, $3, $4)",
        )))
        .bind(migration.version)
        .bind(migration.description.as_ref())
        .bind(migration.checksum.as_ref())
        .bind(elapsed)
        .execute(&mut **tx)
        .await
        .map_err(db)?;
    }
    Ok(())
}

async fn bootstrap_extensions(connection: &mut PgConnection) -> Result<()> {
    let mut tx = connection.begin().await.map_err(db)?;
    // Separate advisory-lock namespace from the Python-compatible schema locks.
    sqlx::query("SELECT pg_advisory_xact_lock(186872557, 1)")
        .execute(&mut *tx)
        .await
        .map_err(db)?;
    for extension in EXTENSIONS {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "CREATE EXTENSION IF NOT EXISTS {} WITH SCHEMA public",
            quote_ident(extension)
        )))
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let namespace: String = sqlx::query_scalar(
            "SELECT n.nspname FROM pg_catalog.pg_extension e JOIN pg_catalog.pg_namespace n
             ON n.oid = e.extnamespace WHERE e.extname = $1",
        )
        .bind(extension)
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if namespace != "public" {
            return Err(Error::Conflict(format!(
                "PostgreSQL extension {extension} must be installed in public"
            )));
        }
    }
    tx.commit().await.map_err(db)
}

async fn schema_lock(tx: &mut Transaction<'_, Postgres>, schema: &Schema<'_>) -> Result<()> {
    sqlx::query("SELECT pg_advisory_xact_lock($1)")
        .bind(schema_lock_id(schema.as_str()))
        .execute(&mut **tx)
        .await
        .map_err(db)?;
    Ok(())
}

fn schema_lock_id(schema: &str) -> i64 {
    // Python takes the first eight bytes of SHA-256, modulo 2^31.
    let hash = Sha256::digest(schema.as_bytes());
    i64::from(u32::from_be_bytes([hash[4], hash[5], hash[6], hash[7]]) & 0x7fff_ffff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrations_share_the_python_lock_key() {
        assert_eq!(schema_lock_id("public"), 1_466_012_922);
    }
}
