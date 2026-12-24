//! Online migration between passage embedding models (D-111).
use crate::{PgStore, Schema, db, quote_ident, types::optional_moment, vectors};
use hs_core::{Error, Result, types::FactType};
use jiff::Timestamp;
use sqlx::{Connection as _, PgConnection, Postgres, Row, Transaction};
use uuid::Uuid;

const NEXT: &str = "embedding_next";
const TRIGGER: &str = "hindsight_reembed";
pub const TABLES: [ReembedTable; 2] = [ReembedTable::Memories, ReembedTable::MentalModels];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReembedTable {
    Memories,
    MentalModels,
}
impl ReembedTable {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Memories => "memory_units",
            Self::MentalModels => "mental_models",
        }
    }
    const fn keys(self) -> &'static str {
        match self {
            Self::Memories => "id",
            Self::MentalModels => "bank_id,id",
        }
    }
    fn function(self, s: &Schema<'_>) -> String {
        s.qualify(&format!("{TRIGGER}_{}", self.name()))
    }
}
#[derive(Clone, Debug)]
pub enum ReembedKey {
    Memory(Uuid),
    Model(String, String),
}
#[derive(Debug)]
pub struct ReembedRow {
    pub key: ReembedKey,
    pub version: String,
    pub text: String,
    pub name: Option<String>,
    pub bank: String,
    pub bank_identity: Uuid,
    pub fact_type: Option<FactType>,
    pub entities: Vec<String>,
    pub occurred_start: Option<Timestamp>,
    pub occurred_end: Option<Timestamp>,
    pub mentioned_at: Option<Timestamp>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Preparation {
    Fill,
    AlreadySwapped,
}

fn mismatch(model: &str, current: &str) -> Error {
    Error::Conflict(format!(
        "Embedding vectors use model {current}; configured model is {model}. Finish the re-embedding rollout or use the target model."
    ))
}
async fn column_dimension(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    table: ReembedTable,
    column: &str,
) -> Result<Option<i32>> {
    sqlx::query_scalar("SELECT atttypmod FROM pg_attribute WHERE attrelid=to_regclass($1) AND attname=$2 AND NOT attisdropped").bind(s.qualify(table.name())).bind(column).fetch_optional(conn).await.map_err(db)
}
async fn column_model(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    table: &str,
    column: &str,
) -> Result<Option<String>> {
    sqlx::query_scalar("SELECT col_description(attrelid,attnum) FROM pg_attribute WHERE attrelid=to_regclass($1) AND attname=$2 AND NOT attisdropped").bind(s.qualify(table)).bind(column).fetch_optional(conn).await.map_err(db).map(Option::flatten)
}
async fn guard_exists(conn: &mut PgConnection, s: &Schema<'_>, table: &str) -> Result<bool> {
    sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM pg_trigger t WHERE t.tgrelid=to_regclass($1) AND t.tgname=$2 AND NOT t.tgisinternal)").bind(s.qualify(table)).bind(TRIGGER).fetch_one(conn).await.map_err(db)
}

pub(crate) async fn require_model_in(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    table: &str,
    model: &str,
) -> Result<()> {
    if guard_exists(conn, s, table).await?
        && let Some(current) = column_model(conn, s, table, "embedding").await?
        && current != model
        && column_model(conn, s, table, NEXT).await?.is_none()
    {
        return Err(mismatch(model, &current));
    }
    Ok(())
}
async fn sql_literal(conn: &mut PgConnection, text: &str) -> Result<String> {
    sqlx::query_scalar("SELECT quote_literal($1::text)")
        .bind(text)
        .fetch_one(conn)
        .await
        .map_err(db)
}
async fn set_model(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    table: ReembedTable,
    model: &str,
) -> Result<()> {
    let literal = sql_literal(conn, model).await?;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "COMMENT ON COLUMN {}.{NEXT} IS {literal}",
        s.qualify(table.name())
    )))
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}
async fn install_function(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    table: ReembedTable,
    body: &str,
) -> Result<()> {
    // The SQL body contains quoted user values. Use a generated dollar-quote
    // delimiter that cannot collide with those values.
    let delimiter = format!("$h{}$", Uuid::new_v4().simple());
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!("CREATE OR REPLACE FUNCTION {}() RETURNS trigger LANGUAGE plpgsql AS {delimiter}BEGIN {body} RETURN NEW; END;{delimiter}",table.function(s)))).execute(conn).await.map_err(db)?;
    Ok(())
}
async fn vector_indexes(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    table: ReembedTable,
    column: &str,
) -> Result<Vec<String>> {
    sqlx::query_scalar("SELECT DISTINCT c.relname FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid JOIN pg_attribute a ON a.attrelid=i.indrelid AND a.attnum=ANY(i.indkey) WHERE i.indrelid=to_regclass($1) AND a.attname=$2").bind(s.qualify(table.name())).bind(column).fetch_all(conn).await.map_err(db)
}
async fn drop_index(conn: &mut PgConnection, s: &Schema<'_>, index: &str) -> Result<()> {
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "DROP INDEX CONCURRENTLY IF EXISTS {}",
        s.qualify(index)
    )))
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}
async fn create_index(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    index: &str,
    definition: &str,
) -> Result<()> {
    let valid: Option<bool> =
        sqlx::query_scalar("SELECT indisvalid FROM pg_index WHERE indexrelid=to_regclass($1)")
            .bind(s.qualify(index))
            .fetch_optional(&mut *conn)
            .await
            .map_err(db)?;
    if valid == Some(true) {
        return Ok(());
    }
    if valid == Some(false) {
        drop_index(conn, s, index).await?;
    }
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "CREATE INDEX CONCURRENTLY {} ON {definition}",
        quote_ident(index)
    )))
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

/// Prepare nullable side columns and invalidation triggers while preserving
/// old embeddings. Existing matching side columns survive interruptions.
/// # Errors
/// Propagates database and model conflicts.
pub async fn prepare(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    dimension: usize,
    model: &str,
) -> Result<Preparation> {
    if dimension == 0 || dimension > 16_000 {
        return Err(Error::BadRequest("Invalid pgvector dimension".into()));
    }
    let dim = i32::try_from(dimension).map_err(anyhow::Error::from)?;
    let already = column_dimension(conn, s, ReembedTable::Memories, NEXT)
        .await?
        .is_none()
        && guard_exists(conn, s, "memory_units").await?;
    if already {
        if let Some(current) = column_model(conn, s, "memory_units", "embedding").await?
            && current != model
        {
            return Err(mismatch(model, &current));
        }
        return Ok(Preparation::AlreadySwapped);
    }
    for table in TABLES {
        let relation = s.qualify(table.name());
        let previous = column_dimension(conn, s, table, NEXT).await?;
        let previous_model = column_model(conn, s, table.name(), NEXT).await?;
        {
            let mut tx = conn.begin().await.map_err(db)?;
            if previous.is_some()
                && (previous != Some(dim) || previous_model.as_deref() != Some(model))
            {
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "ALTER TABLE {relation} DROP COLUMN {NEXT}"
                )))
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            }
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "ALTER TABLE {relation} ADD COLUMN IF NOT EXISTS {NEXT} public.vector({dim})"
            )))
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            if previous_model.as_deref() != Some(model) || previous != Some(dim) {
                set_model(&mut tx, s, table, model).await?;
            }
            let source = match table {
                ReembedTable::Memories => "NEW.text IS DISTINCT FROM OLD.text",
                ReembedTable::MentalModels => {
                    "NEW.name IS DISTINCT FROM OLD.name OR NEW.content IS DISTINCT FROM OLD.content"
                }
            };
            let body = format!(
                "IF TG_OP = 'UPDATE' AND (NEW.embedding IS DISTINCT FROM OLD.embedding OR {source}) THEN NEW.{NEXT} := NULL; END IF;"
            );
            install_function(&mut tx, s, table, &body).await?;
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "DROP TRIGGER IF EXISTS {TRIGGER} ON {relation}"
            )))
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            sqlx::query(sqlx::AssertSqlSafe(format!("CREATE TRIGGER {TRIGGER} BEFORE INSERT OR UPDATE ON {relation} FOR EACH ROW EXECUTE FUNCTION {}()",table.function(s)))).execute(&mut *tx).await.map_err(db)?;
            tx.commit().await.map_err(db)?;
        }
        // Existing old vectors remain usable through exact search.
        for index in vector_indexes(conn, s, table, "embedding").await? {
            drop_index(conn, s, &index).await?;
        }
        create_index(
            conn,
            s,
            &format!("{TRIGGER}_todo_{}", table.name()),
            &format!(
                "{relation} ({}) WHERE {NEXT} IS NULL AND embedding IS NOT NULL",
                table.keys()
            ),
        )
        .await?;
    }
    Ok(Preparation::Fill)
}

/// Load one keyset batch of rows whose current embedding still needs replacement.
/// # Errors
/// Propagates query and decoding errors.
pub async fn next_rows(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    table: ReembedTable,
    after: Option<&ReembedKey>,
    limit: i64,
) -> Result<Vec<ReembedRow>> {
    let relation = s.qualify(table.name());
    match table {
        ReembedTable::Memories => {
            let after = match after {
                Some(ReembedKey::Memory(id)) => Some(*id),
                None => None,
                _ => return Err(Error::BadRequest("Invalid re-embed cursor".into())),
            };
            let entities = s.qualify("entities");
            let links = s.qualify("unit_entities");
            let rows=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT x.id,x.bank_id,b.internal_id AS bank_identity,x.xmin::text AS version,x.text,x.fact_type,x.occurred_start,x.occurred_end,x.mentioned_at,ARRAY(SELECT e.canonical_name FROM {links} ue JOIN {entities} e ON e.id=ue.entity_id AND e.bank_id=x.bank_id WHERE ue.unit_id=x.id ORDER BY e.canonical_name) AS entities FROM {relation} x JOIN {} b ON b.bank_id=x.bank_id WHERE x.embedding_next IS NULL AND x.embedding IS NOT NULL AND ($1::uuid IS NULL OR x.id>$1) ORDER BY x.id LIMIT $2",s.qualify("banks")))).bind(after).bind(limit).fetch_all(conn).await.map_err(db)?;
            rows.iter()
                .map(|r| {
                    Ok(ReembedRow {
                        key: ReembedKey::Memory(r.try_get("id").map_err(db)?),
                        version: r.try_get("version").map_err(db)?,
                        text: r.try_get("text").map_err(db)?,
                        name: None,
                        bank: r.try_get("bank_id").map_err(db)?,
                        bank_identity: r.try_get("bank_identity").map_err(db)?,
                        fact_type: Some(
                            r.try_get::<crate::PgFactType, _>("fact_type")
                                .map_err(db)?
                                .0,
                        ),
                        entities: r.try_get("entities").map_err(db)?,
                        occurred_start: optional_moment(r, "occurred_start")?,
                        occurred_end: optional_moment(r, "occurred_end")?,
                        mentioned_at: optional_moment(r, "mentioned_at")?,
                    })
                })
                .collect()
        }
        ReembedTable::MentalModels => {
            let (bank, id) = match after {
                Some(ReembedKey::Model(bank, id)) => (Some(bank), Some(id)),
                None => (None, None),
                _ => return Err(Error::BadRequest("Invalid re-embed cursor".into())),
            };
            let rows=sqlx::query(sqlx::AssertSqlSafe(format!("SELECT x.bank_id,x.id,x.xmin::text AS version,x.name,x.content,b.internal_id AS bank_identity FROM {relation} x JOIN {} b ON b.bank_id=x.bank_id WHERE x.embedding_next IS NULL AND x.embedding IS NOT NULL AND ($1::text IS NULL OR (x.bank_id,x.id)>($1,$2)) ORDER BY x.bank_id,x.id LIMIT $3",s.qualify("banks")))).bind(bank).bind(id).bind(limit).fetch_all(conn).await.map_err(db)?;
            rows.iter()
                .map(|r| {
                    let bank: String = r.try_get("bank_id").map_err(db)?;
                    Ok(ReembedRow {
                        key: ReembedKey::Model(bank.clone(), r.try_get("id").map_err(db)?),
                        bank,
                        bank_identity: r.try_get("bank_identity").map_err(db)?,
                        version: r.try_get("version").map_err(db)?,
                        text: r
                            .try_get::<Option<String>, _>("content")
                            .map_err(db)?
                            .unwrap_or_default(),
                        name: r.try_get("name").map_err(db)?,
                        fact_type: None,
                        entities: Vec::new(),
                        occurred_start: None,
                        occurred_end: None,
                        mentioned_at: None,
                    })
                })
                .collect()
        }
    }
}
/// Commit only embeddings whose source row still has the selected version.
/// # Errors
/// Rejects inconsistent batches or database errors.
pub async fn write_rows(
    conn: &mut PgConnection,
    s: &Schema<'_>,
    table: ReembedTable,
    rows: &[ReembedRow],
    vectors: Vec<Vec<f32>>,
) -> Result<u64> {
    if rows.len() != vectors.len() {
        return Err(Error::Conflict("Embedding batch lengths differ".into()));
    }
    let embeddings = vectors
        .into_iter()
        .map(pgvector::Vector::from)
        .collect::<Vec<_>>();
    let versions = rows.iter().map(|r| &r.version).collect::<Vec<_>>();
    let relation = s.qualify(table.name());
    let n = match table {
        ReembedTable::Memories => {
            let ids = rows
                .iter()
                .map(|r| match r.key {
                    ReembedKey::Memory(id) => Ok(id),
                    ReembedKey::Model(..) => Err(Error::Replan),
                })
                .collect::<Result<Vec<_>>>()?;
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {relation} x SET embedding_next=v.embedding FROM unnest($1::uuid[],$2::text[],$3::public.vector[]) v(id,version,embedding) WHERE x.id=v.id AND x.xmin::text=v.version"))).bind(ids).bind(versions).bind(embeddings).execute(conn).await.map_err(db)?.rows_affected()
        }
        ReembedTable::MentalModels => {
            let keys = rows
                .iter()
                .map(|r| match &r.key {
                    ReembedKey::Model(bank, id) => Ok((bank, id)),
                    ReembedKey::Memory(_) => Err(Error::Replan),
                })
                .collect::<Result<Vec<_>>>()?;
            let (banks, ids): (Vec<_>, Vec<_>) = keys.into_iter().unzip();
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {relation} x SET embedding_next=v.embedding FROM unnest($1::text[],$2::text[],$3::text[],$4::public.vector[]) v(bank,id,version,embedding) WHERE x.bank_id=v.bank AND x.id=v.id AND x.xmin::text=v.version"))).bind(banks).bind(ids).bind(versions).bind(embeddings).execute(conn).await.map_err(db)?.rows_affected()
        }
    };
    Ok(n)
}

/// Build indexes on the next columns before the brief swap lock.
/// # Errors
/// Propagates database failures.
pub async fn build_next_indexes(
    store: &PgStore,
    conn: &mut PgConnection,
    s: &Schema<'_>,
    dimension: usize,
) -> Result<()> {
    if dimension > usize::try_from(vectors::HNSW_MAX_DIMENSIONS).unwrap_or(2000) {
        return Ok(());
    }
    let model_table = s.qualify("mental_models");
    create_index(
        conn,
        s,
        "idx_mental_models_embedding_next",
        &format!("{model_table} USING hnsw (embedding_next public.vector_cosine_ops)"),
    )
    .await?;
    let memory = s.qualify("memory_units");
    let facts = vectors::FACT_TYPES.map(FactType::as_str);
    let partitions: Vec<(String,Uuid,crate::PgFactType,String)> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT b.bank_id,b.internal_id,f.fact,quote_literal(b.bank_id) FROM {} b
         CROSS JOIN unnest($1::text[]) f(fact) WHERE b.kind='memory'
         AND CASE WHEN $2::bigint=0 THEN true ELSE
         (SELECT count(*) FROM (SELECT 1 FROM {memory} WHERE bank_id=b.bank_id AND fact_type=f.fact AND embedding_next IS NOT NULL LIMIT $2) eligible)>=$2 END
         ORDER BY b.bank_id,f.fact",s.qualify("banks")
    ))).bind(&facts[..]).bind(store.vector_index_min_rows).fetch_all(&mut *conn).await.map_err(db)?;
    for (bank, id, crate::PgFactType(fact), literal) in partitions {
        let name = format!("{}_next", vectors::bank_index_name(fact, id));
        create_index(conn,s,&name,&format!("{memory} USING hnsw (embedding_next public.vector_cosine_ops) WHERE fact_type='{}' AND bank_id={literal}",fact.as_str())).await?;
        // Keep references to the owning bank in diagnostic context.
        tracing::debug!(%bank,index=%name,"Reembed index ready");
    }
    Ok(())
}
/// Reserve one connection for a whole migration.
/// # Errors
/// Propagates connection errors.
pub async fn connection(store: &PgStore) -> Result<sqlx::pool::PoolConnection<Postgres>> {
    store.pool.acquire().await.map_err(db)
}

/// Start the swap transaction, blocking other writers for at most the lock timeout.
/// # Errors
/// Propagates PostgreSQL errors; [`retryable_swap`] recognizes contention.
pub async fn begin_swap<'c>(
    conn: &'c mut PgConnection,
    s: &Schema<'_>,
) -> Result<Transaction<'c, Postgres>> {
    let mut tx = conn.begin().await.map_err(db)?;
    sqlx::query("SET LOCAL lock_timeout='5s'")
        .execute(&mut *tx)
        .await
        .map_err(db)?;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "LOCK TABLE {},{} IN SHARE ROW EXCLUSIVE MODE",
        s.qualify("memory_units"),
        s.qualify("mental_models")
    )))
    .execute(&mut *tx)
    .await
    .map_err(db)?;
    Ok(tx)
}

/// Whether a swap failed on a lock timeout or deadlock and can be attempted again.
#[must_use]
pub fn retryable_swap(error: &Error) -> bool {
    if let Error::Db(source) = error
        && let Some(database) = source
            .downcast_ref::<sqlx::Error>()
            .and_then(sqlx::Error::as_database_error)
    {
        return matches!(database.code().as_deref(), Some("55P03" | "40P01"));
    }
    false
}

/// Refresh planner statistics for the swapped columns.
/// # Errors
/// Propagates PostgreSQL errors.
pub async fn analyze(conn: &mut PgConnection, s: &Schema<'_>) -> Result<()> {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "ANALYZE {},{}",
        s.qualify("memory_units"),
        s.qualify("mental_models")
    )))
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    Ok(())
}

/// Swap two fully filled side columns while the caller holds both write locks.
/// # Errors
/// Rejects an incomplete fill and propagates PostgreSQL errors.
pub async fn commit_swap(
    mut tx: Transaction<'_, Postgres>,
    s: &Schema<'_>,
    model: &str,
) -> Result<()> {
    swap_columns(&mut tx, s, model).await?;
    tx.commit().await.map_err(db)
}

async fn swap_columns(conn: &mut PgConnection, s: &Schema<'_>, model: &str) -> Result<()> {
    let literal = sql_literal(conn, model).await?;
    for table in TABLES {
        let relation = s.qualify(table.name());
        let remaining:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {relation} WHERE embedding IS NOT NULL AND embedding_next IS NULL)"))).fetch_one(&mut *conn).await.map_err(db)?;
        if remaining {
            return Err(Error::Replan);
        }
        let indexes = vector_indexes(conn, s, table, NEXT).await?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "ALTER TABLE {relation} DROP COLUMN embedding"
        )))
        .execute(&mut *conn)
        .await
        .map_err(db)?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "ALTER TABLE {relation} RENAME COLUMN {NEXT} TO embedding"
        )))
        .execute(&mut *conn)
        .await
        .map_err(db)?;
        for index in indexes {
            if let Some(original) = index.strip_suffix("_next") {
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "ALTER INDEX {} RENAME TO {}",
                    s.qualify(&index),
                    quote_ident(original)
                )))
                .execute(&mut *conn)
                .await
                .map_err(db)?;
            }
        }
        let body = format!(
            "IF current_setting('hindsight.embedding_model', true) IS DISTINCT FROM {literal} AND ((TG_OP = 'INSERT' AND NEW.embedding IS NOT NULL) OR (TG_OP = 'UPDATE' AND NEW.embedding IS DISTINCT FROM OLD.embedding)) THEN RAISE EXCEPTION USING MESSAGE='hindsight re-embed: writes are shed until this server runs embedding model ' || {literal}, ERRCODE='HS503'; END IF;"
        );
        install_function(conn, s, table, &body).await?;
    }
    Ok(())
}
/// Remove the rollout write guard only after a completed swap.
/// # Errors
/// Refuses to remove an in-progress migration trigger and propagates PostgreSQL errors.
pub async fn finish(conn: &mut PgConnection, s: &Schema<'_>) -> Result<()> {
    let mut tx = conn.begin().await.map_err(db)?;
    for table in TABLES {
        if column_dimension(&mut tx, s, table, NEXT).await?.is_some() {
            return Err(Error::Conflict(
                "Re-embedding has not swapped yet; run reembed before --finish".into(),
            ));
        }
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP TRIGGER IF EXISTS {TRIGGER} ON {}",
            s.qualify(table.name())
        )))
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP FUNCTION IF EXISTS {}()",
            table.function(s)
        )))
        .execute(&mut *tx)
        .await
        .map_err(db)?;
    }
    tx.commit().await.map_err(db)
}
