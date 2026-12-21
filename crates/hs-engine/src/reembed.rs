//! Bounded online embedding migration, sharing the retain embedding text (D-111).
use futures_util::{StreamExt, stream::FuturesUnordered};
use hs_core::{Error, Result, types::FactType};
use hs_models::embed::{Embedder, check_vectors};
use hs_store::{
    PgStore, Schema,
    reembed::{self, Preparation, ReembedRow, ReembedTable},
};
use jiff::tz::TimeZone;
use sqlx::{Connection as _, PgConnection};
use std::time::Duration;

#[derive(Clone, Copy, Debug)]
pub struct ReembedOptions {
    pub batch_size: usize,
    pub concurrency: usize,
    pub sleep: Duration,
}
#[derive(Debug, PartialEq, Eq)]
pub struct ReembedResult {
    pub status: &'static str,
    pub rows_embedded: u64,
}
fn db(error: sqlx::Error) -> Error {
    Error::Db(Box::new(error))
}

async fn embed_rows(
    store: &PgStore,
    schema: &Schema<'_>,
    embedder: &dyn Embedder,
    rows: Vec<ReembedRow>,
    zone: &TimeZone,
) -> Result<(Vec<ReembedRow>, Vec<Vec<f32>>)> {
    let texts = rows
        .iter()
        .map(|row| match row.fact_type {
            Some(FactType::Observation) => row.text.clone(),
            Some(_) => crate::retain::reembed_fact_text(row, zone),
            None => format!("{} {}", row.name.as_deref().unwrap_or_default(), row.text),
        })
        .collect::<Vec<_>>();
    // Keep one physical embedding batch; attribute its logical inputs and usage
    // to their original bank incarnations before the maintenance write (D-109).
    let mut banks = std::collections::BTreeMap::<(&str, uuid::Uuid), Vec<&str>>::new();
    for (row, text) in rows.iter().zip(&texts) {
        banks
            .entry((&row.bank, row.bank_identity))
            .or_default()
            .push(text);
    }
    let info = embedder.describe();
    let ctx = hs_core::RequestContext::internal(schema.as_str());
    let mut calls = Vec::with_capacity(banks.len());
    let mut total = 0u64;
    for ((bank, id), texts) in banks {
        let weight = texts
            .iter()
            .map(|text| text.len().max(1) as u64)
            .sum::<u64>();
        total = total.saturating_add(weight);
        let trace = hs_core::telemetry::OperationTrace::new(
            store.telemetry().clone(),
            store.trace_sink(),
            bank,
            "reembed",
            &ctx,
        )
        .with_identity(id);
        let call = trace
            .scope(async { hs_models::embed::embedding_call(&info, "embedding_document", &texts) })
            .await;
        calls.push((texts.len(), weight, call));
    }
    let result = embedder.embed_documents_metered(texts).await;
    let usage = result.as_ref().map_or_else(
        |_| hs_core::telemetry::ModelUsage::default(),
        |batch| batch.usage,
    );
    let mut start = 0u64;
    for (count, weight, mut call) in calls {
        let end = start.saturating_add(weight);
        call.finish(
            result.is_ok(),
            usage.share(start, end, total),
            |_| serde_json::json!({"count":count,"dimension":embedder.dimension()}),
        );
        start = end;
    }
    let vectors = result?.vectors;
    check_vectors(&vectors, rows.len(), embedder.dimension())?;
    Ok((rows, vectors))
}

async fn fill(
    store: &PgStore,
    conn: &mut PgConnection,
    schema: &Schema<'_>,
    table: ReembedTable,
    embedder: &dyn Embedder,
    zone: &TimeZone,
    options: ReembedOptions,
) -> Result<u64> {
    let batch_size = i64::try_from(options.batch_size).map_err(anyhow::Error::from)?;
    let mut count = 0;
    let mut after = None;
    let mut pending = FuturesUnordered::new();
    let mut exhausted = false;
    loop {
        while !exhausted && pending.len() < options.concurrency {
            let rows = reembed::next_rows(conn, schema, table, after.as_ref(), batch_size).await?;
            if let Some(last) = rows.last() {
                after = Some(last.key.clone());
                pending.push(embed_rows(store, schema, embedder, rows, zone));
            } else {
                exhausted = true;
            }
        }
        let Some(batch) = pending.next().await else {
            break;
        };
        let (rows, vectors) = batch?;
        count += reembed::write_rows(conn, schema, table, &rows, vectors).await?;
        if !options.sleep.is_zero() {
            tokio::time::sleep(options.sleep).await;
        }
    }
    Ok(count)
}

async fn swap(
    store: &PgStore,
    conn: &mut PgConnection,
    schema: &Schema<'_>,
    embedder: &dyn Embedder,
    zone: &TimeZone,
    options: ReembedOptions,
    model: &str,
) -> Result<u64> {
    let mut tx = conn.begin().await.map_err(db)?;
    sqlx::query("SET LOCAL lock_timeout='5s'")
        .execute(&mut *tx)
        .await
        .map_err(db)?;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "LOCK TABLE {},{} IN SHARE ROW EXCLUSIVE MODE",
        schema.qualify("memory_units"),
        schema.qualify("mental_models")
    )))
    .execute(&mut *tx)
    .await
    .map_err(db)?;
    // Writers may have changed rows during the unlocked pass. Complete them
    // under the same write lock as the swap.
    let mut count = 0;
    for table in reembed::TABLES {
        count += fill(
            store,
            &mut tx,
            schema,
            table,
            embedder,
            zone,
            ReembedOptions {
                sleep: Duration::ZERO,
                ..options
            },
        )
        .await?;
    }
    reembed::swap_columns(&mut tx, schema, model).await?;
    tx.commit().await.map_err(db)?;
    Ok(count)
}
fn retryable_swap(error: &Error) -> bool {
    if let Error::Db(source) = error
        && let Some(database) = source
            .downcast_ref::<sqlx::Error>()
            .and_then(sqlx::Error::as_database_error)
    {
        return matches!(database.code().as_deref(), Some("55P03" | "40P01"));
    }
    false
}

/// Resume or start migration and atomically switch both vector columns.
/// # Errors
/// Returns invalid configuration, a competing migration, provider and database errors.
pub async fn reembed_schema(
    store: &PgStore,
    schema: &Schema<'_>,
    embedder: Option<&dyn Embedder>,
    zone: &TimeZone,
    options: ReembedOptions,
) -> Result<ReembedResult> {
    if !(1..=4096).contains(&options.batch_size)
        || !(1..=64).contains(&options.concurrency)
        || options.batch_size.saturating_mul(options.concurrency) > 16384
    {
        return Err(Error::BadRequest(
            "Reembed batch-size must be 1..4096, concurrency 1..64, and at most 16384 in-flight rows".into(),
        ));
    }
    let _lease = store
        .try_worker_lease(&format!("reembed:{}", schema.as_str()))
        .await?
        .ok_or_else(|| Error::Conflict("Re-embedding is already running for this schema".into()))?;
    let mut conn = store.pool().acquire().await.map_err(db)?;
    let Some(embedder) = embedder else {
        reembed::finish(&mut conn, schema).await?;
        return Ok(ReembedResult {
            status: "finished",
            rows_embedded: 0,
        });
    };
    let model = embedder.describe().storage_model_id();
    let dimension = embedder.dimension();
    let mut rows_embedded = 0;
    let prep = reembed::prepare(&mut conn, schema, dimension, &model).await?;
    if prep == Preparation::Fill {
        for table in reembed::TABLES {
            loop {
                let count = fill(store, &mut conn, schema, table, embedder, zone, options).await?;
                rows_embedded += count;
                if count < u64::try_from(options.batch_size).map_err(anyhow::Error::from)? {
                    break;
                }
            }
        }
        reembed::build_next_indexes(store, &mut conn, schema, dimension).await?;
        for attempt in 1..=20 {
            match swap(store, &mut conn, schema, embedder, zone, options, &model).await {
                Ok(count) => {
                    rows_embedded += count;
                    break;
                }
                Err(error) if attempt < 20 && retryable_swap(&error) => {
                    tracing::warn!(%error,attempt,schema=schema.as_str(),"Reembed swap lock unavailable; retrying");
                    tokio::time::sleep(Duration::from_secs(attempt.min(10))).await;
                }
                Err(error) => return Err(error),
            }
        }
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "ANALYZE {},{}",
            schema.qualify("memory_units"),
            schema.qualify("mental_models")
        )))
        .execute(&mut *conn)
        .await
        .map_err(db)?;
    }
    drop(conn);
    for bank in store.admin_bank_ids(schema).await? {
        store.admin_repair_indexes(schema, &bank, false).await?;
    }
    Ok(ReembedResult {
        status: if prep == Preparation::Fill {
            "swapped"
        } else {
            "already swapped"
        },
        rows_embedded,
    })
}
