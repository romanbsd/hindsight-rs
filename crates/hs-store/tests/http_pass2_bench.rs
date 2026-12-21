//! Release client benchmarks for Doc 11's second performance pass.
use hs_core::{config::HindsightConfig, time::isoformat_utc};
use hs_store::{ChunkListRow, DocumentListRow, EntityListRow, MemoryListRow, PgStore};
use serde::Serialize;
use serde_json::{Value, json};
use sqlx::{FromRow, PgConnection, Row, postgres::PgRow};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

async fn fixture() -> (PgStore, sqlx::pool::PoolConnection<sqlx::Postgres>) {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let mut conn = store.pool().acquire().await.unwrap();
    sqlx::query("CREATE TEMP TABLE http_fixture AS SELECT i, gen_random_uuid() AS uid,'doc-'||i AS id,
        'bank-'||(i%4) AS bank_id,md5(i::text) AS hash,repeat(md5(i::text),16) AS body,
        now()+i*interval '1 second' AS created_at,now()+i*interval '2 seconds' AS updated_at,
        CASE WHEN i%7=0 THEN NULL ELSE now()+i*interval '1 second' END AS mentioned_at,
        ARRAY['tag-'||i%10,'scope'] AS tags,jsonb_build_object('name',i,'category','fixture') AS metadata,
        (i%10)::bigint AS count,i%10 AS priority
        FROM generate_series(1,24000)i").execute(&mut *conn).await.unwrap();
    sqlx::query("CREATE INDEX ON http_fixture(bank_id,created_at DESC,i DESC)")
        .execute(&mut *conn)
        .await
        .unwrap();
    sqlx::query("ANALYZE http_fixture")
        .execute(&mut *conn)
        .await
        .unwrap();
    (store, conn)
}

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

async fn json_rows(conn: &mut PgConnection, query: &str, dates: &[&str]) -> Vec<u8> {
    let (items, total): (sqlx::types::Json<Vec<Value>>, i64) =
        sqlx::query_as(sqlx::AssertSqlSafe(query.to_string()))
            .fetch_one(conn)
            .await
            .unwrap();
    let mut items = items.0;
    for item in &mut items {
        for field in dates {
            if let Some(value) = item[*field].as_str() {
                let timestamp = value.parse::<jiff::Timestamp>().unwrap();
                item[*field] = json!(isoformat_utc(timestamp));
            }
        }
    }
    serde_json::to_vec(&(items, total)).unwrap()
}

async fn typed_rows<T>(conn: &mut PgConnection, query: &str) -> Vec<u8>
where
    T: for<'r> FromRow<'r, PgRow> + Serialize,
{
    let rows = sqlx::query(sqlx::AssertSqlSafe(query.to_string()))
        .fetch_all(conn)
        .await
        .unwrap();
    let total = rows.first().map_or(0, |row| row.get::<i64, _>("total"));
    let items = rows
        .iter()
        .map(|row| T::from_row(row).unwrap())
        .collect::<Vec<_>>();
    serde_json::to_vec(&(items, total)).unwrap()
}

async fn bench_rows<T>(
    conn: &mut PgConnection,
    label: &str,
    order: &str,
    fields: &str,
    dates: &[&str],
) where
    T: for<'r> FromRow<'r, PgRow> + Serialize,
{
    let page =
        format!("SELECT {fields} FROM http_fixture WHERE bank_id='bank-1' ORDER BY i LIMIT 1000");
    let base = format!(
        "WITH p AS ({page}) SELECT jsonb_agg(to_jsonb(p) ORDER BY p.{order}),(SELECT count(*) FROM http_fixture WHERE bank_id='bank-1') FROM p"
    );
    let candidate = format!(
        "SELECT p.*,(SELECT count(*) FROM http_fixture WHERE bank_id='bank-1') AS total FROM ({page}) p ORDER BY p.{order}"
    );
    let old = json_rows(conn, &base, dates).await;
    let new = typed_rows::<T>(conn, &candidate).await;
    assert_eq!(
        serde_json::from_slice::<Value>(&old).unwrap(),
        serde_json::from_slice::<Value>(&new).unwrap(),
        "{label}"
    );
    let mut before = Vec::new();
    let mut after = Vec::new();
    for i in 0..13 {
        for baseline in [i % 2 == 0, i % 2 != 0] {
            let start = Instant::now();
            if baseline {
                black_box(json_rows(conn, &base, dates).await);
                if i > 1 {
                    before.push(start.elapsed());
                }
            } else {
                black_box(typed_rows::<T>(conn, &candidate).await);
                if i > 1 {
                    after.push(start.elapsed());
                }
            }
        }
    }
    eprintln!(
        "11 {label}: {:?} -> {:?}",
        median(&mut before),
        median(&mut after)
    );
}

#[tokio::test]
#[ignore = "release PostgreSQL 18 browse benchmark"]
async fn benchmark_http_pass2_rows() {
    let (_store, mut conn) = fixture().await;
    bench_rows::<MemoryListRow>(&mut conn,"memory rows","id",
        "uid AS id,body AS text,''::text AS context,created_at AS date,'world'::text AS fact_type,id document_id,id chunk_id,
        mentioned_at,mentioned_at occurred_start,NULL::timestamptz occurred_end,'one, two'::text entities,1 proof_count,tags,metadata,
        NULL::timestamptz consolidated_at,NULL::timestamptz consolidation_failed_at,NULL::timestamptz edited_at,updated_at,
        ARRAY[uid] source_memory_ids,'valid'::text state,NULL::text invalidation_reason,NULL::timestamptz invalidated_at",
        &["date","mentioned_at","occurred_start","occurred_end","consolidated_at","consolidation_failed_at","edited_at","updated_at","invalidated_at"]).await;
    bench_rows::<DocumentListRow>(&mut conn,"document rows","id",
        "id,bank_id,hash AS content_hash,created_at,updated_at,char_length(body) text_length,tags,metadata retain_params,metadata document_metadata,count memory_unit_count,ARRAY['id']::text[] matched_fields",
        &["created_at","updated_at"]).await;
    bench_rows::<ChunkListRow>(
        &mut conn,
        "chunk rows",
        "chunk_id",
        "id chunk_id,id document_id,bank_id,i chunk_index,body chunk_text,created_at",
        &["created_at"],
    )
    .await;
    bench_rows::<EntityListRow>(&mut conn,"entity rows","id",
        "uid AS id,id canonical_name,'entity'::text AS entity_kind,metadata,count mention_count,created_at first_seen,mentioned_at last_seen",
        &["first_seen","last_seen"]).await;
}

// Same bound predicates and ordering as model/directive list reads. Compare
// round trips in addition to the server-only SQL comparison.
#[tokio::test]
#[ignore = "release PostgreSQL 18 exact page benchmark"]
async fn benchmark_http_pass2_pages() {
    use sqlx::Connection;
    let (_store, mut conn) = fixture().await;
    for (label, order) in [
        ("model", "created_at DESC,i DESC"),
        ("directive", "priority DESC,created_at DESC,i DESC"),
        ("bank", "updated_at DESC,i"),
    ] {
        let count = "SELECT count(*) FROM http_fixture WHERE bank_id='bank-1'";
        let page = format!(
            "SELECT i,created_at,priority,updated_at FROM http_fixture WHERE bank_id='bank-1' ORDER BY {order} LIMIT 100 OFFSET 200"
        );
        let combined = format!(
            "WITH page AS ({page}) SELECT c.total,p.i FROM ({count}) c(total) LEFT JOIN page p ON true ORDER BY {order}"
        );
        let mut before = Vec::new();
        let mut after = Vec::new();
        for round in 0..13 {
            let start = Instant::now();
            let mut tx = conn
                .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
                .await
                .unwrap();
            let total: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(count.to_string()))
                .fetch_one(&mut *tx)
                .await
                .unwrap();
            let ids: Vec<i32> = sqlx::query_scalar(sqlx::AssertSqlSafe(page.clone()))
                .fetch_all(&mut *tx)
                .await
                .unwrap();
            tx.commit().await.unwrap();
            let elapsed = start.elapsed();
            let start = Instant::now();
            let rows: Vec<(i64, Option<i32>)> =
                sqlx::query_as(sqlx::AssertSqlSafe(combined.clone()))
                    .fetch_all(&mut *conn)
                    .await
                    .unwrap();
            let next = start.elapsed();
            assert_eq!(
                rows.iter()
                    .map(|(total, id)| (*total, id.unwrap()))
                    .collect::<Vec<_>>(),
                ids.into_iter().map(|id| (total, id)).collect::<Vec<_>>()
            );
            if round > 1 {
                before.push(elapsed);
                after.push(next);
            }
        }
        eprintln!(
            "13 {label} client: {:?} -> {:?}",
            median(&mut before),
            median(&mut after)
        );
    }
}
