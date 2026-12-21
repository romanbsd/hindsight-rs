//! Paired Doc 10 release benchmarks. Use only a disposable PostgreSQL 18 database.
use hs_core::{config::HindsightConfig, types::AsyncOperation};
use hs_store::{NewOperation, PgStore, Schema};
use serde_json::json;
use sqlx::Row;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    time::{Duration, Instant},
};
use uuid::Uuid;

fn report(label: &str, mut previous: Vec<Duration>, mut current: Vec<Duration>) {
    previous.sort_unstable();
    current.sort_unstable();
    eprintln!(
        "{label}: baseline {:?}, candidate {:?}",
        previous[previous.len() / 2],
        current[current.len() / 2]
    );
}

async fn fixture() -> (PgStore, String) {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        vector_index_min_rows: 10,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs_worker_bench_{}", Uuid::new_v4().simple());
    let s = Schema::new(&name).unwrap();
    store.migrate(&s).await.unwrap();
    store.ensure_embedding_dimension(&s, 3).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {}(bank_id) SELECT 'bank-' || n FROM generate_series(1,400) n",
        s.qualify("banks")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    (store, name)
}

async fn baseline_live_claims(
    store: &PgStore,
    s: &Schema<'_>,
    worker: &str,
    claims: &[(Uuid, jiff::Timestamp)],
) -> Vec<(Uuid, jiff::Timestamp)> {
    let ids: Vec<_> = claims.iter().map(|(id, _)| *id).collect();
    let stamps: Vec<_> = claims
        .iter()
        .map(|(_, stamp)| hs_store::to_pg_time(*stamp).unwrap())
        .collect();
    let rows: Vec<(Uuid,time::OffsetDateTime)> = sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT o.operation_id,o.claimed_at FROM {} o JOIN unnest($2::uuid[],$3::timestamptz[]) c(id,stamp) ON o.operation_id=c.id AND o.claimed_at=c.stamp WHERE o.status='processing' AND o.worker_id=$1",s.qualify("async_operations"))))
        .bind(worker).bind(ids).bind(stamps).fetch_all(store.pool()).await.unwrap();
    rows.into_iter()
        .map(|(id, stamp)| (id, hs_store::from_pg_time(stamp).unwrap()))
        .collect()
}

async fn bench_claim_checks(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,task_payload) SELECT 'bank-1','bench_liveness','{{}}' FROM generate_series(1,100)")))
        .execute(store.pool()).await.unwrap();
    let mut claims = store
        .claim_batch(s, "bench-live", &["bench_liveness".into()], 100)
        .await
        .unwrap();
    // Include two stale cases: cancellation and a same-worker timestamp change.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {table} SET status='cancelled' WHERE operation_id=$1"
    )))
    .bind(claims[0].operation_id)
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {table} SET claimed_at=claimed_at+interval '1 second' WHERE operation_id=$1"
    )))
    .bind(claims[1].operation_id)
    .execute(store.pool())
    .await
    .unwrap();
    let previous_claim = claims[1].clone();
    let renewed = store
        .get_operation(s, "bank-1", previous_claim.operation_id)
        .await
        .unwrap()
        .unwrap();
    claims.push(renewed);
    let expected: Vec<_> = claims
        .iter()
        .map(|op| (op.operation_id, op.claimed_at.unwrap()))
        .collect();
    let mut old = Vec::new();
    let mut new = Vec::new();
    for _ in 0..8 {
        let start = Instant::now();
        let mut prior = HashSet::new();
        for op in &claims {
            if store
                .worker_claim_is_live(
                    s,
                    &op.bank_id,
                    &hs_core::WorkerClaim::from_operation(op).unwrap(),
                )
                .await
                .unwrap()
            {
                prior.insert((op.operation_id, op.claimed_at.unwrap()));
            }
        }
        old.push(start.elapsed());
        let start = Instant::now();
        let current: HashSet<_> = baseline_live_claims(store, s, "bench-live", &expected)
            .await
            .into_iter()
            .collect();
        new.push(start.elapsed());
        assert_eq!(current, prior);
        assert_eq!(current.len(), 99);
    }
    report("101 claim checks, 99 live", old, new);
}

#[allow(clippy::too_many_lines)] // Keep both parity-checked parent cases in one fixture.
async fn bench_parent(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("async_operations");
    let parent = Uuid::new_v4().to_string();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,status,result_metadata,error_message,created_at)
        SELECT 'bank-1','retain',CASE WHEN n<=10 THEN 'processing' WHEN n%51=0 THEN 'failed' WHEN n%57=0 THEN 'cancelled' ELSE 'completed' END,
        jsonb_build_object('parent_operation_id',$1::text),CASE WHEN n%51=0 THEN 'failure '||n END,now()+n*interval '1 microsecond' FROM generate_series(1,2000) n")))
        .bind(&parent).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,status,result_metadata)
        SELECT 'bank-1','retain','completed',jsonb_build_object('parent_operation_id',md5((n/10)::text)) FROM generate_series(1,20000) n")))
        .execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
        .execute(store.pool())
        .await
        .unwrap();
    let mut conn = store.pool().acquire().await.unwrap();
    let old_sql = format!(
        "SELECT status,error_message FROM {table} WHERE bank_id=$1 AND result_metadata->>'parent_operation_id'=$2 ORDER BY created_at,operation_id"
    );
    let child_filter = "bank_id=$1 AND result_metadata @> $2::jsonb";
    let aggregate_sql=format!("WITH active AS MATERIALIZED (
        SELECT EXISTS(SELECT 1 FROM {table} WHERE {child_filter} AND status IN ('pending','processing')) AS found
      ), children AS MATERIALIZED (
        SELECT status,error_message,created_at,operation_id FROM {table}
        WHERE {child_filter} AND NOT (SELECT found FROM active)
      ) SELECT count(*),count(*) FILTER(WHERE status='failed'),count(*) FILTER(WHERE status='cancelled'),
        ARRAY(SELECT error_message FROM children WHERE status='failed' AND error_message IS NOT NULL ORDER BY created_at,operation_id LIMIT 3)
        FROM children");
    let parent_key = sqlx::types::Json(json!({"parent_operation_id":parent}));
    for terminal in [false, true] {
        if terminal {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "UPDATE {table} SET status='completed' WHERE {child_filter} AND status='processing'"
            )))
            .bind("bank-1")
            .bind(&parent_key)
            .execute(&mut *conn)
            .await
            .unwrap();
        }
        let mut old = Vec::new();
        let mut new = Vec::new();
        for _ in 0..15 {
            let start = Instant::now();
            let rows: Vec<(String, Option<String>)> =
                sqlx::query_as(sqlx::AssertSqlSafe(old_sql.clone()))
                    .bind("bank-1")
                    .bind(&parent)
                    .fetch_all(&mut *conn)
                    .await
                    .unwrap();
            let active = rows
                .iter()
                .any(|(status, _)| matches!(status.as_str(), "pending" | "processing"));
            let prior = if active {
                None
            } else {
                let failures = rows.iter().filter(|(status, _)| status == "failed").count();
                let cancelled = rows
                    .iter()
                    .filter(|(status, _)| status == "cancelled")
                    .count();
                let messages = rows
                    .iter()
                    .filter(|(status, _)| status == "failed")
                    .filter_map(|(_, message)| message.clone())
                    .take(3)
                    .collect::<Vec<_>>();
                Some((
                    i64::try_from(rows.len()).unwrap(),
                    i64::try_from(failures).unwrap(),
                    i64::try_from(cancelled).unwrap(),
                    messages,
                ))
            };
            old.push(start.elapsed());
            let start = Instant::now();
            let aggregate: (i64, i64, i64, Vec<String>) =
                sqlx::query_as(sqlx::AssertSqlSafe(aggregate_sql.clone()))
                    .bind("bank-1")
                    .bind(&parent_key)
                    .fetch_one(&mut *conn)
                    .await
                    .unwrap();
            let current = (aggregate.0 > 0).then_some(aggregate);
            new.push(start.elapsed());
            assert_eq!(current, prior);
            assert_eq!(terminal, current.is_some());
        }
        report(
            if terminal {
                "terminal parent aggregation, 2000 children"
            } else {
                "active parent check, 2000 children"
            },
            old,
            new,
        );
    }
}

async fn reset_claims(store: &PgStore, s: &Schema<'_>) {
    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET status='pending',worker_id=NULL,claimed_at=NULL WHERE worker_id='bench-claim'",s.qualify("async_operations"))))
        .execute(store.pool()).await.unwrap();
}

// Decode the full prior claim row just as the old production path did.
fn prior_claim(row: &sqlx::postgres::PgRow) -> AsyncOperation {
    let timestamp = |column| hs_store::from_pg_time(row.get(column)).unwrap();
    let optional_timestamp = |column| {
        row.get::<Option<time::OffsetDateTime>, _>(column)
            .map(|at| hs_store::from_pg_time(at).unwrap())
    };
    AsyncOperation {
        operation_id: row.get("operation_id"),
        bank_id: row.get("bank_id"),
        operation_type: row.get("operation_type"),
        status: serde_json::from_value(json!(row.get::<String, _>("status"))).unwrap(),
        created_at: timestamp("created_at"),
        updated_at: timestamp("updated_at"),
        completed_at: optional_timestamp("completed_at"),
        error_message: row.get("error_message"),
        result_metadata: row.get::<sqlx::types::Json<_>, _>("result_metadata").0,
        worker_id: row.get("worker_id"),
        claimed_at: optional_timestamp("claimed_at"),
        retry_count: row.get("retry_count"),
        task_payload: row
            .get::<Option<sqlx::types::Json<_>>, _>("task_payload")
            .map(|value| value.0),
        next_retry_at: optional_timestamp("next_retry_at"),
        serialization_key: row.get("serialization_key"),
    }
}

async fn bench_claim_sql(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,task_payload,status,serialization_key,created_at)
      SELECT 'bank-'||(n%100+1),CASE WHEN n%3=0 THEN 'consolidation' ELSE 'retain' END,'{{}}',
        CASE WHEN n<=100 THEN 'processing' ELSE 'pending' END,
        CASE WHEN n%3=0 AND n%2=0 THEN 'consolidation' WHEN n%3=0 THEN NULL WHEN n%5=0 THEN NULL ELSE 'doc-'||(n%30) END,
        now()-interval '1 day'+n*interval '1 microsecond'
      FROM generate_series(1,6000) n")))
        .execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
        .execute(store.pool())
        .await
        .unwrap();
    let old_sql=format!("WITH ready AS (
      SELECT a.operation_id FROM {table} a WHERE a.status='pending' AND a.task_payload IS NOT NULL
      AND (a.next_retry_at IS NULL OR a.next_retry_at<=now())
      AND (cardinality($2::text[])=0 OR a.operation_type=ANY($2))
      AND ((a.serialization_key IS NULL AND a.operation_type<>'consolidation') OR NOT EXISTS (
        SELECT 1 FROM {table} p WHERE p.bank_id=a.bank_id AND
        coalesce(p.serialization_key,CASE WHEN p.operation_type='consolidation' THEN 'consolidation' END)=
        coalesce(a.serialization_key,CASE WHEN a.operation_type='consolidation' THEN 'consolidation' END)
        AND (p.status='processing' OR (p.status='pending' AND p.task_payload IS NOT NULL AND (p.created_at,p.operation_id)<(a.created_at,a.operation_id)))))
      ORDER BY CASE WHEN a.operation_type='consolidation' AND $4::jsonb<>'{{}}'::jsonb THEN
       coalesce((SELECT max(p.value::bigint) FROM jsonb_each_text($4::jsonb) p WHERE p.key<>'*' AND a.bank_id LIKE replace(p.key,'*','%')),($4::jsonb->>'*')::bigint,1) ELSE 1 END DESC,a.created_at,a.operation_id
      LIMIT $3 FOR UPDATE OF a SKIP LOCKED), claimed AS (
      UPDATE {table} a SET status='processing',worker_id=$1,claimed_at=clock_timestamp(),updated_at=clock_timestamp() FROM ready WHERE a.operation_id=ready.operation_id RETURNING a.*)
      SELECT * FROM claimed ORDER BY created_at,operation_id");
    let types = vec!["retain".to_string(), "consolidation".to_string()];
    for priority in [
        BTreeMap::new(),
        BTreeMap::from([("bank-9*".to_owned(), 3), ("*".to_owned(), 1)]),
    ] {
        let mut old = Vec::new();
        let mut new = Vec::new();
        for round in 0..12 {
            let mut expected = None;
            for prior in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                let rows = if prior {
                    let rows = sqlx::query(sqlx::AssertSqlSafe(old_sql.clone()))
                        .bind("bench-claim")
                        .bind(&types)
                        .bind(20_i64)
                        .bind(sqlx::types::Json(&priority))
                        .fetch_all(store.pool())
                        .await
                        .unwrap();
                    rows.iter().map(prior_claim).collect::<Vec<_>>()
                } else {
                    store
                        .claim_batch_prioritized(
                            s,
                            "bench-claim",
                            &types.iter().map(String::as_str).collect::<Vec<_>>(),
                            20,
                            &priority,
                        )
                        .await
                        .unwrap()
                };
                let elapsed = start.elapsed();
                if round >= 2 {
                    if prior {
                        old.push(elapsed);
                    } else {
                        new.push(elapsed);
                    }
                }
                let ids = rows
                    .into_iter()
                    .map(|row| row.operation_id)
                    .collect::<Vec<_>>();
                assert_eq!(ids.len(), 20);
                if let Some(expected) = &expected {
                    assert_eq!(&ids, expected);
                } else {
                    expected = Some(ids);
                }
                reset_claims(store, s).await;
            }
        }
        report(
            if priority.is_empty() {
                "FIFO claim 20, 6000 queue rows"
            } else {
                "priority claim 20, 6000 queue rows"
            },
            old,
            new,
        );
    }
}

async fn baseline_vector_sweep(store: &PgStore, s: &Schema<'_>) {
    let banks = s.qualify("banks");
    let units = s.qualify("memory_units");
    let operations = s.qualify("async_operations");
    let names: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT bank_id FROM {banks} ORDER BY bank_id"
    )))
    .fetch_all(store.pool())
    .await
    .unwrap();
    for bank in names {
        store.with_bank_commit(s,&bank,async |tx|{
            // Previous eligibility query used one bank-scoped transaction for every bank.
            let eligible:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("WITH target AS MATERIALIZED (
                SELECT internal_id FROM {banks} WHERE bank_id=$2
                 AND (SELECT atttypmod FROM pg_catalog.pg_attribute WHERE attrelid=$1::regclass AND attname='embedding' AND NOT attisdropped) BETWEEN 1 AND 2000
                 AND NOT EXISTS(SELECT 1 FROM {operations} WHERE bank_id=$2 AND operation_type='vector_index_maintenance' AND status IN ('pending','processing')))
                SELECT EXISTS(SELECT 1 FROM target CROSS JOIN unnest(ARRAY['world','experience','observation'],ARRAY['idx_mu_emb_worl_','idx_mu_emb_expr_','idx_mu_emb_obsv_']) request(fact_type,prefix)
                LEFT JOIN pg_catalog.pg_index i ON i.indrelid=$1::regclass AND i.indexrelid=to_regclass(format('%I.%I',$3::text,request.prefix||left(replace(target.internal_id::text,'-',''),16)))
                WHERE CASE WHEN i.indisvalid IS TRUE THEN false ELSE
                  (SELECT count(*) FROM (SELECT 1 FROM {units} WHERE bank_id=$2 AND fact_type=request.fact_type AND embedding IS NOT NULL LIMIT 10) eligible)>=10 END LIMIT 1)")))
                .bind(&units).bind(&bank).bind(s.as_str()).fetch_one(&mut **tx).await.map_err(|e|hs_core::Error::Db(Box::new(e)))?;
            if eligible {
                let id=Uuid::new_v4();
                PgStore::insert_operation_in(tx,s,&bank,&NewOperation{id,operation_type:"vector_index_maintenance".into(),serialization_key:Some("vector_index_maintenance".into()),payload:json!({"type":"vector_index_maintenance","bank_id":bank,"operation_id":id})}).await?;
            }
            Ok(())
        }).await.unwrap();
    }
}

async fn bench_vector(store: &PgStore, s: &Schema<'_>) {
    let units = s.qualify("memory_units");
    let operations = s.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,embedding) SELECT 'bank-'||b,'fixture','[1,0,0]'::public.vector FROM generate_series(1,400) b CROSS JOIN LATERAL generate_series(1,CASE WHEN b<=8 THEN 12 ELSE 2 END) r")))
        .execute(store.pool()).await.unwrap();
    assert_eq!(store.maintain_vector_indexes(s, "bank-1").await.unwrap(), 1);
    let sentinel = Uuid::new_v4();
    store
        .insert_operation(
            s,
            "bank-2",
            &NewOperation {
                id: sentinel,
                operation_type: "vector_index_maintenance".into(),
                payload: json!({"type":"vector_index_maintenance"}),
                serialization_key: Some("vector_index_maintenance".into()),
            },
        )
        .await
        .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {units}")))
        .execute(store.pool())
        .await
        .unwrap();
    let result_sql = format!(
        "SELECT bank_id FROM {operations} WHERE operation_type='vector_index_maintenance' AND operation_id<>$1 ORDER BY bank_id"
    );
    let clear_sql = format!(
        "DELETE FROM {operations} WHERE operation_type='vector_index_maintenance' AND operation_id<>$1"
    );
    let mut old = Vec::new();
    let mut new = Vec::new();
    for _ in 0..4 {
        let start = Instant::now();
        baseline_vector_sweep(store, s).await;
        old.push(start.elapsed());
        let prior: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(result_sql.clone()))
            .bind(sentinel)
            .fetch_all(store.pool())
            .await
            .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(clear_sql.clone()))
            .bind(sentinel)
            .execute(store.pool())
            .await
            .unwrap();
        let start = Instant::now();
        store.reconcile_vector_maintenance(s).await.unwrap();
        new.push(start.elapsed());
        let current: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(result_sql.clone()))
            .bind(sentinel)
            .fetch_all(store.pool())
            .await
            .unwrap();
        assert_eq!(current, prior);
        assert_eq!(
            current.into_iter().collect::<BTreeSet<_>>(),
            (3..=8).map(|i| format!("bank-{i}")).collect()
        );
        sqlx::query(sqlx::AssertSqlSafe(clear_sql.clone()))
            .bind(sentinel)
            .execute(store.pool())
            .await
            .unwrap();
    }
    report("vector reconciliation, 400 banks, 6 candidates", old, new);
}

#[tokio::test]
#[ignore = "paired release-mode Doc 10 benchmark; requires disposable PostgreSQL 18"]
async fn benchmark_doc10_worker_operations() {
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    bench_claim_checks(&store, &s).await;
    bench_parent(&store, &s).await;
    bench_claim_sql(&store, &s).await;
    bench_vector(&store, &s).await;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(&name)
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

async fn bench_invalid_claims(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,task_payload) SELECT 'bank-1','bench_monitor','{{}}' FROM generate_series(1,1000)")))
        .execute(store.pool()).await.unwrap();
    let claims = store
        .claim_batch(s, "bench-monitor", &["bench_monitor".into()], 1000)
        .await
        .unwrap();
    let expected: Vec<_> = claims
        .iter()
        .map(|op| hs_core::WorkerClaim::from_operation(op).unwrap().stamp())
        .collect();
    let legacy: Vec<_> = expected
        .iter()
        .map(|stamp| (stamp.operation_id, stamp.claimed_at))
        .collect();
    for count in [0, 5, 1000] {
        let ids: Vec<_> = expected
            .iter()
            .take(count)
            .map(|stamp| stamp.operation_id)
            .collect();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {table} SET status='cancelled' WHERE operation_id=ANY($1)"
        )))
        .bind(ids)
        .execute(store.pool())
        .await
        .unwrap();
        let mut old = Vec::new();
        let mut new = Vec::new();
        for round in 0..22 {
            let mut prior = None;
            let mut current = None;
            for baseline in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                if baseline {
                    let live: HashSet<_> = baseline_live_claims(store, s, "bench-monitor", &legacy)
                        .await
                        .into_iter()
                        .collect();
                    prior = Some(
                        expected
                            .iter()
                            .filter(|stamp| !live.contains(&(stamp.operation_id, stamp.claimed_at)))
                            .copied()
                            .collect::<HashSet<_>>(),
                    );
                    if round >= 2 {
                        old.push(start.elapsed());
                    }
                } else {
                    current = Some(
                        store
                            .invalid_claims(s, "bench-monitor", &expected)
                            .await
                            .unwrap()
                            .into_iter()
                            .collect::<HashSet<_>>(),
                    );
                    if round >= 2 {
                        new.push(start.elapsed());
                    }
                }
            }
            assert_eq!(prior, current);
            assert_eq!(current.unwrap().len(), count);
        }
        report(&format!("1000 monitor stamps, {count} invalid"), old, new);
    }
}

async fn bench_enqueue_notify(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("async_operations");
    let prior_sql = format!("WITH base AS MATERIALIZED (SELECT greatest(clock_timestamp(),(SELECT max(created_at) FROM {table} WHERE bank_id=$1)) AS at)
        INSERT INTO {table}(operation_id,bank_id,operation_type,task_payload,serialization_key,created_at,updated_at,result_metadata)
        SELECT id,$1,kind,payload,key,base.at + position * interval '1 microsecond',base.at + position * interval '1 microsecond','{{}}'::jsonb
        FROM unnest($2::uuid[],$3::text[],$4::jsonb[],$5::text[]) WITH ORDINALITY AS input(id,kind,payload,key,position) CROSS JOIN base");
    for count in [1, 64] {
        let tasks: Vec<_> = (0..count)
            .map(|_| NewOperation {
                id: Uuid::new_v4(),
                operation_type: "bench_insert".into(),
                payload: json!({"type":"bench_insert","data":"x".repeat(512)}),
                serialization_key: None,
            })
            .collect();
        let ids: Vec<_> = tasks.iter().map(|task| task.id).collect();
        let types: Vec<_> = tasks
            .iter()
            .map(|task| task.operation_type.as_str())
            .collect();
        let payloads: Vec<_> = tasks
            .iter()
            .map(|task| sqlx::types::Json(&task.payload))
            .collect();
        let keys: Vec<Option<&str>> = vec![None; count];
        let mut old = Vec::new();
        let mut new = Vec::new();
        for round in 0..24 {
            for baseline in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                store
                    .with_bank_commit(s, "bank-2", async |tx| {
                        if baseline {
                            sqlx::query(sqlx::AssertSqlSafe(prior_sql.clone()))
                                .bind("bank-2")
                                .bind(&ids)
                                .bind(&types)
                                .bind(&payloads)
                                .bind(&keys)
                                .execute(&mut **tx)
                                .await
                                .unwrap();
                            sqlx::query("SELECT pg_notify('hs_work',$1)")
                                .bind(s.as_str())
                                .execute(&mut **tx)
                                .await
                                .unwrap();
                        } else {
                            assert_eq!(
                                PgStore::insert_operations_in(tx, s, "bank-2", &tasks)
                                    .await
                                    .unwrap(),
                                ids
                            );
                        }
                        Ok(())
                    })
                    .await
                    .unwrap();
                if round >= 2 {
                    if baseline {
                        old.push(start.elapsed());
                    } else {
                        new.push(start.elapsed());
                    }
                }
                let actual:Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT operation_id FROM {table} WHERE operation_id=ANY($1) ORDER BY created_at,operation_id")))
                    .bind(&ids).fetch_all(store.pool()).await.unwrap();
                assert_eq!(actual, ids);
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "DELETE FROM {table} WHERE operation_id=ANY($1)"
                )))
                .bind(&ids)
                .execute(store.pool())
                .await
                .unwrap();
            }
        }
        report(&format!("enqueue and notify, {count} operations"), old, new);
    }
}

// Current aggregate query, paired with an UPDATE using its summary in SQL.
async fn bench_parent_update(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("async_operations");
    let parent = Uuid::new_v4();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(operation_id,bank_id,operation_type,status) VALUES($1,'bank-3','batch_retain','pending')")))
        .bind(parent).execute(store.pool()).await.unwrap();
    let key = sqlx::types::Json(json!({"parent_operation_id":parent}));
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,status,result_metadata,error_message,created_at)
        SELECT 'bank-3','retain',CASE WHEN n%51=0 THEN 'failed' ELSE 'completed' END,$1,CASE WHEN n%51=0 THEN 'failure '||n END,now()+n*interval '1 microsecond' FROM generate_series(1,2000) n")))
        .bind(&key).execute(store.pool()).await.unwrap();
    let summary=format!("WITH active AS MATERIALIZED (SELECT EXISTS(SELECT 1 FROM {table} WHERE bank_id=$1 AND result_metadata @> $2::jsonb AND status IN ('pending','processing')) AS found),
        children AS MATERIALIZED (SELECT status,error_message,created_at,operation_id FROM {table} WHERE bank_id=$1 AND result_metadata @> $2::jsonb AND NOT (SELECT found FROM active))
        SELECT count(*) AS total,count(*) FILTER (WHERE status='failed') AS failures,count(*) FILTER (WHERE status='cancelled') AS cancelled,
        ARRAY(SELECT error_message FROM children WHERE status='failed' AND error_message IS NOT NULL ORDER BY created_at,operation_id LIMIT 3) AS messages FROM children");
    let candidate=format!("WITH summary AS ({summary})
        UPDATE {table} p SET status=CASE WHEN summary.failures>0 THEN 'failed' WHEN summary.cancelled>0 THEN 'cancelled' ELSE 'completed' END,
        error_message=CASE WHEN summary.failures>0 THEN summary.failures || ' sub-batch(es) failed' ||
        CASE WHEN coalesce(array_to_string(summary.messages,'; '),'')='' THEN '' ELSE ': ' || array_to_string(summary.messages,'; ') END END,
        completed_at=clock_timestamp(),updated_at=clock_timestamp()
        FROM summary WHERE p.bank_id=$1 AND p.operation_id=$3 AND p.status IN ('pending','processing') AND summary.total>0");
    let mut old = Vec::new();
    let mut new = Vec::new();
    for round in 0..22 {
        for baseline in [round % 2 == 0, round % 2 != 0] {
            let mut conn = store.pool().acquire().await.unwrap();
            let start = Instant::now();
            if baseline {
                let (total, failed, cancelled, messages): (i64, i64, i64, Vec<String>) =
                    sqlx::query_as(sqlx::AssertSqlSafe(summary.clone()))
                        .bind("bank-3")
                        .bind(&key)
                        .fetch_one(&mut *conn)
                        .await
                        .unwrap();
                if total > 0 {
                    let (status, error) = if failed > 0 {
                        (
                            "failed",
                            Some(format!(
                                "{failed} sub-batch(es) failed: {}",
                                messages.join("; ")
                            )),
                        )
                    } else if cancelled > 0 {
                        ("cancelled", None)
                    } else {
                        ("completed", None)
                    };
                    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status=$2,error_message=$3,completed_at=clock_timestamp(),updated_at=clock_timestamp() WHERE operation_id=$1")))
                        .bind(parent).bind(status).bind(error).execute(&mut *conn).await.unwrap();
                }
            } else {
                sqlx::query(sqlx::AssertSqlSafe(candidate.clone()))
                    .bind("bank-3")
                    .bind(&key)
                    .bind(parent)
                    .execute(&mut *conn)
                    .await
                    .unwrap();
            }
            if round >= 2 {
                if baseline {
                    old.push(start.elapsed());
                } else {
                    new.push(start.elapsed());
                }
            }
            let row: (String, Option<String>) = sqlx::query_as(sqlx::AssertSqlSafe(format!(
                "SELECT status,error_message FROM {table} WHERE operation_id=$1"
            )))
            .bind(parent)
            .fetch_one(&mut *conn)
            .await
            .unwrap();
            assert_eq!(
                row,
                (
                    "failed".into(),
                    Some("39 sub-batch(es) failed: failure 51; failure 102; failure 153".into())
                )
            );
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status='pending',error_message=NULL,completed_at=NULL WHERE operation_id=$1"))).bind(parent).execute(&mut *conn).await.unwrap();
        }
    }
    report(
        "terminal parent aggregation and update, 2000 children",
        old,
        new,
    );
}

#[tokio::test]
#[ignore = "paired release-mode Doc 10 second-pass benchmark; requires disposable PostgreSQL 18"]
async fn benchmark_doc10_second_pass() {
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    bench_invalid_claims(&store, &s).await;
    bench_enqueue_notify(&store, &s).await;
    bench_parent_update(&store, &s).await;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(&name)
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

#[allow(clippy::too_many_lines)] // Reference implementation kept here to measure the entire graph batch.
async fn baseline_graph_batch(store: &PgStore, s: &Schema<'_>, bank: &str) -> serde_json::Value {
    let graph = s.qualify("graph_maintenance_queue");
    let entities = s.qualify("entity_maintenance_queue");
    let relation = s.qualify("unit_entities");
    let entity_table = s.qualify("entities");
    let pairs = s.qualify("entity_cooccurrences");
    let seeds:Vec<(Uuid,time::OffsetDateTime)>=store.with_bank_commit(s,bank,async |tx| {
        Ok(sqlx::query_as(sqlx::AssertSqlSafe(format!("WITH selected AS (SELECT unit_id FROM {graph} WHERE bank_id=$1 ORDER BY enqueued_at,unit_id LIMIT 128 FOR UPDATE), stamp AS MATERIALIZED(SELECT clock_timestamp() AS at) UPDATE {graph} q SET claimed_at=stamp.at FROM selected,stamp WHERE q.bank_id=$1 AND q.unit_id=selected.unit_id RETURNING q.unit_id,q.claimed_at")))
            .bind(bank).fetch_all(&mut **tx).await.unwrap())
    }).await.unwrap();
    let ids: Vec<_> = seeds.iter().map(|(id, _)| *id).collect();
    let links = store
        .retain_semantic_links_by_id(s, bank, &ids, &[], 0.7, true)
        .await
        .unwrap();
    store.with_bank_commit(s,bank,async |tx| {
        let active:Vec<Uuid>=if ids.is_empty(){Vec::new()}else{
            sqlx::query_scalar(sqlx::AssertSqlSafe(format!("DELETE FROM {graph} WHERE bank_id=$1 AND unit_id=ANY($2) AND claimed_at=$3 RETURNING unit_id")))
                .bind(bank).bind(&ids).bind(seeds.first().map(|(_,stamp)| *stamp)).fetch_all(&mut **tx).await.unwrap()
        };
        let processed=active.len();
        let active:HashSet<_>=active.into_iter().collect();
        let links:Vec<_>=links.into_iter().filter(|link|active.contains(&link.from_unit_id)).collect();
        PgStore::insert_retain_links_in(tx,s,bank,&links).await.unwrap();
        let candidates:Vec<Uuid>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT entity_id FROM {entities} WHERE bank_id=$1 ORDER BY enqueued_at,entity_id LIMIT 128 FOR UPDATE")))
            .bind(bank).fetch_all(&mut **tx).await.unwrap();
        let (stale,orphan)=if candidates.is_empty(){(0,0)}else{
            let stale=sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {pairs} p WHERE (p.entity_id_1=ANY($1) OR p.entity_id_2=ANY($1)) AND NOT EXISTS(SELECT 1 FROM {relation} a JOIN {relation} b USING(unit_id) WHERE a.entity_id=p.entity_id_1 AND b.entity_id=p.entity_id_2)")))
                .bind(&candidates).execute(&mut **tx).await.unwrap().rows_affected();
            let orphan=sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {entity_table} e WHERE e.bank_id=$1 AND e.id=ANY($2) AND NOT EXISTS(SELECT 1 FROM {relation} r WHERE r.entity_id=e.id)")))
                .bind(bank).bind(&candidates).execute(&mut **tx).await.unwrap().rows_affected();
            sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {entities} WHERE bank_id=$1 AND entity_id=ANY($2)"))).bind(bank).bind(&candidates).execute(&mut **tx).await.unwrap();
            (stale,orphan)
        };
        let more:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {graph} WHERE bank_id=$1) OR EXISTS(SELECT 1 FROM {entities} WHERE bank_id=$1)")))
            .bind(bank).fetch_one(&mut **tx).await.unwrap();
        Ok(json!({"relink_units_processed":processed,"relink_links_added":links.len(),"entities_examined":candidates.len(),"orphan_entities_pruned":orphan,"stale_cooccurrences_pruned":stale,"queues_drained":!more}))
    }).await.unwrap()
}

async fn bench_graph_batch(store: &PgStore, s: &Schema<'_>) {
    let graph = s.qualify("graph_maintenance_queue");
    let entity_queue = s.qualify("entity_maintenance_queue");
    let entities = s.qualify("entities");
    let units = s.qualify("memory_units");
    let links = s.qualify("memory_links");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,embedding) SELECT 'bank-4','fixture',ARRAY[1::real,n::real/1000,0::real]::public.vector FROM generate_series(1,400) n"))).execute(store.pool()).await.unwrap();
    let seeds: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT id FROM {units} WHERE bank_id='bank-4' ORDER BY id LIMIT 24"
    )))
    .fetch_all(store.pool())
    .await
    .unwrap();
    for entity_only in [true, false] {
        let mut old = Vec::new();
        let mut new = Vec::new();
        for round in 0..16 {
            let mut expected = None;
            for baseline in [round % 2 == 0, round % 2 != 0] {
                if entity_only {
                    sqlx::query(sqlx::AssertSqlSafe(format!("WITH inserted AS (INSERT INTO {entities}(bank_id,canonical_name) SELECT 'bank-4','entity '||n FROM generate_series(1,32)n RETURNING id) INSERT INTO {entity_queue}(bank_id,entity_id) SELECT 'bank-4',id FROM inserted"))).execute(store.pool()).await.unwrap();
                } else {
                    sqlx::query(sqlx::AssertSqlSafe(format!(
                        "INSERT INTO {graph}(bank_id,unit_id) SELECT 'bank-4',unnest($1::uuid[])"
                    )))
                    .bind(&seeds)
                    .execute(store.pool())
                    .await
                    .unwrap();
                }
                let start = Instant::now();
                let result = if baseline {
                    baseline_graph_batch(store, s, "bank-4").await
                } else {
                    serde_json::to_value(
                        store
                            .graph_maintenance_batch(s, "bank-4", None, 0.7)
                            .await
                            .unwrap(),
                    )
                    .unwrap()
                };
                if round >= 2 {
                    if baseline {
                        old.push(start.elapsed());
                    } else {
                        new.push(start.elapsed());
                    }
                }
                let actual_links:Vec<(Uuid,Uuid)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT from_unit_id,to_unit_id FROM {links} WHERE bank_id='bank-4' ORDER BY from_unit_id,to_unit_id"))).fetch_all(store.pool()).await.unwrap();
                let actual = (result, actual_links);
                if let Some(prior) = expected.take() {
                    assert_eq!(actual, prior);
                } else {
                    expected = Some(actual);
                }
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "DELETE FROM {links} WHERE bank_id='bank-4'"
                )))
                .execute(store.pool())
                .await
                .unwrap();
            }
        }
        report(
            if entity_only {
                "graph maintenance, 32 orphan entities"
            } else {
                "graph maintenance, 24 world seeds"
            },
            old,
            new,
        );
    }
}

// Measure the batch reservation SQL against the same sequential pool claims. The
// production FIFO and priority claim query is authoritative for the comparison.
async fn bench_reserved_pools(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("async_operations");
    let types = vec!["retain".to_string(), "consolidation".to_string()];
    let ready=format!("a.status='pending' AND a.task_payload IS NOT NULL AND (a.next_retry_at IS NULL OR a.next_retry_at<=now())
        AND ((a.serialization_key IS NULL AND a.operation_type<>'consolidation') OR NOT EXISTS(
        SELECT 1 FROM {table} p WHERE p.bank_id=a.bank_id AND coalesce(p.serialization_key,CASE WHEN p.operation_type='consolidation' THEN 'consolidation' END)=coalesce(a.serialization_key,CASE WHEN a.operation_type='consolidation' THEN 'consolidation' END)
        AND (p.status='processing' OR (p.status='pending' AND p.task_payload IS NOT NULL AND (p.created_at,p.operation_id)<(a.created_at,a.operation_id)))))");
    let candidate=format!("WITH pools AS MATERIALIZED (
        SELECT pool,types,quota FROM jsonb_to_recordset($3::jsonb) AS p(pool integer,types text[],quota bigint)),
        reserved AS MATERIALIZED (
            SELECT p.pool,hit.operation_id FROM pools p CROSS JOIN LATERAL(
                SELECT a.operation_id FROM {table} a WHERE a.operation_type=ANY(p.types) AND {ready}
                ORDER BY a.created_at,a.operation_id LIMIT p.quota FOR UPDATE OF a SKIP LOCKED
            ) hit
        ),
        shared AS MATERIALIZED(SELECT a.operation_id FROM {table} a WHERE a.operation_type=ANY($2) AND {ready} AND NOT EXISTS(SELECT 1 FROM reserved WHERE operation_id=a.operation_id)
            ORDER BY a.created_at,a.operation_id LIMIT LEAST($4::bigint,$5::bigint-(SELECT count(*) FROM reserved)) FOR UPDATE OF a SKIP LOCKED),
        selected AS (SELECT * FROM reserved UNION ALL SELECT 2,operation_id FROM shared),
        claimed AS (UPDATE {table} a SET status='processing',worker_id=$1,claimed_at=clock_timestamp(),updated_at=clock_timestamp() FROM selected WHERE a.operation_id=selected.operation_id RETURNING a.*,selected.pool)
        SELECT * FROM claimed ORDER BY pool,created_at,operation_id");
    let reservations = sqlx::types::Json(json!([
        {"pool":0,"types":["consolidation"],"quota":4},
        {"pool":1,"types":["retain"],"quota":4}
    ]));
    let mut old = Vec::new();
    let mut new = Vec::new();
    for round in 0..18 {
        let mut expected = None;
        for baseline in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            let actual: Vec<Uuid> = if baseline {
                let mut result = Vec::new();
                for (pool, limit) in [(&types[1..], 4), (&types[..1], 4), (&types[..], 12)] {
                    result.extend(
                        store
                            .claim_batch(s, "bench-claim", pool, limit)
                            .await
                            .unwrap()
                            .into_iter()
                            .map(|op| op.operation_id),
                    );
                }
                result
            } else {
                sqlx::query(sqlx::AssertSqlSafe(candidate.clone()))
                    .bind("bench-claim")
                    .bind(&types)
                    .bind(&reservations)
                    .bind(12_i64)
                    .bind(20_i64)
                    .fetch_all(store.pool())
                    .await
                    .unwrap()
                    .iter()
                    .map(prior_claim)
                    .map(|op| op.operation_id)
                    .collect()
            };
            if round >= 2 {
                if baseline {
                    old.push(start.elapsed());
                } else {
                    new.push(start.elapsed());
                }
            }
            if let Some(prior) = expected.take() {
                assert_eq!(actual, prior);
            } else {
                expected = Some(actual);
            }
            reset_claims(store, s).await;
        }
    }
    report("reservation claims, two reserved pools + shared", old, new);
}

#[derive(Default)]
struct IndexRun {
    fifo: Vec<Duration>,
    priority: Vec<Duration>,
    recovery: Vec<Duration>,
    writes: Vec<Duration>,
    ids: [Vec<Uuid>; 2],
    workers: Vec<String>,
    banks: Vec<String>,
}

impl IndexRun {
    fn merge(&mut self, run: Self) {
        if !self.ids[0].is_empty() {
            assert_eq!(self.ids, run.ids);
            assert_eq!(self.workers, run.workers);
            assert_eq!(self.banks, run.banks);
        }
        self.ids = run.ids;
        self.workers = run.workers;
        self.banks = run.banks;
        self.fifo.extend(run.fifo);
        self.priority.extend(run.priority);
        self.recovery.extend(run.recovery);
        self.writes.extend(run.writes);
    }
}

async fn timed_index_queries(store: &PgStore, s: &Schema<'_>) -> IndexRun {
    let table = s.qualify("async_operations");
    let types = vec!["retain".to_string(), "consolidation".to_string()];
    let cutoff = hs_core::time::utc_now();
    let mut run = IndexRun::default();
    let priorities = BTreeMap::from([("bank-9*".to_owned(), 3), ("*".to_owned(), 1)]);
    for round in 0..9 {
        for prioritized in [false, true] {
            let start = Instant::now();
            let rows = if prioritized {
                store
                    .claim_batch_prioritized(
                        s,
                        "bench-claim",
                        &types.iter().map(String::as_str).collect::<Vec<_>>(),
                        20,
                        &priorities,
                    )
                    .await
                    .unwrap()
            } else {
                store
                    .claim_batch(s, "bench-claim", &types, 20)
                    .await
                    .unwrap()
            };
            if round >= 2 {
                if prioritized {
                    run.priority.push(start.elapsed());
                } else {
                    run.fifo.push(start.elapsed());
                }
            }
            run.ids[usize::from(prioritized)] = rows.iter().map(|op| op.operation_id).collect();
            reset_claims(store, s).await;
        }
        let start = Instant::now();
        run.workers = store.stale_worker_ids(s, cutoff).await.unwrap();
        run.banks = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT DISTINCT bank_id FROM {table} WHERE worker_id=$1 AND status='processing' AND result_metadata->>'batch_id' IS NULL ORDER BY bank_id")))
            .bind("hs-rs:bench-1").fetch_all(store.pool()).await.unwrap();
        if round >= 2 {
            run.recovery.push(start.elapsed());
        }
        let mut tx = store.pool().begin().await.unwrap();
        let start = Instant::now();
        let batch:Vec<Uuid>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,task_payload,serialization_key) SELECT 'bank-'||(n%100+1),'retain','{{}}','write-'||n FROM generate_series(1,1000)n RETURNING operation_id"))).fetch_all(&mut *tx).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status='processing',worker_id='hs-rs:bench-write',claimed_at=clock_timestamp() WHERE operation_id=ANY($1)"))).bind(&batch).execute(&mut *tx).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status='completed',completed_at=clock_timestamp() WHERE operation_id=ANY($1)"))).bind(&batch).execute(&mut *tx).await.unwrap();
        if round >= 2 {
            run.writes.push(start.elapsed());
        }
        tx.rollback().await.unwrap();
    }
    run.workers.sort();
    run
}

// Reload identical IDs and data each time to avoid bias from previous UPDATE
// and rollback churn. Reversing the order helps control run-to-run variation.
async fn populate_index_fixture(
    store: &PgStore,
    s: &Schema<'_>,
    effective: bool,
    processing: bool,
) {
    let table = s.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!("TRUNCATE {table}")))
        .execute(store.pool())
        .await
        .unwrap();
    for index in [
        "idx_async_operations_effective_serialization_key",
        "idx_async_operations_worker_id",
    ] {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP INDEX IF EXISTS {}",
            s.qualify(index)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(operation_id,bank_id,operation_type,task_payload,status,serialization_key,created_at,worker_id,claimed_at)
        SELECT md5(n::text)::uuid,'bank-'||(n%100+1),CASE WHEN n%3=0 THEN 'consolidation' ELSE 'retain' END,'{{}}',
        CASE WHEN n<=100 THEN 'processing' WHEN n<=6100 THEN 'pending' ELSE 'completed' END,
        CASE WHEN n%3=0 AND n%2=0 THEN 'consolidation' WHEN n%3=0 THEN NULL WHEN n%5=0 THEN NULL ELSE 'doc-'||(n%30) END,
        '2026-01-01'::timestamptz+n*interval '1 microsecond',CASE WHEN n<=100 OR n>6100 THEN 'hs-rs:bench-'||(n%10) END,CASE WHEN n<=100 OR n>6100 THEN '2026-01-01'::timestamptz END FROM generate_series(1,36100)n"))).execute(store.pool()).await.unwrap();
    if effective {
        sqlx::query(sqlx::AssertSqlSafe(format!("CREATE INDEX idx_async_operations_effective_serialization_key ON {table}(bank_id,(coalesce(serialization_key,CASE WHEN operation_type='consolidation' THEN 'consolidation' END)),created_at,operation_id) WHERE status IN ('pending','processing')"))).execute(store.pool()).await.unwrap();
    }
    let predicate = if processing {
        "worker_id IS NOT NULL AND status='processing'"
    } else {
        "worker_id IS NOT NULL"
    };
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "CREATE INDEX idx_async_operations_worker_id ON {table}(worker_id) WHERE {predicate}"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("VACUUM (ANALYZE) {table}")))
        .execute(store.pool())
        .await
        .unwrap();
}

async fn bench_scheduler_indexes(store: &PgStore, s: &Schema<'_>) {
    let (mut old, mut expression, mut both) = (
        IndexRun::default(),
        IndexRun::default(),
        IndexRun::default(),
    );
    for (effective, processing) in [
        (false, false),
        (true, false),
        (true, true),
        (true, true),
        (true, false),
        (false, false),
    ] {
        populate_index_fixture(store, s, effective, processing).await;
        let run = timed_index_queries(store, s).await;
        match (effective, processing) {
            (false, false) => old.merge(run),
            (true, false) => expression.merge(run),
            (true, true) => both.merge(run),
            _ => unreachable!(),
        }
    }
    assert_eq!(old.ids, expression.ids);
    assert_eq!(expression.ids, both.ids);
    assert_eq!(old.workers, both.workers);
    assert_eq!(old.banks, both.banks);
    report("effective key index, FIFO", old.fifo, expression.fifo);
    report(
        "effective key index, priority",
        old.priority,
        expression.priority,
    );
    report(
        "effective key index write overhead",
        old.writes,
        expression.writes.clone(),
    );
    report(
        "processing index, stale worker and banks",
        expression.recovery,
        both.recovery,
    );
    report(
        "processing index incremental write overhead",
        expression.writes,
        both.writes,
    );

    for effective in [false, true] {
        populate_index_fixture(store, s, effective, effective).await;
        eprintln!("reservation pool comparison with effective index: {effective}");
        bench_reserved_pools(store, s).await;
    }
}

async fn bench_notification_burst(store: &PgStore, s: &Schema<'_>) {
    let names: Vec<_> = (0..16).map(|n| format!("{}_n{n}", s.as_str())).collect();
    for name in &names {
        let target = Schema::new(name).unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "CREATE SCHEMA {}",
            hs_store::quote_ident(name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "CREATE TABLE {} (LIKE {} INCLUDING ALL)",
            target.qualify("async_operations"),
            s.qualify("async_operations")
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
    let mut lease = store
        .try_worker_lease(&format!("bench-notify:{}", s.as_str()))
        .await
        .unwrap()
        .unwrap();
    let mut old = Vec::new();
    let mut new = Vec::new();
    for round in 0..22 {
        for baseline in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            if !baseline {
                lease.check().await.unwrap();
            }
            for name in &names {
                if baseline {
                    lease.check().await.unwrap();
                }
                assert!(
                    !store
                        .schema_has_work(&Schema::new(name).unwrap(), &["retain"])
                        .await
                        .unwrap()
                );
            }
            if round >= 2 {
                if baseline {
                    old.push(start.elapsed());
                } else {
                    new.push(start.elapsed());
                }
            }
        }
    }
    report(
        "16 tenant notification burst, lease checks and work probes",
        old,
        new,
    );
    for name in &names {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            hs_store::quote_ident(name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
}

#[tokio::test]
#[ignore = "paired release-mode Doc 10 graph and scheduler benchmark; requires disposable PostgreSQL 18"]
async fn benchmark_doc10_second_pass_graph_scheduler() {
    let (store, name) = fixture().await;
    let s = Schema::new(&name).unwrap();
    bench_graph_batch(&store, &s).await;
    bench_notification_burst(&store, &s).await;
    bench_scheduler_indexes(&store, &s).await;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(&name)
    )))
    .execute(store.pool())
    .await
    .unwrap();
}
