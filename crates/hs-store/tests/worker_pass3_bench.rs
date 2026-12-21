//! Third-pass Doc 10 release benchmarks; use a disposable PostgreSQL 18 database.
use hs_core::{
    RequestContext,
    config::HindsightConfig,
    types::{JsonObject, OperationStatus},
};
use hs_store::{BankDefaults, NewOperation, OperationView, Page, PgStore, RetentionTable, Schema};
use serde_json::json;
use sqlx::{Row, types::Json};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};
use uuid::Uuid;

fn report(label: &str, mut old: Vec<Duration>, mut new: Vec<Duration>) {
    old.sort_unstable();
    new.sort_unstable();
    eprintln!(
        "{label}: baseline {:?}, candidate {:?}",
        old[old.len() / 2],
        new[new.len() / 2]
    );
}

async fn fixture() -> (PgStore, String, Vec<String>) {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let public_helpers: bool = sqlx::query_scalar("SELECT to_regprocedure('public.schemas_with_expired_operations(integer)') IS NOT NULL OR to_regprocedure('public.schemas_with_expired_rows(text,text,integer)') IS NOT NULL").fetch_one(store.pool()).await.unwrap();
    assert!(
        !public_helpers,
        "Use a fresh disposable database to measure both discovery layouts"
    );
    let base = format!("hs_p3_{}", Uuid::new_v4().simple());
    let s = Schema::new(&base).unwrap();
    store.migrate(&s).await.unwrap();
    store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let names: Vec<_> = (0..12).map(|i| format!("{base}_{i}")).collect();
    for name in &names {
        let tenant = Schema::new(name).unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "CREATE SCHEMA {}",
            hs_store::quote_ident(name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
        for table in ["async_operations", "audit_log", "llm_requests"] {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "CREATE TABLE {} (LIKE {} INCLUDING ALL)",
                tenant.qualify(table),
                s.qualify(table)
            )))
            .execute(store.pool())
            .await
            .unwrap();
        }
    }
    (store, base, names)
}

async fn bench_slot_probes(store: &PgStore, names: &[String]) {
    for (i, name) in names.iter().enumerate() {
        let table = Schema::new(name).unwrap().qualify("async_operations");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,task_payload) SELECT 'bank','retain','{{}}' FROM generate_series(1,20)"))).execute(store.pool()).await.unwrap();
        if i == names.len() - 1 {
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,task_payload) VALUES('bank','consolidation','{{}}')"))).execute(store.pool()).await.unwrap();
        }
    }
    let mut old = Vec::new();
    let mut new = Vec::new();
    for round in 0..18 {
        let mut prior = None;
        for baseline in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            let mut ready = Vec::new();
            let mut claimed = Vec::new();
            let probe_types: &[&str] = if baseline {
                &["retain", "consolidation"]
            } else {
                &["consolidation"]
            };
            for name in names {
                let s = Schema::new(name).unwrap();
                if store.schema_has_work(&s, probe_types).await.unwrap() {
                    ready.push(name);
                    claimed.extend(
                        store
                            .claim_batch_prioritized(
                                &s,
                                "bench-probe",
                                &["consolidation"],
                                1,
                                &BTreeMap::default(),
                            )
                            .await
                            .unwrap()
                            .into_iter()
                            .map(|op| op.operation_id),
                    );
                }
            }
            for name in ready {
                claimed.extend(
                    store
                        .claim_batch_prioritized(
                            &Schema::new(name).unwrap(),
                            "bench-probe",
                            &["consolidation"],
                            2,
                            &BTreeMap::default(),
                        )
                        .await
                        .unwrap()
                        .into_iter()
                        .map(|op| op.operation_id),
                );
            }
            if round >= 2 {
                if baseline {
                    old.push(start.elapsed());
                } else {
                    new.push(start.elapsed());
                }
            }
            assert_eq!(claimed.len(), 1);
            if let Some(expected) = prior.take() {
                assert_eq!(claimed, expected);
            } else {
                prior = Some(claimed);
            }
            let table = Schema::new(names.last().unwrap())
                .unwrap()
                .qualify("async_operations");
            sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status='pending',worker_id=NULL,claimed_at=NULL WHERE worker_id='bench-probe'"))).execute(store.pool()).await.unwrap();
        }
    }
    report("12 tenants, only consolidation reservation free", old, new);
}

async fn reset_reaper(store: &PgStore, names: &[String]) {
    for name in names {
        let table = Schema::new(name).unwrap().qualify("async_operations");
        sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET status='processing',worker_id=result_metadata->>'bench_worker',claimed_at=now()-interval '3 days',retry_count=(result_metadata->>'bench_retries')::integer,error_message=NULL,completed_at=NULL WHERE operation_type='bench_recovery'"))).execute(store.pool()).await.unwrap();
    }
}

async fn reaper_state(
    store: &PgStore,
    names: &[String],
) -> Vec<(Uuid, String, Option<String>, i32)> {
    let mut rows = Vec::new();
    for name in names {
        let table = Schema::new(name).unwrap().qualify("async_operations");
        let entries:Vec<_>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT operation_id,status,worker_id,retry_count FROM {table} WHERE operation_type='bench_recovery' ORDER BY operation_id"))).fetch_all(store.pool()).await.unwrap();
        rows.extend(entries);
    }
    rows
}

async fn bench_reaper(store: &PgStore, names: &[String]) {
    for name in names {
        let table = Schema::new(name).unwrap().qualify("async_operations");
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,task_payload,status,worker_id,claimed_at,retry_count,result_metadata) SELECT 'bank','bench_recovery','{{}}','processing','hs-rs:p3-'||(n%2),now()-interval '3 days',CASE WHEN n=4 THEN 3 ELSE 0 END,jsonb_build_object('bench_worker','hs-rs:p3-'||(n%2),'bench_retries',CASE WHEN n=4 THEN 3 ELSE 0 END)||CASE WHEN n=5 THEN '{{\"batch_id\":\"legacy\"}}'::jsonb ELSE '{{}}'::jsonb END FROM generate_series(1,5)n"))).execute(store.pool()).await.unwrap();
    }
    let cutoff = jiff::Timestamp::now()
        .checked_sub(Duration::from_hours(24))
        .unwrap();
    let ctx = RequestContext::default();
    for active in [false, true] {
        let _lease = if active {
            store.try_worker_identity_lease("hs-rs:p3-1").await.unwrap()
        } else {
            None
        };
        let mut old = Vec::new();
        let mut new = Vec::new();
        for round in 0..13 {
            let mut prior = None;
            for baseline in [round % 2 == 0, round % 2 != 0] {
                reset_reaper(store, names).await;
                let start = Instant::now();
                let count = if baseline {
                    let mut count = 0;
                    for name in names {
                        let s = Schema::new(name).unwrap();
                        for worker in store.stale_worker_ids(&s, cutoff).await.unwrap() {
                            if let Some(_owned) =
                                store.try_worker_identity_lease(&worker).await.unwrap()
                            {
                                count += store
                                    .reclaim_worker_claims(&s, &worker, Some(3), Some(cutoff))
                                    .await
                                    .unwrap();
                            }
                        }
                    }
                    count
                } else {
                    store
                        .reclaim_stale_workers(names, cutoff, 3, &ctx)
                        .await
                        .unwrap()
                };
                if round >= 2 {
                    if baseline {
                        old.push(start.elapsed());
                    } else {
                        new.push(start.elapsed());
                    }
                }
                assert_eq!(count, if active { 24 } else { 48 });
                let state = reaper_state(store, names).await;
                if let Some(expected) = prior.take() {
                    assert_eq!(state, expected);
                } else {
                    prior = Some(state);
                }
            }
        }
        report(
            if active {
                "12 schemas, two worker IDs, one active lease"
            } else {
                "12 schemas, two abandoned worker IDs"
            },
            old,
            new,
        );
    }
}

async fn bench_retention(store: &PgStore, names: &[String]) {
    for (i, name) in names.iter().enumerate() {
        let s = Schema::new(name).unwrap();
        if i % 3 == 0 {
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,operation_type,status,updated_at) VALUES('bank','expired','completed',now()-interval '60 days')",s.qualify("async_operations")))).execute(store.pool()).await.unwrap();
        }
        if i % 3 == 1 {
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(action,transport,started_at) VALUES('fixture','internal',now()-interval '60 days')",s.qualify("audit_log")))).execute(store.pool()).await.unwrap();
        }
        if i % 3 == 2 {
            sqlx::query(sqlx::AssertSqlSafe(format!(
                "INSERT INTO {}(status,started_at) VALUES('fixture',now()-interval '60 days')",
                s.qualify("llm_requests")
            )))
            .execute(store.pool())
            .await
            .unwrap();
        }
    }
    let policies = [
        (RetentionTable::Operations, 30),
        (RetentionTable::AuditLog, 30),
        (RetentionTable::LlmRequests, 30),
    ];
    assert_eq!(
        store
            .retention_candidates(&[(RetentionTable::Operations, 0)])
            .await
            .unwrap(),
        [] as [(RetentionTable, i32, Vec<String>); 0]
    );
    for public in [false, true] {
        if public {
            store
                .migrate(&Schema::new("public").unwrap())
                .await
                .unwrap();
        }
        let mut old = Vec::new();
        let mut new = Vec::new();
        for round in 0..22 {
            let mut expected = None;
            for baseline in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                let mut groups = if baseline {
                    let mut result = Vec::new();
                    for (table, days) in policies {
                        result.push((
                            table,
                            days,
                            store.schemas_with_expired_rows(table, days).await.unwrap(),
                        ));
                    }
                    result
                } else {
                    store.retention_candidates(&policies).await.unwrap()
                };
                if round >= 2 {
                    if baseline {
                        old.push(start.elapsed());
                    } else {
                        new.push(start.elapsed());
                    }
                }
                for (_, _, names) in &mut groups {
                    names.sort_unstable();
                }
                if let Some(prior) = expected.take() {
                    assert_eq!(groups, prior);
                } else {
                    expected = Some(groups);
                }
            }
        }
        report(
            if public {
                "retention discovery with public helpers"
            } else {
                "retention discovery, tenant-only fallback"
            },
            old,
            new,
        );
    }
}

fn decode_prior(row: &sqlx::postgres::PgRow, expose: bool) -> OperationView {
    let time = |column| hs_store::from_pg_time(row.get(column)).unwrap();
    let optional = |column| {
        row.get::<Option<time::OffsetDateTime>, _>(column)
            .map(|t| hs_store::from_pg_time(t).unwrap())
    };
    let operation_type: String = row.get("operation_type");
    let Json(mut result_metadata): Json<JsonObject> = row.get("result_metadata");
    if !expose && operation_type == "webhook_delivery" {
        result_metadata.remove("last_response_body");
    }
    OperationView {
        operation_id: row.get("operation_id"),
        operation_type,
        status: serde_json::from_value(json!(row.get::<String, _>("status"))).unwrap(),
        created_at: time("created_at"),
        updated_at: time("updated_at"),
        started_at: optional("claimed_at"),
        completed_at: optional("completed_at"),
        error_message: row.get("error_message"),
        retry_count: row.get("retry_count"),
        next_retry_at: optional("next_retry_at"),
        result_metadata,
    }
}

async fn bench_list(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,status,result_metadata,created_at) SELECT 'bank',CASE WHEN n%5=0 THEN 'webhook_delivery' ELSE 'retain' END,CASE WHEN n%3=0 THEN 'failed' ELSE 'completed' END,jsonb_build_object('last_response_body',repeat(md5(n::text),64),'marker',n),now()-n*interval '1 microsecond' FROM generate_series(1,24000)n"))).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
        .execute(store.pool())
        .await
        .unwrap();
    let sql = format!(
        "SELECT operation_id,operation_type,status,created_at,updated_at,claimed_at,completed_at,error_message,retry_count,next_retry_at,result_metadata FROM {table} WHERE bank_id=$1 AND ($2::text IS NULL OR status=$2) AND ($3::text IS NULL OR operation_type=$3) ORDER BY created_at DESC,operation_id DESC LIMIT $4 OFFSET $5"
    );
    for status in [None, Some(OperationStatus::Failed)] {
        for kind in [None, Some("webhook_delivery")] {
            let mut old = Vec::new();
            let mut new = Vec::new();
            for round in 0..22 {
                let mut expected = None;
                for baseline in [round % 2 == 0, round % 2 != 0] {
                    let start = Instant::now();
                    let (items, next) = if baseline {
                        let rows = sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
                            .bind("bank")
                            .bind(status.map(|_| "failed"))
                            .bind(kind)
                            .bind(501_i64)
                            .bind(400_i64)
                            .fetch_all(store.pool())
                            .await
                            .unwrap();
                        let mut views: Vec<_> =
                            rows.iter().map(|row| decode_prior(row, false)).collect();
                        let next = (views.len() > 500).then_some(900_i64);
                        views.truncate(500);
                        (views, next)
                    } else {
                        let page = store
                            .list_operation_views(
                                s,
                                "bank",
                                status,
                                kind,
                                Page::new(400, 500).unwrap(),
                                false,
                            )
                            .await
                            .unwrap();
                        (page.items, page.next_offset)
                    };
                    if round >= 2 {
                        if baseline {
                            old.push(start.elapsed());
                        } else {
                            new.push(start.elapsed());
                        }
                    }
                    let value = (serde_json::to_value(&items).unwrap(), next);
                    if let Some(prior) = expected.take() {
                        assert_eq!(value, prior);
                    } else {
                        expected = Some(value);
                    }
                }
            }
            report(
                &format!("operation list status={status:?} type={kind:?}"),
                old,
                new,
            );
        }
    }
}

// Reference candidate kept with the paired measurement after the active-job
// path regressed. SQL and binds match the tested coalesced insertion mode.
async fn candidate_graph_enqueue(tx: &mut hs_store::PgTx, s: &Schema<'_>, bank: &str) -> bool {
    let table = s.qualify("async_operations");
    let id = Uuid::new_v4();
    let kind = "graph_maintenance";
    let payload = json!({"type":kind,"bank_id":bank,"operation_id":id});
    let sql=format!("WITH base AS MATERIALIZED (SELECT greatest(clock_timestamp(),(SELECT max(created_at) FROM {table} WHERE bank_id=$1)) AS at), inserted AS (
        INSERT INTO {table}(operation_id,bank_id,operation_type,task_payload,serialization_key,created_at,updated_at,result_metadata)
        SELECT id,$1,kind,payload,key,base.at + position * interval '1 microsecond',base.at + position * interval '1 microsecond',
        CASE WHEN $6::uuid IS NULL THEN '{{}}'::jsonb ELSE jsonb_build_object('parent_operation_id',$6::text,'sub_batch_index',position-1) END
        FROM unnest($2::uuid[],$3::text[],$4::jsonb[],$5::text[]) WITH ORDINALITY AS input(id,kind,payload,key,position)
        CROSS JOIN base WHERE NOT EXISTS(SELECT 1 FROM {table} o WHERE o.bank_id=$1 AND o.operation_type=input.kind AND o.status IN ('pending','processing'))
        RETURNING operation_id) SELECT operation_id,pg_notify('hs_work',$7) FROM inserted");
    !sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
        .bind(bank)
        .bind([id].as_slice())
        .bind([kind].as_slice())
        .bind([Json(&payload)].as_slice())
        .bind([Some(kind)].as_slice())
        .bind(Option::<Uuid>::None)
        .bind(s.as_str())
        .fetch_all(&mut **tx)
        .await
        .unwrap()
        .is_empty()
}

async fn bench_graph_job(store: &PgStore, s: &Schema<'_>) {
    let table = s.qualify("async_operations");
    for active in [false, true] {
        let mut old = Vec::new();
        let mut new = Vec::new();
        for round in 0..24 {
            for baseline in [round % 2 == 0, round % 2 != 0] {
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "DELETE FROM {table} WHERE operation_type='graph_maintenance'"
                )))
                .execute(store.pool())
                .await
                .unwrap();
                if active {
                    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {table}(bank_id,operation_type,task_payload,serialization_key) VALUES('bank','graph_maintenance','{{}}','graph_maintenance')"))).execute(store.pool()).await.unwrap();
                }
                let start = Instant::now();
                let inserted=store.with_bank_commit(s,"bank",async |tx|{
                    if baseline{
                        let exists:bool=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT EXISTS(SELECT 1 FROM {table} WHERE bank_id=$1 AND operation_type='graph_maintenance' AND status IN ('pending','processing'))"))).bind("bank").fetch_one(&mut **tx).await.unwrap();
                        if exists{return Ok(false);}
                        let id=Uuid::new_v4();let operation=NewOperation{id,operation_type:"graph_maintenance".into(),serialization_key:Some("graph_maintenance".into()),payload:json!({"type":"graph_maintenance","bank_id":"bank","operation_id":id})};
                        PgStore::insert_operations_in(tx,s,"bank",&[operation]).await.unwrap();
                        Ok(true)
                    }else{Ok(candidate_graph_enqueue(tx,s,"bank").await)}
                }).await.unwrap();
                if round >= 2 {
                    if baseline {
                        old.push(start.elapsed());
                    } else {
                        new.push(start.elapsed());
                    }
                }
                assert_eq!(inserted, !active);
                let count: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                    "SELECT count(*) FROM {table} WHERE operation_type='graph_maintenance'"
                )))
                .fetch_one(store.pool())
                .await
                .unwrap();
                assert_eq!(count, 1);
            }
        }
        report(
            if active {
                "graph enqueue, existing active job"
            } else {
                "graph enqueue, new job"
            },
            old,
            new,
        );
    }
}

#[tokio::test]
#[ignore = "paired Doc 10 release benchmark, disposable PG18"]
async fn benchmark_doc10_third_pass() {
    let (store, base, names) = fixture().await;
    let schema = Schema::new(&base).unwrap();
    bench_slot_probes(&store, &names).await;
    bench_reaper(&store, &names).await;
    bench_retention(&store, &names).await;
    bench_list(&store, &schema).await;
    bench_graph_job(&store, &schema).await;
    for name in names.iter().chain(std::iter::once(&base)) {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            hs_store::quote_ident(name)
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
}
