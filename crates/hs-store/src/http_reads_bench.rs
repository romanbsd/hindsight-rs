//! Doc 13 comparisons against the original discovery, retention, webhook and detail paths.
use super::*;
use crate::{BankDefaults, RetentionTable};
use hs_core::{
    config::HindsightConfig,
    time::utc_now,
    types::{TagsMatch, Webhook},
};
use std::{
    fmt::Write as _,
    time::{Duration, Instant},
};

fn report(name: &str, mut samples: [Vec<Duration>; 2]) {
    for values in &mut samples {
        values.sort_unstable();
    }
    eprintln!(
        "doc13 pass1 {name}: {:?} -> {:?}",
        samples[0][samples[0].len() / 2],
        samples[1][samples[1].len() / 2]
    );
}

async fn drop_schema(store: &PgStore, name: &str) {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        crate::quote_ident(name)
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

async fn compare_discovery(store: &PgStore, allowed: &[String], label: &str) {
    let refs: Vec<_> = allowed.iter().map(String::as_str).collect();
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..9 {
        for new in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            let got = if new {
                store.worker_schemas_for(&refs).await.unwrap()
            } else {
                store
                    .worker_schemas()
                    .await
                    .unwrap()
                    .into_iter()
                    .filter(|name| allowed.contains(name))
                    .collect()
            };
            samples[usize::from(new)].push(start.elapsed());
            assert_eq!(got, allowed);
        }
    }
    report(label, samples);
}

#[tokio::test]
#[ignore = "release benchmark, disposable PostgreSQL 18 database"]
async fn doc13_pass1_benchmark_discovery_and_retention() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let prefix = format!("hs13b_{}", &Uuid::new_v4().simple().to_string()[..12]);
    let names: Vec<_> = (0..96).map(|i| format!("{prefix}_{i:03}")).collect();
    for (i, name) in names.iter().enumerate() {
        let schema = Schema::new(name).unwrap();
        let mut ddl = format!(
            "CREATE SCHEMA {}; CREATE TABLE {} (operation_id uuid primary key, bank_id text, status text, updated_at timestamptz, result_metadata jsonb, completed_at timestamptz, error_message text)",
            crate::quote_ident(name),
            schema.qualify("async_operations")
        );
        if i < 12 {
            for table in ["audit_log", "llm_requests"] {
                write!(
                    ddl,
                    "; CREATE TABLE {} (id uuid primary key, started_at timestamptz)",
                    schema.qualify(table)
                )
                .unwrap();
            }
        }
        sqlx::raw_sql(sqlx::AssertSqlSafe(ddl.clone()))
            .execute(store.pool())
            .await
            .unwrap();
    }
    let allowed = &names[..12];
    compare_discovery(&store, allowed, "9 discovery 12 of 96 schemas").await;
    // Exercise a larger shared catalog with the same configured tenant set.
    let extra: Vec<_> = (96..512).map(|i| format!("{prefix}_{i:03}")).collect();
    for name in &extra {
        let schema = Schema::new(name).unwrap();
        sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
            "CREATE SCHEMA {}; CREATE TABLE {} (operation_id uuid primary key)",
            crate::quote_ident(name),
            schema.qualify("async_operations")
        )))
        .execute(store.pool())
        .await
        .unwrap();
    }
    compare_discovery(&store, allowed, "9 discovery 12 of 512 schemas").await;
    let policies = [
        (RetentionTable::Operations, 1),
        (RetentionTable::AuditLog, 1),
        (RetentionTable::LlmRequests, 1),
    ];
    let expired = Schema::new(&allowed[3])
        .unwrap()
        .qualify("async_operations");
    let cutoff = utc_now().checked_sub(Duration::from_hours(24)).unwrap();
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..7 {
        for new in [round % 2 == 0, round % 2 != 0] {
            sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {expired} VALUES (gen_random_uuid(),'bank','completed',now()-interval '2 days',NULL,NULL,NULL)"))).execute(store.pool()).await.unwrap();
            let start = Instant::now();
            let candidates = if new {
                store
                    .scoped_retention_candidates(allowed, &policies)
                    .await
                    .unwrap()
            } else {
                policies
                    .iter()
                    .map(|&(table, days)| (table, days, allowed.to_vec()))
                    .collect()
            };
            if new {
                assert_eq!(candidates[0].2, [allowed[3].clone()]);
                assert!(candidates[1].2.is_empty() && candidates[2].2.is_empty());
            }
            let mut removed = 0;
            for (table, _, names) in candidates {
                for name in names {
                    removed += store
                        .delete_expired_rows(&Schema::new(&name).unwrap(), table, cutoff, 1000)
                        .await
                        .unwrap();
                }
            }
            samples[usize::from(new)].push(start.elapsed());
            assert_eq!(removed, 1);
        }
    }
    report(
        "10 scoped retention, one expired schema, three policies",
        samples,
    );
    for name in names.iter().chain(&extra) {
        drop_schema(&store, name).await;
    }
}

async fn old_lookup(
    store: &PgStore,
    s: &Schema<'_>,
    bank: &str,
    ids: &[Uuid],
    scope: &TagFilter,
) -> Result<MemoryDetailRead> {
    let units = s.qualify("memory_units");
    let archived = s.qualify("invalidated_memory_units");
    let current = memory_projection(s, false);
    let invalid = memory_projection(s, true);
    let mut query = QueryBuilder::new(format!(
        "WITH live AS MATERIALIZED (SELECT m.id,coalesce(m.source_memory_ids,ARRAY[]::uuid[]) AS sources,{current} AS value FROM {units} m WHERE m.bank_id="
    ));
    query.push_bind(bank).push(" AND m.id=ANY(").push_bind(ids).push(")), missing AS (SELECT unnest(").push_bind(ids).push("::uuid[]) AS id EXCEPT SELECT id FROM live), found AS MATERIALIZED (SELECT * FROM live UNION ALL SELECT m.id,coalesce(m.source_memory_ids,ARRAY[]::uuid[]),");
    query
        .push(invalid)
        .push(format!(
            " FROM missing JOIN {archived} m ON m.id=missing.id AND m.bank_id="
        ))
        .push_bind(bank);
    query.push(format!("), source_ids AS (SELECT DISTINCT unnest(sources) AS id FROM found) SELECT false,id,sources,value FROM found UNION ALL SELECT true,m.id,ARRAY[]::uuid[],jsonb_build_object('id',m.id,'text',m.text,'type',m.fact_type,'context',coalesce(m.context,''),'occurred_start',m.occurred_start,'mentioned_at',m.mentioned_at) FROM source_ids JOIN {units} m ON m.id=source_ids.id AND m.bank_id=")).push_bind(bank);
    scope.push_sql(&mut query, "m.tags")?;
    let rows: Vec<(bool, Uuid, Vec<Uuid>, Value)> = query
        .build_query_as()
        .fetch_all(&mut *store.acquire().await?)
        .await
        .map_err(db)?;
    let mut items = Vec::new();
    let mut sources = BTreeMap::new();
    for (is_source, id, source_ids, value) in rows {
        if is_source {
            sources.insert(id, value);
        } else {
            let tags: Option<Vec<String>> =
                serde_json::from_value(value["tags"].clone()).map_err(anyhow::Error::from)?;
            if scope.matches(tags.as_deref()) {
                items.push((id, source_ids, value));
            }
        }
    }
    for (_, ids, value) in &mut items {
        ids.retain(|id| sources.contains_key(id));
        value["source_memory_ids"] = serde_json::json!(ids);
    }
    Ok(MemoryDetailRead { items, sources })
}

#[tokio::test]
#[ignore = "release benchmark, disposable PostgreSQL 18 database"]
async fn doc13_pass1_benchmark_delivery_and_lookup() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs13_bench_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    let bank = "bench";
    store
        .ensure_bank(&schema, bank, &BankDefaults::default())
        .await
        .unwrap();
    for _ in 0..2 {
        let hook = Webhook {
            id: Uuid::new_v4(),
            bank_id: Some(bank.into()),
            url: "https://example.invalid/hook".into(),
            secret: None,
            event_types: vec!["memory_defense.triggered".into()],
            enabled: true,
            created_at: utc_now(),
            updated_at: utc_now(),
            http_config: hs_core::types::JsonObject::new(),
        };
        store.upsert_webhook(&schema, &hook).await.unwrap();
    }
    let data:Vec<_>=(0..30).map(|i|serde_json::json!({"document_id":format!("doc-{i}"),"matched_types":["github_token"]})).collect();
    let refs: Vec<_> = data.iter().map(|value| ("block", value)).collect();
    let operations = schema.qualify("async_operations");
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..7 {
        for new in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            if new {
                store
                    .queue_memory_defense_events(&schema, bank, &refs, None)
                    .await
                    .unwrap();
            } else {
                for data in &data {
                    store
                        .queue_memory_defense_event(&schema, bank, "block", data, None)
                        .await
                        .unwrap();
                }
            }
            samples[usize::from(new)].push(start.elapsed());
            let (count,distinct,matching):(i64,i64,i64)=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT count(*),count(DISTINCT task_payload->>'event_id'),count(*) FILTER (WHERE task_payload->>'status'='block' AND task_payload->>'source_operation_id'='') FROM {operations}"))).fetch_one(store.pool()).await.unwrap();
            assert_eq!((count, distinct, matching), (60, 30, 60));
            sqlx::query(sqlx::AssertSqlSafe(format!("DELETE FROM {operations}")))
                .execute(store.pool())
                .await
                .unwrap();
        }
    }
    report("14 defense webhooks 30 decisions two subscribers", samples);
    let units = schema.qualify("memory_units");
    let ids:Vec<Uuid>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,text,tags,metadata) SELECT $1,repeat('fixture memory ',80)||i,ARRAY[CASE WHEN i%10=0 THEN 'visible' ELSE 'hidden' END],jsonb_build_object('index',i) FROM generate_series(1,2000) i RETURNING id"))).bind(bank).fetch_all(store.pool()).await.unwrap();
    let scope = TagFilter {
        tags: vec!["visible".into()],
        mode: TagsMatch::AnyStrict,
        groups: Vec::new(),
    };
    let mut samples = [Vec::new(), Vec::new()];
    let expected = old_lookup(&store, &schema, bank, &ids, &scope)
        .await
        .unwrap();
    let mut expected_items = expected.items;
    expected_items.sort_by_key(|row| row.0);
    assert_eq!(expected_items.len(), 200);
    for round in 0..7 {
        for new in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            let mut actual = if new {
                store
                    .lookup_memories_scoped(&schema, bank, &ids, &scope)
                    .await
                    .unwrap()
            } else {
                old_lookup(&store, &schema, bank, &ids, &scope)
                    .await
                    .unwrap()
            };
            samples[usize::from(new)].push(start.elapsed());
            actual.items.sort_by_key(|row| row.0);
            assert_eq!(actual.items, expected_items);
            assert_eq!(actual.sources, expected.sources);
        }
    }
    report("15 scoped detail, 200 of 2000 visible", samples);
    drop_schema(&store, &name).await;
}

#[tokio::test]
#[ignore = "release benchmark, disposable PostgreSQL 18 database"]
async fn doc13_pass2_benchmark_leases_and_retention() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let prefix = format!("hs13p2_{}", &Uuid::new_v4().simple().to_string()[..12]);
    benchmark_pass2_leases(&store, &prefix).await;
    benchmark_pass2_retention(&store, &prefix).await;
}

async fn benchmark_pass2_leases(store: &PgStore, prefix: &str) {
    for count in [1, 16, 128] {
        let keys: Vec<_> = (0..count).map(|i| format!("{prefix}:lease:{i}")).collect();
        let mut samples = [Vec::new(), Vec::new()];
        for round in 0..7 {
            for new in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                if new {
                    let mut lease = store.worker_lease_connection().await.unwrap();
                    for key in &keys {
                        assert!(lease.try_lock(key).await.unwrap());
                        // Include the explicit-unlock trial at one tenant.
                        // Production skips the final unlock for a single schema.
                        lease.unlock(key).await.unwrap();
                    }
                } else {
                    for key in &keys {
                        drop(store.try_worker_lease(key).await.unwrap().unwrap());
                    }
                }
                samples[usize::from(new)].push(start.elapsed());
            }
        }
        report(
            &format!("pass2 13 maintenance leases {count} tenants"),
            samples,
        );
    }
    let mut lease = store.worker_lease_connection().await.unwrap();
    assert!(lease.try_lock("pass2_test_lock").await.unwrap());
    assert!(
        store
            .try_worker_lease("pass2_test_lock")
            .await
            .unwrap()
            .is_none()
    );
    lease.unlock("pass2_test_lock").await.unwrap();
    assert!(
        store
            .try_worker_lease("pass2_test_lock")
            .await
            .unwrap()
            .is_some()
    );
}

async fn benchmark_pass2_retention(store: &PgStore, prefix: &str) {
    let schemas: Vec<_> = (0..64).map(|i| format!("{prefix}_{i:03}")).collect();
    for name in &schemas {
        let s = Schema::new(name).unwrap();
        sqlx::raw_sql(sqlx::AssertSqlSafe(format!("CREATE SCHEMA {}; CREATE TABLE {} (status text, updated_at timestamptz); CREATE TABLE {} (started_at timestamptz); CREATE TABLE {} (started_at timestamptz)", crate::quote_ident(name),s.qualify("async_operations"),s.qualify("audit_log"),s.qualify("llm_requests")))).execute(store.pool()).await.unwrap();
    }
    let policies = [
        (RetentionTable::Operations, 1),
        (RetentionTable::AuditLog, 1),
        (RetentionTable::LlmRequests, 1),
    ];
    for dense in [false, true] {
        for (i, name) in schemas.iter().enumerate() {
            if dense || i == 3 {
                let s = Schema::new(name).unwrap();
                sqlx::raw_sql(sqlx::AssertSqlSafe(format!("INSERT INTO {} VALUES('completed',now()-interval '2 days'); INSERT INTO {} VALUES(now()-interval '2 days'); INSERT INTO {} VALUES(now()-interval '2 days')",s.qualify("async_operations"),s.qualify("audit_log"),s.qualify("llm_requests")))).execute(store.pool()).await.unwrap();
            }
        }
        for count in [12, 64] {
            let names = &schemas[..count];
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..7 {
                for new in [round % 2 == 0, round % 2 != 0] {
                    let start = Instant::now();
                    let mut groups = if new {
                        store
                            .scoped_retention_candidates(names, &policies)
                            .await
                            .unwrap()
                    } else {
                        store
                            .scoped_retention_candidates_separate(names, &policies)
                            .await
                            .unwrap()
                    };
                    samples[usize::from(new)].push(start.elapsed());
                    for (_, _, rows) in &mut groups {
                        rows.sort_unstable();
                        assert_eq!(rows.len(), if dense { count } else { 1 });
                    }
                }
            }
            report(
                &format!("pass2 14 retention {count} tenants dense={dense}"),
                samples,
            );
        }
    }
    // Missing relation fallback preserves other eligible policies.
    let first = Schema::new(&schemas[0]).unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP TABLE {}",
        first.qualify("audit_log")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    let groups = store
        .scoped_retention_candidates(&schemas[..2], &policies)
        .await
        .unwrap();
    assert_eq!(
        groups.iter().map(|group| group.2.len()).collect::<Vec<_>>(),
        vec![2, 2, 2]
    );
    for name in &schemas {
        drop_schema(store, name).await;
    }
}

#[tokio::test]
#[ignore = "release benchmark, disposable PostgreSQL 18 database"]
async fn doc13_pass3_benchmark_worker_readiness() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let prefix = format!(
        "hs13p3_ready_{}",
        &Uuid::new_v4().simple().to_string()[..12]
    );
    let names: Vec<_> = (0..128).map(|i| format!("{prefix}_{i:03}")).collect();
    for name in &names {
        let s = Schema::new(name).unwrap();
        sqlx::raw_sql(sqlx::AssertSqlSafe(format!("CREATE SCHEMA {}; CREATE TABLE {} (status text, task_payload jsonb, operation_type text, next_retry_at timestamptz)",crate::quote_ident(name),s.qualify("async_operations")))).execute(store.pool()).await.unwrap();
    }
    for dense in [false, true] {
        for (index, name) in names.iter().enumerate() {
            if dense || index % 17 == 0 {
                let s = Schema::new(name).unwrap();
                sqlx::query(sqlx::AssertSqlSafe(format!(
                    "INSERT INTO {} VALUES('pending','{{}}','retain',NULL)",
                    s.qualify("async_operations")
                )))
                .execute(store.pool())
                .await
                .unwrap();
            }
        }
        for count in [1, 8, 64, 128] {
            let refs: Vec<_> = names[..count].iter().map(String::as_str).collect();
            let expected: Vec<_> = refs
                .iter()
                .enumerate()
                .filter(|(i, _)| dense || i % 17 == 0)
                .map(|(_, name)| (*name).to_owned())
                .collect();
            let mut samples = [vec![], vec![]];
            for round in 0..7 {
                for new in [round % 2 == 0, round % 2 != 0] {
                    let start = Instant::now();
                    let mut ready = if new {
                        store.schemas_with_work(&refs, &["retain"]).await.unwrap()
                    } else {
                        let mut ready = Vec::new();
                        for name in &refs {
                            if store
                                .schema_has_work(&Schema::new(name).unwrap(), &["retain"])
                                .await
                                .unwrap()
                            {
                                ready.push((*name).to_owned());
                            }
                        }
                        ready
                    };
                    samples[usize::from(new)].push(start.elapsed());
                    ready.sort_unstable();
                    assert_eq!(ready, expected);
                }
            }
            report(
                &format!("pass3 12 readiness {count} tenants dense={dense}"),
                samples,
            );
        }
    }
    // Catalog discovery may race a schema drop.
    drop_schema(&store, &names[0]).await;
    let refs: Vec<_> = names[..8].iter().map(String::as_str).collect();
    assert_eq!(
        store
            .schemas_with_work(&refs, &["retain"])
            .await
            .unwrap()
            .len(),
        7
    );
    for name in &names[1..] {
        drop_schema(&store, name).await;
    }
}

async fn previous_document_write_visible(
    tx: &mut crate::PgTx,
    s: &Schema<'_>,
    bank: &str,
    doc: &str,
    ctx: &hs_core::RequestContext,
) -> Result<bool> {
    let tags: Option<Vec<String>> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT coalesce(tags,ARRAY[]::varchar[]) FROM {} WHERE bank_id=$1 AND id=$2",
        s.qualify("documents")
    )))
    .bind(bank)
    .bind(doc)
    .fetch_optional(&mut **tx)
    .await
    .map_err(db)?;
    let Some(tags) = tags else { return Ok(false) };
    if !TagFilter::matches_groups(&ctx.tag_scope, Some(&tags)) {
        return Ok(false);
    }
    hs_core::scopes::check_write_tags(ctx, &tags)?;
    let tags:Vec<Vec<String>>=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT DISTINCT coalesce(m.tags,ARRAY[]::varchar[]) FROM {} m WHERE m.bank_id=$1 AND (m.document_id=$2 OR m.chunk_id IN (SELECT chunk_id FROM {} WHERE bank_id=$1 AND document_id=$2))",s.qualify("memory_units"),s.qualify("chunks")))).bind(bank).bind(doc).fetch_all(&mut **tx).await.map_err(db)?;
    for tags in tags {
        if !TagFilter::matches_groups(&ctx.tag_scope, Some(&tags)) {
            return Err(hs_core::Error::Forbidden(
                "Document contains memories outside the caller's scope".into(),
            ));
        }
        hs_core::scopes::check_write_tags(ctx, &tags)?;
    }
    Ok(true)
}

#[tokio::test]
#[ignore = "release benchmark, disposable PostgreSQL 18 database"]
async fn doc13_pass3_benchmark_document_scope() {
    use hs_core::{
        RequestContext,
        types::{TagGroup, TagResolution},
    };
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        ..Default::default()
    };
    let store = PgStore::connect(&config).await.unwrap();
    let name = format!("hs13p3_doc_{}", Uuid::new_v4().simple());
    let s = Schema::new(&name).unwrap();
    let docs = s.qualify("documents");
    let units = s.qualify("memory_units");
    let chunks = s.qualify("chunks");
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!("CREATE SCHEMA {}; CREATE TABLE {docs} (bank_id text,id text,tags varchar[]); CREATE TABLE {units} (bank_id text,document_id text,chunk_id text,tags varchar[]); CREATE TABLE {chunks} (bank_id text,document_id text,chunk_id text); INSERT INTO {docs} VALUES('bench','doc',ARRAY['visible'])",crate::quote_ident(&name)))).execute(store.pool()).await.unwrap();
    let ctx = RequestContext {
        tag_scope: vec![TagGroup::Leaf {
            tags: vec!["visible".into()],
            r#match: TagsMatch::AllStrict,
            resolve: TagResolution::Exact,
        }]
        .into(),
        write_tag_scope: Some(vec!["visible".into(), "topic:*".into(), "group:*".into()].into()),
        ..Default::default()
    };
    for count in [8, 1000, 10000] {
        sqlx::query(sqlx::AssertSqlSafe(format!("TRUNCATE {units}")))
            .execute(store.pool())
            .await
            .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units} SELECT 'bench','doc',NULL,ARRAY['visible','topic:'||(i%128),'group:'||(i/128)] FROM generate_series(1,$1) i"))).bind(count).execute(store.pool()).await.unwrap();
        let mut samples = [vec![], vec![]];
        for round in 0..7 {
            for new in [round % 2 == 0, round % 2 != 0] {
                let mut tx = store.pool().begin().await.unwrap();
                let start = Instant::now();
                let result = if new {
                    PgStore::document_write_visible_in(&mut tx, &s, "bench", "doc", &ctx).await
                } else {
                    previous_document_write_visible(&mut tx, &s, "bench", "doc", &ctx).await
                };
                samples[usize::from(new)].push(start.elapsed());
                assert!(result.unwrap());
                tx.rollback().await.unwrap();
            }
        }
        report(
            &format!("pass3 16 document scope {count} distinct tag sets"),
            samples,
        );
    }
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {units} VALUES('bench','doc',NULL,ARRAY['hidden'])"
    )))
    .execute(store.pool())
    .await
    .unwrap();
    let mut tx = store.pool().begin().await.unwrap();
    assert!(matches!(
        PgStore::document_write_visible_in(&mut tx, &s, "bench", "doc", &ctx).await,
        Err(hs_core::Error::Forbidden(_))
    ));
    assert!(matches!(
        previous_document_write_visible(&mut tx, &s, "bench", "doc", &ctx).await,
        Err(hs_core::Error::Forbidden(_))
    ));
    tx.rollback().await.unwrap();
    drop_schema(&store, &name).await;
}
