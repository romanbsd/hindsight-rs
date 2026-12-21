//! Paired release measurements for the third optimization pass.
use super::*;
use crate::{
    mcp::{ToolOutput, pass3_tree_baseline, pass3_wire_baseline},
    models,
};
use hs_core::types::TagsMatch;
use hs_store::{KnowledgePage, KnowledgePageKind, ModelRead, tags::TagFilter};

#[tokio::test]
#[ignore = "release PostgreSQL 18 mapping/index benchmark"]
#[allow(clippy::too_many_lines)] // Shared SQL fixture for the lookup and index candidates.
async fn benchmark_mcp_pass3_page_lookup() {
    let state = fixture(60.).await;
    let schema = hs_store::Schema::new(&state.config.database_schema).unwrap();
    state
        .store
        .ensure_bank(&schema, "tree", &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let models = schema.qualify("mental_models");
    let pages = schema.qualify("knowledge_pages");
    // The migration installs this index; remove it inside the disposable
    // schema to measure the original and proposed plans side by side.
    let index = schema.qualify("idx_kp_bank_model_lookup");
    sqlx::query(sqlx::AssertSqlSafe(format!("DROP INDEX IF EXISTS {index}")))
        .execute(state.store.pool())
        .await
        .unwrap();
    let ctx = RequestContext {
        schema: Some(state.config.database_schema.clone()),
        ..Default::default()
    };
    let scope = TagFilter {
        tags: vec!["visible".into()],
        mode: TagsMatch::AnyStrict,
        groups: vec![],
    };
    for (start, count) in [(1, 100), (101, 1000), (1001, 10000)] {
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {models}(id,bank_id,name,source_query,content,tags) SELECT 'model-'||i,'tree','model-'||i,'q','body',CASE WHEN i%2=0 THEN ARRAY['visible']::varchar[] ELSE ARRAY['hidden']::varchar[] END FROM generate_series($1,$2) i")))
            .bind(start).bind(count).execute(state.store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {pages}(id,bank_id,kind,name,mental_model_id) SELECT 'page-'||i,'tree','page','page-'||i,'model-'||i FROM generate_series($1,$2) i")))
            .bind(start).bind(count).execute(state.store.pool()).await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {pages}")))
            .execute(state.store.pool())
            .await
            .unwrap();
        let ids = (1..=50)
            .map(|n| format!("model-{}", n * count / 50))
            .collect::<Vec<_>>();
        let ids = ids.iter().map(String::as_str).collect::<Vec<_>>();
        let mut a = Vec::new();
        let mut b = Vec::new();
        for _ in 0..30 {
            let start = Instant::now();
            let tree = state
                .engine
                .page_tree("tree", &scope, None, &ctx)
                .await
                .unwrap();
            let expected: std::collections::HashMap<_, _> = tree
                .into_iter()
                .filter_map(|row| {
                    let node = row.node;
                    node.mental_model_id
                        .filter(|id| ids.contains(&id.as_str()))
                        .map(|id| (id, (node.id, node.name)))
                })
                .collect();
            a.push(start.elapsed());
            let start = Instant::now();
            let actual = state
                .store
                .page_search_mapping(&schema, "tree", &ids, &scope)
                .await
                .unwrap()
                .unwrap();
            b.push(start.elapsed());
            assert_eq!(expected, actual);
        }
        a.sort();
        b.sort();
        eprintln!(
            "pass3 9 {count} pages 50 IDs full tree -> bounded {:?} -> {:?}",
            a[15], b[15]
        );
        if count == 10000 {
            let create = format!(
                "CREATE INDEX idx_kp_bank_model_lookup ON {pages}(bank_id,mental_model_id) WHERE mental_model_id IS NOT NULL"
            );
            let insert = format!(
                "INSERT INTO {pages}(id,bank_id,kind,name,mental_model_id) SELECT 'write-'||i,'tree','page','write-'||i,'model-'||i FROM generate_series(1,1000) i"
            );
            let mut writes = [Vec::new(), Vec::new()];
            for round in 0..3 {
                for indexed in [round % 2 == 0, round % 2 != 0] {
                    sqlx::query(sqlx::AssertSqlSafe(format!("DROP INDEX IF EXISTS {index}")))
                        .execute(state.store.pool())
                        .await
                        .unwrap();
                    if indexed {
                        sqlx::query(sqlx::AssertSqlSafe(create.clone()))
                            .execute(state.store.pool())
                            .await
                            .unwrap();
                    }
                    let mut tx = state.store.pool().begin().await.unwrap();
                    let start = Instant::now();
                    sqlx::query(sqlx::AssertSqlSafe(insert.clone()))
                        .execute(&mut *tx)
                        .await
                        .unwrap();
                    writes[usize::from(indexed)].push(start.elapsed());
                    tx.rollback().await.unwrap();
                }
            }
            for sample in &mut writes {
                sample.sort();
            }
            eprintln!(
                "pass3 9 1000 inserts unindexed -> indexed {:?} -> {:?}",
                writes[0][1], writes[1][1]
            );
            sqlx::query(sqlx::AssertSqlSafe(format!("DROP INDEX IF EXISTS {index}")))
                .execute(state.store.pool())
                .await
                .unwrap();
            sqlx::query(sqlx::AssertSqlSafe(create.clone()))
                .execute(state.store.pool())
                .await
                .unwrap();
            sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {pages}")))
                .execute(state.store.pool())
                .await
                .unwrap();
            let mut indexed = Vec::new();
            for _ in 0..30 {
                let start = Instant::now();
                black_box(
                    state
                        .store
                        .page_search_mapping(&schema, "tree", &ids, &scope)
                        .await
                        .unwrap()
                        .unwrap(),
                );
                indexed.push(start.elapsed());
            }
            indexed.sort();
            eprintln!("pass3 9 indexed {:?} vs unindexed {:?}", indexed[15], b[15]);
        }
    }
    // Check duplicate mappings retain the previous last-row rule, and invalid legacy
    // folder mappings deliberately request the original full-tree path.
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {pages}(id,bank_id,kind,name,mental_model_id,sort_order) VALUES ('duplicate','tree','page','duplicate','model-2',100)"))).execute(state.store.pool()).await.unwrap();
    assert_eq!(
        state
            .store
            .page_search_mapping(&schema, "tree", &["model-2"], &scope)
            .await
            .unwrap()
            .unwrap()["model-2"]
            .0,
        "duplicate"
    );
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {pages}(id,bank_id,kind,name,mental_model_id) VALUES ('legacy','tree','folder','legacy','model-2')"))).execute(state.store.pool()).await.unwrap();
    assert!(
        state
            .store
            .page_search_mapping(&schema, "tree", &["model-2"], &scope)
            .await
            .unwrap()
            .is_none()
    );
    cleanup(&state).await;
}

#[test]
#[ignore = "release numeric context and borrowed recall projection"]
fn benchmark_mcp_pass3_contexts() {
    for count in [1, 100, 500] {
        let response = recall_fixture(count);
        for structured in [false, true] {
            compare_owned(
                &format!("pass3 12 recall {count} structured {structured}"),
                &response,
                |response| {
                    pass3_wire_baseline::recall(response, "America/New_York", structured).unwrap()
                },
                |response| {
                    super::super::wire::recall(&response, "America/New_York", structured).unwrap()
                },
            );
        }
    }
    let mut distinct = recall_fixture(500);
    for (index, fact) in distinct
        .results
        .iter_mut()
        .chain(
            distinct
                .source_facts
                .iter_mut()
                .flat_map(|facts| facts.values_mut()),
        )
        .enumerate()
    {
        fact.context = Some(format!(
            "distinct context {index} {}",
            "context ".repeat(80)
        ));
    }
    compare_owned(
        "pass3 12 distinct contexts",
        &distinct,
        |response| pass3_wire_baseline::recall(response, "America/New_York", false).unwrap(),
        |response| super::super::wire::recall(&response, "America/New_York", false).unwrap(),
    );
}

#[test]
#[ignore = "release borrowed reflect evidence and directives"]
fn benchmark_mcp_pass3_reflect_projection() {
    for count in [1, 100, 500] {
        let mut response = reflect_fixture(count);
        response
            .based_on
            .as_mut()
            .unwrap()
            .directives
            .push(DirectiveEvidence {
                id: "rule-big".into(),
                name: "rule".into(),
                content: "directive ".repeat(1000),
            });
        let trace = response.trace.as_mut().unwrap();
        for _ in 0..count {
            trace.tool_calls.push(hs_engine::reflect::ReflectToolCall {
                tool: "recall".into(),
                input: json!({"query":"query"}).as_object().unwrap().clone(),
                output: Some(
                    json!({"text":"answer ".repeat(30)})
                        .as_object()
                        .unwrap()
                        .clone(),
                ),
                duration_ms: 1,
                iteration: 0,
                started_at_ms: 0,
            });
        }
        for structured in [false, true] {
            compare_owned(
                &format!("pass3 12 reflect evidence {count} structured {structured}"),
                &response,
                |response| pass3_wire_baseline::reflect(response, true, true, structured).unwrap(),
                |response| super::super::wire::reflect(&response, true, true, structured).unwrap(),
            );
        }
    }
}

#[test]
#[ignore = "release structured serialization alternatives"]
fn benchmark_mcp_pass3_structured() {
    for count in [1, 100, 500] {
        let response = recall_fixture(count);
        let projection =
            super::super::wire::recall_projection(&response, "America/New_York", true).unwrap();
        let expected = ToolOutput::serialize(&projection, true).unwrap();
        for mode in [0, 1, 2] {
            let encode = || {
                let value = serde_json::to_value(&projection).unwrap();
                let text = match mode {
                    0 => value.to_string(),
                    1 => serde_json::to_string(&value).unwrap(),
                    _ => serde_json::to_string(&projection).unwrap(),
                };
                ToolOutput {
                    text,
                    structured: Some(value),
                }
            };
            assert_output(expected.structured.as_ref().unwrap(), &encode(), true);
            let (_, alloc) = allocations::measure(encode);
            let mut times = Vec::new();
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..80 {
                    black_box(encode());
                }
                times.push(start.elapsed());
            }
            times.sort();
            eprintln!(
                "pass3 13 {count} variant {mode} 80 {:?} alloc {alloc:?}",
                times[2]
            );
        }
    }
}

fn previous_isoformat_zoned(value: jiff::Timestamp, timezone: &jiff::tz::TimeZone) -> String {
    let zoned = value.to_zoned_datetime(timezone.clone());
    if zoned.subsec_nanosecond() / 1000 == 0 {
        zoned.strftime("%Y-%m-%dT%H:%M:%S%:z").to_string()
    } else {
        zoned.strftime("%Y-%m-%dT%H:%M:%S%.6f%:z").to_string()
    }
}

#[test]
#[ignore = "release Jiff timestamp printer comparison"]
fn benchmark_mcp_pass3_timestamps() {
    let values = [
        "0001-01-03T12:00:00Z",
        "1850-06-01T00:00:00Z",
        "1969-12-31T23:59:59.999999999Z",
        "2025-03-09T06:59:59.123456789Z",
        "2025-03-09T07:00:00.000000001Z",
        "2025-11-02T05:59:59Z",
        "2025-11-02T06:00:00Z",
        "9999-12-29T12:00:00Z",
    ]
    .map(|text| text.parse::<jiff::Timestamp>().unwrap());
    for zone in [
        "UTC",
        "America/New_York",
        "Asia/Kathmandu",
        "Europe/Paris",
        "Pacific/Chatham",
    ] {
        let timezone = jiff::tz::TimeZone::get(zone).unwrap();
        for value in values {
            assert_eq!(
                previous_isoformat_zoned(value, &timezone),
                hs_core::time::isoformat_zoned(value, &timezone),
                "{zone} {value}"
            );
        }
        for fast in [false, true] {
            let mut times = Vec::new();
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..10_000 {
                    for value in values {
                        black_box(if fast {
                            hs_core::time::isoformat_zoned(value, &timezone)
                        } else {
                            previous_isoformat_zoned(value, &timezone)
                        });
                    }
                }
                times.push(start.elapsed());
            }
            times.sort();
            eprintln!("pass3 14 {zone} fast {fast} 80k {:?}", times[2]);
        }
    }
}

#[test]
#[ignore = "release exact JSON byte counting"]
fn benchmark_mcp_pass3_body_count() {
    for (name, value, limit) in [
        (
            "small",
            json!({"a":"abc","offset":2,"tags":["x","y"]}),
            1024,
        ),
        (
            "ordinary",
            json!({"text":"word ".repeat(200_000)}),
            16_000_000,
        ),
        ("exact", json!({"text":"word ".repeat(200_000)}), 1_000_011),
        (
            "escaped",
            json!({"text":"\n\\\"\u{0000}🌊".repeat(100_000)}),
            1_000_000,
        ),
        (
            "escape-exact",
            json!({"text":"\n\\\"\u{0000}🌊".repeat(100_000)}),
            1_800_011,
        ),
        ("oversize", json!({"text":"word ".repeat(400_000)}), 1000),
    ] {
        let args = value.as_object().unwrap();
        let len = serde_json::to_vec(args).unwrap().len();
        for bound in [len - 1, len, len + 1, limit] {
            assert_eq!(
                super::super::dispatch::check_body_limit(args, bound).is_ok(),
                len <= bound
            );
            assert_eq!(
                super::super::dispatch::previous_body_limit(args, bound).is_ok(),
                len <= bound
            );
        }
        for fast in [false, true] {
            let mut times = Vec::new();
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..100 {
                    black_box(
                        if fast {
                            super::super::dispatch::check_body_limit(black_box(args), limit)
                        } else {
                            super::super::dispatch::previous_body_limit(black_box(args), limit)
                        }
                        .is_ok(),
                    );
                }
                times.push(start.elapsed());
            }
            times.sort();
            eprintln!("pass3 15 {name} fast {fast} 100 {:?}", times[2]);
        }
    }
}

fn tree_fixture(count: usize) -> (Vec<KnowledgePage>, Vec<ModelRead>) {
    let now = "2025-01-01T00:00:00.123456Z".parse().unwrap();
    let mut nodes = Vec::with_capacity(count + 1);
    let mut rows = Vec::with_capacity(count);
    nodes.push(KnowledgePage {
        id: "root".into(),
        bank_id: "tree".into(),
        parent_id: None,
        kind: KnowledgePageKind::Folder,
        name: "root".into(),
        mental_model_id: None,
        sort_order: 0,
        managed: false,
        created_at: now,
        updated_at: now,
    });
    for n in 0..count {
        let id = format!("model-{n}");
        nodes.push(KnowledgePage {
            id: format!("page-{n}"),
            bank_id: "tree".into(),
            parent_id: Some("root".into()),
            kind: KnowledgePageKind::Page,
            name: format!("page {n}"),
            mental_model_id: Some(id.clone()),
            sort_order: 0,
            managed: false,
            created_at: now,
            updated_at: now,
        });
        rows.push(ModelRead {
            id,
            bank_id: "tree".into(),
            name: format!("page {n}"),
            tags: vec!["tag".into()],
            source_query: Some("description ".repeat(12)),
            content: None,
            max_tokens: Some(128),
            trigger: Some(json!({"refresh_after_consolidation":false})),
            reflect_response: None,
            last_refreshed_at: now,
            last_memory_seen_at: None,
            last_refresh_failed_at: None,
            last_full_refreshed_at: None,
            created_at: now,
            is_page: true,
            is_stale: Some(false),
        });
    }
    (nodes, rows)
}
fn clone_rows(rows: &[ModelRead]) -> Vec<ModelRead> {
    rows.iter()
        .map(|row| ModelRead {
            id: row.id.clone(),
            bank_id: row.bank_id.clone(),
            name: row.name.clone(),
            tags: row.tags.clone(),
            source_query: row.source_query.clone(),
            content: row.content.clone(),
            max_tokens: row.max_tokens,
            trigger: row.trigger.clone(),
            reflect_response: row.reflect_response.clone(),
            last_refreshed_at: row.last_refreshed_at,
            last_memory_seen_at: row.last_memory_seen_at,
            last_refresh_failed_at: row.last_refresh_failed_at,
            last_full_refreshed_at: row.last_full_refreshed_at,
            created_at: row.created_at,
            is_page: row.is_page,
            is_stale: row.is_stale,
        })
        .collect()
}
fn tree_old(nodes: Vec<KnowledgePage>, rows: Vec<ModelRead>) -> Value {
    let models = rows.into_iter().map(|row| (row.id.clone(), row)).collect();
    json!({"roots": pass3_tree_baseline::nested_nodes(nodes, &models).unwrap()})
}

#[test]
#[ignore = "release typed page tree projection"]
fn benchmark_mcp_pass3_tree() {
    for count in [100, 1000, 5000] {
        let (nodes, rows) = tree_fixture(count);
        // Each trial starts with the same owned node/model inputs.
        let expected = tree_old(nodes.clone(), clone_rows(&rows));
        let current = models::tree_projection(nodes.clone(), &rows).unwrap();
        assert_eq!(expected, serde_json::to_value(&current).unwrap());
        for structured in [false, true] {
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..3 {
                for typed in [round % 2 == 0, round % 2 != 0] {
                    let mut elapsed = Duration::ZERO;
                    for _ in 0..20 {
                        let input = nodes.clone();
                        let model_rows = clone_rows(&rows);
                        let start = Instant::now();
                        let output = if typed {
                            ToolOutput::serialize(
                                &models::tree_projection(input, &model_rows).unwrap(),
                                structured,
                            )
                            .unwrap()
                        } else {
                            ToolOutput::value(tree_old(input, model_rows), structured)
                        };
                        black_box(output);
                        elapsed += start.elapsed();
                    }
                    times[usize::from(typed)].push(elapsed);
                }
            }
            for sample in &mut times {
                sample.sort();
            }
            eprintln!(
                "pass3 16 tree {count} structured {structured} 20 legacy -> typed {:?} -> {:?}",
                times[0][1], times[1][1]
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "release page tree scheduler benchmark"]
async fn benchmark_mcp_pass3_tree_cpu() {
    let slots = Arc::new(tokio::sync::Semaphore::new(4));
    for count in [100, 5000] {
        for parallel in [1, 16, 64] {
            let (nodes, rows) = tree_fixture(count);
            let rows = Arc::new(rows);
            let bytes = models::tree_work_bytes(&nodes, &rows);
            for bounded in [false, true] {
                let mut delays = Vec::new();
                let mut totals = Vec::new();
                for _ in 0..3 {
                    let mut set = tokio::task::JoinSet::new();
                    let inputs = vec![nodes.clone(); parallel];
                    let barrier = Arc::new(tokio::sync::Barrier::new(parallel + 1));
                    let start = Instant::now();
                    for input in inputs {
                        let rows = rows.clone();
                        let slots = slots.clone();
                        let barrier = barrier.clone();
                        set.spawn(async move {
                            barrier.wait().await;
                            let work = move || {
                                ToolOutput::serialize(
                                    &models::tree_projection(input, &rows).unwrap(),
                                    false,
                                )
                                .unwrap()
                            };
                            if bounded {
                                black_box(
                                    hs_core::cpu::bounded_cpu_if_large(&slots, bytes, work)
                                        .await
                                        .unwrap(),
                                );
                            } else {
                                black_box(work());
                            }
                        });
                    }
                    barrier.wait().await;
                    while !set.is_empty() {
                        let tick = Instant::now();
                        tokio::time::sleep(Duration::from_millis(1)).await;
                        delays.push(tick.elapsed());
                        while let Some(result) = set.try_join_next() {
                            result.unwrap();
                        }
                    }
                    totals.push(start.elapsed());
                }
                totals.sort();
                delays.sort();
                let p95 = delays[(delays.len() - 1) * 95 / 100];
                let p99 = delays[(delays.len() - 1) * 99 / 100];
                eprintln!(
                    "pass3 16 tree {count} concurrency {parallel} bounded {bounded} batch {:?} p95 {p95:?} p99 {p99:?}",
                    totals[1]
                );
            }
        }
    }
}
