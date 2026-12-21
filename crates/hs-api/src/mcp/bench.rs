//! Release microbenchmarks and live baseline comparisons for Doc 12.
use super::{
    CallScope, ForwardedContext, Server,
    catalog::{Mode, ToolId, ToolSet},
    previous_wire as wire,
};
use crate::{
    AppState,
    extract::ResolvedBank,
    memory::wire::{legacy_recall_json, legacy_reflect_json},
};
use axum::{
    Json, Router,
    body::{Body, to_bytes},
    http::{Method, Request},
    response::IntoResponse,
};
use hs_core::{RequestContext, config::HindsightConfig, types::FactType};
use hs_engine::{
    MemoryEngine,
    recall::{RecallResponse, RecallResult},
    reflect::{BasedOn, DirectiveEvidence, ReflectResponse},
};
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{PgStore, Schema};
use serde_json::{Value, json};
use std::{
    hint::black_box,
    sync::Arc,
    time::{Duration, Instant},
};
use tower::ServiceExt;
use uuid::Uuid;

// Measure allocation operations and requested bytes on the benchmark thread only.
#[allow(unsafe_code)]
mod allocations {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
    };
    thread_local! { static COUNTS: Cell<Option<(usize, usize)>> = const { Cell::new(None) }; }
    struct Counter;
    #[global_allocator]
    static ALLOCATOR: Counter = Counter;
    fn record(size: usize) {
        let _ = COUNTS.try_with(|counts| {
            if let Some((calls, bytes)) = counts.get() {
                counts.set(Some((calls + 1, bytes + size)));
            }
        });
    }

    // SAFETY: all operations delegate to System with exactly the caller's
    // allocation arguments. Recording counts accesses only a thread-local Cell.
    unsafe impl GlobalAlloc for Counter {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record(layout.size());
            // SAFETY: the layout is the original caller's allocation layout.
            unsafe { System.alloc(layout) }
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record(layout.size());
            // SAFETY: the layout is the original caller's allocation layout.
            unsafe { System.alloc_zeroed(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: the caller supplies the pointer and its original layout.
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record(new_size);
            // SAFETY: forward the original pointer, layout and requested size.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    pub(super) fn measure<T>(operation: impl FnOnce() -> T) -> (T, (usize, usize)) {
        COUNTS.set(Some((0, 0)));
        let result = operation();
        (result, COUNTS.replace(None).unwrap())
    }
}

fn fact(n: usize) -> RecallResult {
    RecallResult {
        id: Uuid::from_u128(n as u128 + 1),
        text: format!("Fact {n} {}", "word ".repeat(80)),
        fact_type: [FactType::World, FactType::Experience, FactType::Observation][n % 3],
        entities: Some(vec!["Entity".into()]),
        context: Some(format!("context {} {}", n % 8, "context ".repeat(128))),
        occurred_start: Some("2026-01-01T00:00:00.123456Z".parse().unwrap()),
        occurred_end: None,
        mentioned_at: Some("2026-12-01T00:00:00Z".parse().unwrap()),
        document_id: Some("doc".into()),
        metadata: json!({"key":"value"}).as_object().unwrap().clone(),
        chunk_id: None,
        tags: vec!["tag".into()],
        source_fact_ids: None,
        proof_count: None,
        scores: None,
        attachments: vec![],
    }
}

fn recall_fixture(count: usize) -> RecallResponse {
    RecallResponse {
        results: (0..count).map(fact).collect(),
        source_facts: Some(
            (count..count * 2)
                .map(|n| {
                    let fact = fact(n);
                    (fact.id, fact)
                })
                .collect(),
        ),
        source_facts_truncated: Some(false),
        ..Default::default()
    }
}

fn reflect_fixture(count: usize) -> ReflectResponse {
    ReflectResponse {
        text: "Answer".into(),
        based_on: Some(BasedOn {
            memories: (0..count).map(|n| fact(n).into()).collect(),
            directives: vec![DirectiveEvidence {
                id: "rule".into(),
                name: "Rule".into(),
                content: "Use facts".into(),
            }],
            ..Default::default()
        }),
        trace: Some(hs_engine::reflect::ReflectTrace::default()),
        ..Default::default()
    }
}

fn old_recall(response: &RecallResponse) -> Value {
    let mut result = legacy_recall_json(response);
    compact_recall(&mut result, "America/New_York").unwrap();
    result
}

fn old_reflect(response: &ReflectResponse, based_on: bool, trace: bool) -> Value {
    let mut result = legacy_reflect_json(response);
    compact_reflect(&mut result, based_on, trace);
    result
}

#[test]
fn typed_wire_matches_previous_http_projection() {
    let mut response = recall_fixture(32);
    let attachment = hs_engine::recall::Attachment {
        id: "a".into(),
        hash: "hash".into(),
        kind: "image".into(),
        media_type: "image/png".into(),
        byte_size: 10,
        filename: None,
        url: "https://example.invalid/a".into(),
    };
    response.results[0].attachments.push(attachment.clone());
    response.results[1].context = Some(String::new());
    response.results[2].context = None;
    response.entities = Some(
        [(
            "name".into(),
            hs_engine::recall::EntityState {
                entity_id: Uuid::from_u128(99),
                canonical_name: "name".into(),
                observations: vec![hs_engine::recall::EntityObservation {
                    text: "appearance".into(),
                    mentioned_at: response.results[0].mentioned_at,
                }],
            },
        )]
        .into(),
    );
    response.chunks = Some(
        [(
            "doc_0".into(),
            hs_engine::recall::ChunkData {
                id: "doc_0".into(),
                text: "document text".into(),
                chunk_index: 0,
                truncated: false,
                attachments: vec![attachment],
            },
        )]
        .into(),
    );
    response.trace = Some(json!({"steps":["retrieve"]}).as_object().unwrap().clone());
    assert!(super::wire::recall_work_bytes(&response) < hs_core::cpu::CPU_WORK_BYTES);
    let mut heavy_trace = response.clone();
    heavy_trace.trace = Some(
        json!({"payload":"x".repeat(hs_core::cpu::CPU_WORK_BYTES)})
            .as_object()
            .unwrap()
            .clone(),
    );
    assert_eq!(
        super::wire::recall_work_bytes(&heavy_trace),
        hs_core::cpu::CPU_WORK_BYTES
    );
    assert_eq!(
        old_recall(&response),
        wire::recall(&response, "America/New_York").unwrap()
    );
    assert!(wire::recall(&response, "invalid/timezone").is_err());
    assert!(super::wire::recall_work_bytes(&recall_fixture(1)) < hs_core::cpu::CPU_WORK_BYTES);
    assert_eq!(
        super::wire::recall_work_bytes(&recall_fixture(500)),
        hs_core::cpu::CPU_WORK_BYTES
    );
    let expected = wire::recall(&response, "America/New_York").unwrap();
    for structured in [false, true] {
        assert_output(
            &expected,
            &super::wire::recall(&response, "America/New_York", structured).unwrap(),
            structured,
        );
    }
    assert!(super::wire::recall(&response, "invalid/timezone", false).is_err());
}

#[test]
fn typed_reflect_matches_previous_http_projection() {
    assert!(
        super::wire::reflect_work_bytes(&reflect_fixture(1), true, true)
            < hs_core::cpu::CPU_WORK_BYTES
    );
    assert_eq!(
        super::wire::reflect_work_bytes(&reflect_fixture(500), true, true),
        hs_core::cpu::CPU_WORK_BYTES
    );
    let mut response = reflect_fixture(32);
    response.based_on.as_mut().unwrap().mental_models.push(
        hs_engine::reflect::MentalModelEvidence {
            id: "model".into(),
            text: "summary".into(),
            context: None,
        },
    );
    response
        .trace
        .as_mut()
        .unwrap()
        .tool_calls
        .push(hs_engine::reflect::ReflectToolCall {
            tool: "recall".into(),
            input: hs_core::types::JsonObject::new(),
            output: None,
            duration_ms: 3,
            iteration: 1,
            started_at_ms: 42,
        });
    response
        .trace
        .as_mut()
        .unwrap()
        .llm_calls
        .push(hs_engine::reflect::ReflectLlmCall {
            scope: "agent".into(),
            duration_ms: 4,
            started_at_ms: 41,
        });
    response.structured_output = Some(json!({"answer":"example"}).as_object().unwrap().clone());
    assert!(super::wire::reflect_work_bytes(&response, true, true) < hs_core::cpu::CPU_WORK_BYTES);
    let mut large_output = response.clone();
    large_output.structured_output = Some(
        json!({"answer":"x".repeat(hs_core::cpu::CPU_WORK_BYTES)})
            .as_object()
            .unwrap()
            .clone(),
    );
    assert_eq!(
        super::wire::reflect_work_bytes(&large_output, false, false),
        hs_core::cpu::CPU_WORK_BYTES
    );
    response.structured_output_error = Some("example error".into());
    for (based_on, trace) in [(false, false), (true, false), (false, true), (true, true)] {
        assert_eq!(
            old_reflect(&response, based_on, trace),
            wire::reflect(&response, based_on, trace).unwrap()
        );
        for structured in [false, true] {
            assert_output(
                &wire::reflect(&response, based_on, trace).unwrap(),
                &super::wire::reflect(&response, based_on, trace, structured).unwrap(),
                structured,
            );
        }
    }
    let trace_only = ReflectResponse {
        based_on: Some(BasedOn {
            directives: response.based_on.as_ref().unwrap().directives.clone(),
            ..Default::default()
        }),
        ..response.clone()
    };
    assert_eq!(
        old_reflect(&response, false, true),
        wire::reflect(&trace_only, false, true).unwrap()
    );
}

#[test]
fn adaptive_timestamp_cache_preserves_mixed_repeated_and_distinct_times() {
    let mut response = recall_fixture(48);
    for (index, fact) in response.results.iter_mut().skip(8).enumerate() {
        let seconds = i64::try_from(index).unwrap() * 60;
        fact.occurred_start = Some(jiff::Timestamp::from_second(seconds).unwrap());
        fact.mentioned_at = Some(jiff::Timestamp::from_second(seconds + 1_000_000).unwrap());
    }
    let expected = wire::recall(&response, "America/New_York").unwrap();
    assert_output(
        &expected,
        &super::wire::recall(&response, "America/New_York", false).unwrap(),
        false,
    );
}

fn compare(label: &str, count: usize, before: impl Fn() -> Value, after: impl Fn() -> Value) {
    let (old, a) = allocations::measure(&before);
    let (new, b) = allocations::measure(&after);
    assert_eq!(old, new);
    let bytes = old.to_string().len();
    assert_eq!(bytes, new.to_string().len());
    let measure = |f: &dyn Fn() -> Value| {
        let start = Instant::now();
        for _ in 0..count {
            black_box(f());
        }
        start.elapsed()
    };
    let mut old_times = Vec::new();
    let mut new_times = Vec::new();
    for round in 0..5 {
        if round % 2 == 0 {
            old_times.push(measure(&before));
            new_times.push(measure(&after));
        } else {
            new_times.push(measure(&after));
            old_times.push(measure(&before));
        }
    }
    old_times.sort();
    new_times.sort();
    eprintln!(
        "{label} {count} iterations: {:?} -> {:?}; allocations/bytes requested {a:?} -> {b:?}; wire {bytes} bytes",
        old_times[2], new_times[2]
    );
}

#[test]
#[ignore = "release benchmark of direct MCP wire projections"]
fn benchmark_mcp_wire() {
    for count in [1, 100, 500] {
        let response = recall_fixture(count);
        compare(
            &format!("12 recall {count} + sources"),
            50,
            || old_recall(&response),
            || wire::recall(&response, "America/New_York").unwrap(),
        );
        let response = reflect_fixture(count);
        compare(
            &format!("12 reflect {count} with trace and evidence"),
            50,
            || old_reflect(&response, true, true),
            || wire::reflect(&response, true, true).unwrap(),
        );
        let mut trace_only = response.clone();
        let evidence = trace_only.based_on.as_mut().unwrap();
        evidence.memories.clear();
        evidence.mental_models.clear();
        compare(
            &format!("13 trace only {count} (response projection)"),
            50,
            || old_reflect(&response, false, true),
            || wire::reflect(&trace_only, false, true).unwrap(),
        );
    }
    let page = json!({"id":"page","body":"content ".repeat(16384),"markdown":"content ".repeat(16384),"tags":[]});
    compare(
        "12 page body suppression",
        200,
        || {
            let mut response: Value =
                serde_json::from_slice(&serde_json::to_vec(&page).unwrap()).unwrap();
            response.as_object_mut().unwrap().remove("body");
            response
        },
        || json!({"id":page["id"],"markdown":page["markdown"],"tags":page["tags"]}),
    );
}

struct FixtureEmbedder;
#[async_trait::async_trait]
impl Embedder for FixtureEmbedder {
    fn dimension(&self) -> usize {
        3
    }
    async fn embed_documents(&self, texts: &[String]) -> hs_core::Result<Vec<Vec<f32>>> {
        Ok(vec![vec![1., 0., 0.]; texts.len()])
    }
    async fn embed_query(&self, _: &str) -> hs_core::Result<Vec<f32>> {
        Ok(vec![1., 0., 0.])
    }
    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "fixture",
            model: "fixture".into(),
            dimension: 3,
        }
    }
}

async fn fixture(ttl: f64) -> Arc<AppState> {
    fixture_with(ttl, |_| {}).await
}

async fn fixture_with(ttl: f64, configure: impl FnOnce(&mut HindsightConfig)) -> Arc<AppState> {
    let mut config: HindsightConfig =
        serde_json::from_value(json!({"llm":{"provider":"none"},"reranker_provider":"none"}))
            .unwrap();
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("PostgreSQL 18 fixture"));
    config.database_schema = format!("hs_mcp_bench_{}", Uuid::new_v4().simple());
    config.db_pool_min_size = 0;
    config.bank_info_cache_ttl_seconds = ttl;
    config.retain_extraction_mode = "chunks".into();
    config.enable_observations = false;
    config.enable_temporal_retrieval = false;
    config.enable_reranking = false;
    configure(&mut config);
    let config = Arc::new(config);
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let schema = Schema::new(&config.database_schema).unwrap();
    store.migrate(&schema).await.unwrap();
    store.ensure_embedding_dimension(&schema, 3).await.unwrap();
    let engine = Arc::new(
        MemoryEngine::new(store.clone(), config.clone(), Arc::new(FixtureEmbedder)).unwrap(),
    );
    Arc::new(AppState::new(store, engine.clone(), config, engine.config_resolver()).unwrap())
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18"]
async fn direct_retain_shares_http_admission() {
    use crate::contract::AdmissionLane;
    let state = fixture_with(60., |config| {
        config.admission_retain_max_in_flight = 1;
        config.admission_retain_max_wait_ms = 1.;
    })
    .await;
    let (entered, release) = (
        Arc::new(tokio::sync::Notify::new()),
        Arc::new(tokio::sync::Notify::new()),
    );
    let hold = {
        let state = state.clone();
        let entered = entered.clone();
        let release = release.clone();
        tokio::spawn(async move {
            state
                .run_endpoint(Some(AdmissionLane::Retain), async {
                    entered.notify_one();
                    release.notified().await;
                })
                .await
                .unwrap();
        })
    };
    entered.notified().await;
    let server = Server::new(state.clone(), Mode::Multi, None, ToolSet::from_names(None));
    let ctx = RequestContext {
        schema: Some(state.config.database_schema.clone()),
        ..Default::default()
    };
    for id in [ToolId::Retain, ToolId::SyncRetain] {
        let bank = ResolvedBank::resolve(&state, "bench", &ctx).await.unwrap();
        let config = state.resolver.resolve(&bank.bank, &ctx).await.unwrap();
        let result = Box::pin(server.dispatch(
            id,
            CallScope {
                bank,
                config,
                ctx: ctx.derive(|ctx| ctx.cancel = ctx.cancel.child_token()),
            },
            json!({"content":"queued"}).as_object().unwrap().clone(),
            false,
        ))
        .await;
        assert!(matches!(
            result,
            Err(crate::ApiError(hs_core::Error::Overloaded(_)))
        ));
    }
    release.notify_one();
    hold.await.unwrap();
    cleanup(&state).await;
}

async fn cleanup(state: &AppState) {
    state.shutdown().await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(&state.config.database_schema)
    )))
    .execute(state.store.pool())
    .await
    .unwrap();
    state.store.pool().close().await;
}

async fn old_http(router: &Router, ctx: &RequestContext, path: &str) -> Value {
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(path)
                .extension(ForwardedContext(ctx.clone()))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(response.status().is_success(), "{}", response.status());
    serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap()
}

async fn direct(
    server: &Server,
    state: &AppState,
    ctx: &RequestContext,
    id: ToolId,
    args: Value,
) -> Value {
    let bank = ResolvedBank::resolve(state, "bench", ctx).await.unwrap();
    let config = state.resolver.resolve(&bank.bank, ctx).await.unwrap();
    Box::pin(server.dispatch(
        id,
        CallScope {
            bank,
            config,
            ctx: ctx.derive(|ctx| ctx.cancel = ctx.cancel.child_token()),
        },
        args.as_object().unwrap().clone(),
        true,
    ))
    .await
    .unwrap()
    .structured
    .unwrap()
}

#[tokio::test]
#[ignore = "release MCP endpoint and bank-resolution benchmarks, PostgreSQL 18"]
#[allow(clippy::too_many_lines)] // Shared seeded fixture for endpoint and SQL comparisons.
async fn benchmark_mcp_endpoints_and_resolution() {
    type Identity = (String, Uuid, String);
    type Profile = (Option<String>, Value, Option<String>);
    type IdentityProfile = (String, Uuid, String, Option<String>, Value, Option<String>);
    for ttl in [0., 60.] {
        let state = fixture(ttl).await;
        let schema = hs_store::Schema::new(&state.config.database_schema).unwrap();
        let ctx = RequestContext {
            schema: Some(state.config.database_schema.clone()),
            ..Default::default()
        };
        state
            .store
            .ensure_bank(&schema, "bench", &hs_store::BankDefaults::default())
            .await
            .unwrap();
        state.local_executor.execute({
            let engine = state.engine.clone(); let ctx = ctx.clone();
            move || async move {
                let items = (0..100).map(|n| serde_json::from_value(json!({"content":format!("Memory {n} {}","text ".repeat(100)),"document_id":format!("doc-{n}"),"tags":["tag"]})).unwrap()).collect();
                engine.retain_batch("bench", items, hs_engine::retain::RetainOptions::default(), &ctx).await.unwrap();
            }
        }).await.unwrap();
        let router = crate::http::endpoint_router(state.clone(), state.body_limit());
        let server = Server::new(state.clone(), Mode::Multi, None, ToolSet::from_names(None));
        for (id, path, args) in [
            (
                ToolId::ListTags,
                "/v1/default/banks/bench/tags?limit=100",
                json!({"limit":100}),
            ),
            (
                ToolId::ListMemories,
                "/v1/default/banks/bench/memories/list?limit=100",
                json!({"limit":100}),
            ),
            (
                ToolId::GetDocument,
                "/v1/default/banks/bench/documents/doc-0",
                json!({"document_id":"doc-0"}),
            ),
        ] {
            assert_eq!(
                old_http(&router, &ctx, path).await,
                direct(&server, &state, &ctx, id, args.clone()).await
            );
            let mut old = Vec::new();
            let mut new = Vec::new();
            for _ in 0..30 {
                let start = Instant::now();
                // Previous MCP scope resolution + the extra endpoint extraction.
                state.store.resolve_bank(&schema, "bench").await.unwrap();
                state.resolver.resolve("bench", &ctx).await.unwrap();
                black_box(old_http(&router, &ctx, path).await);
                old.push(start.elapsed());
                let start = Instant::now();
                black_box(direct(&server, &state, &ctx, id, args.clone()).await);
                new.push(start.elapsed());
            }
            old.sort();
            new.sort();
            eprintln!("11 {id:?}, ttl {ttl}: {:?} -> {:?}", old[15], new[15]);
        }

        let mut old = Vec::new();
        let mut new = Vec::new();
        for _ in 0..30 {
            let start = Instant::now();
            state.store.resolve_bank(&schema, "bench").await.unwrap();
            state.resolver.resolve("bench", &ctx).await.unwrap();
            let row = state
                .store
                .get_bank(&schema, "bench")
                .await
                .unwrap()
                .unwrap();
            let expected = json!(state.resolver.get_bank_profile(&row, &ctx).await.unwrap());
            old.push(start.elapsed());
            let start = Instant::now();
            let actual = direct(&server, &state, &ctx, ToolId::GetBank, json!({})).await;
            new.push(start.elapsed());
            assert_eq!(actual, expected);
        }
        old.sort();
        new.sort();
        eprintln!(
            "11 narrow GetBank, ttl {ttl}: {:?} -> {:?}",
            old[15], new[15]
        );

        // Same alias, canonical ID, and cross-bank are all evaluated with a large bank directory.
        let banks = schema.qualify("banks");
        let aliases = schema.qualify("bank_aliases");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {banks} (bank_id) SELECT 'bank-'||i FROM generate_series(1,10000) i"
        )))
        .execute(state.store.pool())
        .await
        .unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {aliases} (alias,bank_id) SELECT 'alias-'||i,'bank-'||i FROM generate_series(1,10000) i"))).execute(state.store.pool()).await.unwrap();
        // Collision verifies alias precedence even on legacy data.
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {aliases} (alias,bank_id) VALUES ('bench','bank-3')"
        )))
        .execute(state.store.pool())
        .await
        .unwrap();
        for table in [&banks, &aliases] {
            sqlx::query(sqlx::AssertSqlSafe(format!("ANALYZE {table}")))
                .execute(state.store.pool())
                .await
                .unwrap();
        }
        let baseline = format!(
            "SELECT bank_id,internal_id,kind FROM {banks} WHERE bank_id=coalesce((SELECT bank_id FROM {aliases} WHERE alias=$1),(SELECT bank_id FROM {banks} WHERE bank_id=$1))"
        );
        let reduced = format!(
            "SELECT bank_id,internal_id,kind FROM {banks} WHERE bank_id=coalesce((SELECT bank_id FROM {aliases} WHERE alias=$1),$1)"
        );
        let union = format!(
            "SELECT b.bank_id,b.internal_id,b.kind FROM {aliases} a JOIN {banks} b ON b.bank_id=a.bank_id WHERE a.alias=$1 UNION ALL SELECT b.bank_id,b.internal_id,b.kind FROM {banks} b WHERE b.bank_id=$1 AND NOT EXISTS(SELECT 1 FROM {aliases} WHERE alias=$1)"
        );
        let mut conn = state.store.pool().acquire().await.unwrap();
        for key in ["alias-5000", "bank-5000", "missing", "bench"] {
            let expected =
                sqlx::query_as::<_, (String, Uuid, String)>(sqlx::AssertSqlSafe(baseline.clone()))
                    .bind(key)
                    .fetch_optional(&mut *conn)
                    .await
                    .unwrap();
            let mut timings = Vec::new();
            for query in [&baseline, &reduced, &union] {
                assert_eq!(
                    expected,
                    sqlx::query_as::<_, (String, Uuid, String)>(sqlx::AssertSqlSafe(query.clone()))
                        .bind(key)
                        .fetch_optional(&mut *conn)
                        .await
                        .unwrap()
                );
                let mut times = Vec::new();
                for _ in 0..100 {
                    let start = Instant::now();
                    black_box(
                        sqlx::query_as::<_, (String, Uuid, String)>(sqlx::AssertSqlSafe(
                            query.clone(),
                        ))
                        .bind(key)
                        .fetch_optional(&mut *conn)
                        .await
                        .unwrap(),
                    );
                    times.push(start.elapsed());
                }
                times.sort();
                timings.push(times[50]);
            }
            eprintln!("16 SQL {key}, ttl {ttl} (baseline, fallback id, union): {timings:?}");
        }
        // Compare SQL round trips while retaining canonical identity and row projections.
        // Authorization, cache publication and freshness semantics stay outside these SQL timings.
        let fused_profile = format!(
            "SELECT bank_id,internal_id,kind,name,disposition,mission FROM {banks} WHERE bank_id=coalesce((SELECT bank_id FROM {aliases} WHERE alias=$1),$1)"
        );
        let profile = format!("SELECT name,disposition,mission FROM {banks} WHERE bank_id=$1");
        let fused_config = format!(
            "SELECT bank_id,internal_id,kind,config FROM {banks} WHERE bank_id=coalesce((SELECT bank_id FROM {aliases} WHERE alias=$1),$1)"
        );
        let config = format!("SELECT config FROM {banks} WHERE bank_id=$1");
        for key in ["alias-5000", "bank-5000", "missing", "bench"] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut c = Vec::new();
            let mut d = Vec::new();
            for _ in 0..80 {
                let start = Instant::now();
                let identity = sqlx::query_as::<_, Identity>(sqlx::AssertSqlSafe(reduced.clone()))
                    .bind(key)
                    .fetch_optional(&mut *conn)
                    .await
                    .unwrap();
                let expected = if let Some((id, internal, kind)) = identity {
                    let (name, disposition, mission) =
                        sqlx::query_as::<_, Profile>(sqlx::AssertSqlSafe(profile.clone()))
                            .bind(&id)
                            .fetch_one(&mut *conn)
                            .await
                            .unwrap();
                    Some((id, internal, kind, name, disposition, mission))
                } else {
                    None
                };
                a.push(start.elapsed());
                let start = Instant::now();
                let actual = sqlx::query_as::<_, IdentityProfile>(sqlx::AssertSqlSafe(
                    fused_profile.clone(),
                ))
                .bind(key)
                .fetch_optional(&mut *conn)
                .await
                .unwrap();
                b.push(start.elapsed());
                assert_eq!(expected, actual);
                let start = Instant::now();
                let identity = sqlx::query_as::<_, Identity>(sqlx::AssertSqlSafe(reduced.clone()))
                    .bind(key)
                    .fetch_optional(&mut *conn)
                    .await
                    .unwrap();
                let expected = if let Some((id, internal, kind)) = identity {
                    let raw: Value = sqlx::query_scalar(sqlx::AssertSqlSafe(config.clone()))
                        .bind(&id)
                        .fetch_one(&mut *conn)
                        .await
                        .unwrap();
                    Some((id, internal, kind, raw))
                } else {
                    None
                };
                c.push(start.elapsed());
                let start = Instant::now();
                let actual = sqlx::query_as::<_, (String, Uuid, String, Value)>(
                    sqlx::AssertSqlSafe(fused_config.clone()),
                )
                .bind(key)
                .fetch_optional(&mut *conn)
                .await
                .unwrap();
                d.push(start.elapsed());
                assert_eq!(actual, expected);
            }
            for times in [&mut a, &mut b, &mut c, &mut d] {
                times.sort();
            }
            eprintln!(
                "pass2 12 {key}, ttl {ttl}, profile separate/fused {:?}/{:?}, cold config separate/fused {:?}/{:?}",
                a[40], b[40], c[40], d[40]
            );
        }
        drop(conn);
        for (session, target) in [
            ("alias-5000", "alias-5000"),
            ("alias-5000", "bank-5000"),
            ("alias-5000", "alias-6000"),
        ] {
            let mut old = Vec::new();
            let mut new = Vec::new();
            for _ in 0..50 {
                let start = Instant::now();
                let bank = ResolvedBank::resolve(&state, session, &ctx).await.unwrap();
                let config = state.resolver.resolve(&bank.bank, &ctx).await.unwrap();
                let explicit = ResolvedBank::resolve(&state, target, &ctx).await.unwrap();
                let config = if explicit.bank == bank.bank {
                    config
                } else {
                    state.resolver.resolve(&explicit.bank, &ctx).await.unwrap()
                };
                black_box(
                    state
                        .store
                        .resolve_bank(&schema, &explicit.bank)
                        .await
                        .unwrap(),
                );
                black_box(state.resolver.resolve(&explicit.bank, &ctx).await.unwrap());
                black_box(config);
                old.push(start.elapsed());
                let start = Instant::now();
                let bank = ResolvedBank::resolve(&state, session, &ctx).await.unwrap();
                let config = state.resolver.resolve(&bank.bank, &ctx).await.unwrap();
                let config = if target == session || target == bank.bank {
                    config
                } else {
                    let explicit = ResolvedBank::resolve(&state, target, &ctx).await.unwrap();
                    state.resolver.resolve(&explicit.bank, &ctx).await.unwrap()
                };
                black_box(config);
                new.push(start.elapsed());
            }
            old.sort();
            new.sort();
            eprintln!(
                "16 request scope {session}->{target}, ttl {ttl}: {:?} -> {:?}",
                old[25], new[25]
            );
        }
        cleanup(&state).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "release benchmark of concurrent typed local executor"]
async fn benchmark_mcp_typed_executor() {
    let executor = crate::local::LocalExecutor::new().unwrap();
    let payload = Arc::new(
        json!({"items":(0..100).map(|n|json!({"id":n,"text":"word ".repeat(100)})).collect::<Vec<_>>()}),
    );
    for concurrency in [1, 16, 64] {
        let run = async |typed: bool| {
            let start = Instant::now();
            let mut set = tokio::task::JoinSet::new();
            for _ in 0..concurrency {
                let executor = executor.clone();
                let payload = payload.clone();
                set.spawn(async move {
                    for _ in 0..20 {
                        let value = if typed {
                            executor.execute(move_clone(&payload)).await.unwrap()
                        } else {
                            let data = payload.clone();
                            let response = executor
                                .call(move || async move { Json((*data).clone()).into_response() })
                                .await;
                            serde_json::from_slice(
                                &to_bytes(response.into_body(), usize::MAX).await.unwrap(),
                            )
                            .unwrap()
                        };
                        assert_eq!(&value, &*payload);
                    }
                });
            }
            while let Some(result) = set.join_next().await {
                result.unwrap();
            }
            start.elapsed()
        };
        let mut old: Vec<Duration> = Vec::new();
        let mut new = Vec::new();
        for _ in 0..3 {
            old.push(run(false).await);
            new.push(run(true).await);
        }
        old.sort();
        new.sort();
        eprintln!(
            "17 executor {concurrency} concurrent x20: {:?} -> {:?}",
            old[1], new[1]
        );
    }
    executor.stop().await.unwrap();
}

fn move_clone(data: &Arc<Value>) -> impl FnOnce() -> std::future::Ready<Value> + use<> {
    let data = data.clone();
    move || std::future::ready((*data).clone())
}

#[path = "legacy_wire.rs"]
mod legacy_wire;
use legacy_wire::{compact_recall, compact_reflect};

fn assert_output(expected: &Value, output: &super::ToolOutput, structured: bool) {
    assert_eq!(
        &serde_json::from_str::<Value>(&output.text).unwrap(),
        expected
    );
    assert_eq!(output.structured.as_ref(), structured.then_some(expected));
}

fn compare_owned<T: Clone>(
    label: &str,
    fixture: &T,
    before: impl Fn(T) -> super::ToolOutput,
    after: impl Fn(T) -> super::ToolOutput,
) {
    let (old, a) = allocations::measure(|| before(fixture.clone()));
    let (new, b) = allocations::measure(|| after(fixture.clone()));
    let expected: Value = serde_json::from_str(&old.text).unwrap();
    assert_output(&expected, &new, old.structured.is_some());
    let measure = |f: &dyn Fn(T) -> super::ToolOutput| {
        let mut elapsed = Duration::ZERO;
        for _ in 0..80 {
            let input = fixture.clone();
            let start = Instant::now();
            black_box(f(input));
            elapsed += start.elapsed();
        }
        elapsed
    };
    let mut old_times = Vec::new();
    let mut new_times = Vec::new();
    for round in 0..3 {
        if round % 2 == 0 {
            old_times.push(measure(&before));
            new_times.push(measure(&after));
        } else {
            new_times.push(measure(&after));
            old_times.push(measure(&before));
        }
    }
    old_times.sort();
    new_times.sort();
    eprintln!(
        "pass2 {label}, 80: {:?} -> {:?}; allocations including fixture clone {a:?} -> {b:?}",
        old_times[1], new_times[1]
    );
}

#[test]
#[ignore = "release benchmark of direct text, owned projections and timestamp caching"]
fn benchmark_mcp_pass2_wire() {
    for count in [1, 100, 500] {
        let recall = recall_fixture(count);
        let reflect = reflect_fixture(count);
        for structured in [false, true] {
            compare_owned(
                &format!("10/11 recall {count} structured {structured}"),
                &recall,
                |response| {
                    super::ToolOutput::value(
                        wire::recall(&response, "America/New_York").unwrap(),
                        structured,
                    )
                },
                |response| super::wire::recall(&response, "America/New_York", structured).unwrap(),
            );
            compare_owned(
                &format!("10/11 reflect {count} structured {structured}"),
                &reflect,
                |response| {
                    super::ToolOutput::value(
                        wire::reflect(&response, true, true).unwrap(),
                        structured,
                    )
                },
                |response| super::wire::reflect(&response, true, true, structured).unwrap(),
            );
        }
        let mut unique = recall.clone();
        for (index, fact) in unique
            .results
            .iter_mut()
            .chain(
                unique
                    .source_facts
                    .iter_mut()
                    .flat_map(|facts| facts.values_mut()),
            )
            .enumerate()
        {
            fact.occurred_start =
                Some(jiff::Timestamp::from_second(i64::try_from(index).unwrap() * 60).unwrap());
            fact.mentioned_at = Some(
                jiff::Timestamp::from_second(1_000_000 + i64::try_from(index).unwrap() * 60)
                    .unwrap(),
            );
        }
        for (name, response) in [("repeated", &recall), ("unique", &unique)] {
            compare_owned(
                &format!("16 {count} {name} times"),
                response,
                |response| {
                    super::wire::encode_recall(&response, "America/New_York", false, false).unwrap()
                },
                |response| {
                    super::wire::encode_recall(&response, "America/New_York", false, true).unwrap()
                },
            );
        }
    }
}

#[test]
#[ignore = "release benchmark of exact transformed-body limit"]
fn benchmark_mcp_pass2_body() {
    use std::io::{Result, Write};
    struct Count(usize);
    impl Write for Count {
        fn write(&mut self, bytes: &[u8]) -> Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }
        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
    }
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
        ("oversize", json!({"text":"word ".repeat(400_000)}), 1000),
    ] {
        let args = value.as_object().unwrap();
        let before = || {
            let mut count = Count(0);
            serde_json::to_writer(&mut count, black_box(args)).unwrap();
            count.0 <= limit
        };
        let after = || super::dispatch::check_body_limit(black_box(args), limit).is_ok();
        assert_eq!(before(), after());
        for (label, f) in [
            ("old", &before as &dyn Fn() -> bool),
            ("new", &after as &dyn Fn() -> bool),
        ] {
            let mut times = Vec::new();
            for _ in 0..3 {
                let start = Instant::now();
                for _ in 0..100 {
                    black_box(f());
                }
                times.push(start.elapsed());
            }
            times.sort();
            eprintln!("pass2 15 {name} {label} 100 {:?}", times[1]);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "release benchmark of bounded CPU encoding and validation"]
async fn benchmark_mcp_pass2_cpu() {
    use tokio::sync::Semaphore;
    let slots = Arc::new(Semaphore::new(4));
    for count in [1, 500] {
        for concurrency in [1, 16, 64] {
            let fixture = recall_fixture(count);
            for bounded in [false, true] {
                let mut delays = Vec::new();
                let mut totals = Vec::new();
                for _ in 0..3 {
                    let mut set = tokio::task::JoinSet::new();
                    let start = Instant::now();
                    let inputs = vec![fixture.clone(); concurrency];
                    let barrier = Arc::new(tokio::sync::Barrier::new(concurrency + 1));
                    for input in inputs {
                        let barrier = barrier.clone();
                        let slots = slots.clone();
                        set.spawn(async move {
                            barrier.wait().await;
                            let bytes = super::wire::recall_work_bytes(&input);
                            let work = move || {
                                super::wire::recall(&input, "America/New_York", false).unwrap()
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
                    "pass2 17 recall {count} concurrency {concurrency} bounded {bounded}: batch {:?}, tick p95 {p95:?} p99 {p99:?}",
                    totals[1]
                );
            }
        }
    }
    let definition = super::catalog::definition(Mode::Multi, ToolId::Reflect).unwrap();
    let args = json!({"query":"question","response_schema":{"type":"object","properties":(0..10_000).map(|n|(format!("key{n}"),json!({"type":"string","description":"word ".repeat(20)}))).collect::<serde_json::Map<_,_>>()}}).as_object().unwrap().clone();
    let expected = definition.arguments(args.clone()).unwrap();
    for bounded in [false, true] {
        let mut times = Vec::new();
        for _ in 0..30 {
            let args = args.clone();
            let start = Instant::now();
            let work = move || definition.arguments(args).unwrap();
            let result = if bounded {
                hs_core::cpu::bounded_cpu_if_large(&slots, hs_core::cpu::CPU_WORK_BYTES, work)
                    .await
                    .unwrap()
            } else {
                work()
            };
            times.push(start.elapsed());
            assert_eq!(expected, result);
        }
        times.sort();
        eprintln!(
            "pass2 17 large validation bounded {bounded} median {:?}",
            times[15]
        );
    }
}

#[path = "pass3_bench.rs"]
mod third;

#[tokio::test]
#[ignore = "release benchmark, PostgreSQL 18"]
async fn doc13_pass3_benchmark_retain_config_reuse() {
    use hs_store::BankDefaults;
    for ttl in [0., 60.] {
        let state = fixture(ttl).await;
        let ctx = RequestContext {
            schema: Some(state.config.database_schema.clone()),
            ..Default::default()
        };
        let schema = Schema::new(&state.config.database_schema).unwrap();
        state
            .store
            .ensure_bank(&schema, "bench", &BankDefaults::default())
            .await
            .unwrap();
        let mut samples = [vec![], vec![]];
        for round in 0..7 {
            for new in [round % 2 == 0, round % 2 != 0] {
                let start = std::time::Instant::now();
                for _ in 0..100 {
                    let config = state.resolver.resolve("bench", &ctx).await.unwrap();
                    let retained = if new && state.resolver.can_reuse_effective_config() {
                        config.clone()
                    } else {
                        state.resolver.resolve("bench", &ctx).await.unwrap()
                    };
                    assert_eq!(
                        std::hint::black_box(retained.retain_batch_tokens),
                        config.retain_batch_tokens
                    );
                }
                samples[usize::from(new)].push(start.elapsed());
            }
        }
        for sample in &mut samples {
            sample.sort_unstable();
        }
        eprintln!(
            "doc13 pass3 13 100 MCP config resolutions ttl={ttl}: {:?} -> {:?}",
            samples[0][3], samples[1][3]
        );
        cleanup(&state).await;
    }
}
