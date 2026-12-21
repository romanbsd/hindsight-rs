use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use hs_core::{
    Error, RequestContext, Result,
    config::HindsightConfig,
    types::{FactType, LinkType, TagsMatch},
};
use hs_engine::{
    MemoryEngine,
    recall::{RecallRequest, Reranking},
    retain::{RetainItem, RetainOptions},
};
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{BankDefaults, NewEntity, NewLink, NewUnit, PgStore, Schema, Vector};
use serde_json::{Value, json};
use uuid::Uuid;
use wiremock::{
    Mock, MockServer, Request, ResponseTemplate,
    matchers::{method, path},
};

#[derive(Default)]
struct Embeddings(AtomicUsize);
#[async_trait::async_trait]
impl Embedder for Embeddings {
    fn dimension(&self) -> usize {
        3
    }
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(vec![vec![1.0, 0.0, 0.0]; texts.len()])
    }
    async fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(vec![1.0, 0.0, 0.0])
    }
    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "fixture",
            model: "fixture".into(),
            dimension: 3,
        }
    }
}

async fn fixture(settings: Value) -> (MemoryEngine, Arc<PgStore>, Arc<Embeddings>, RequestContext) {
    let mut config: HindsightConfig = serde_json::from_value(settings).unwrap();
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("set HINDSIGHT_STORAGE_TEST_URL"));
    config.db_pool_min_size = 0;
    config.db_pool_max_size = 8;
    config.vector_index_min_rows = 0;
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let schema = format!("hs_recall_{}", Uuid::new_v4().simple());
    let name = Schema::new(&schema).unwrap();
    store.migrate(&name).await.unwrap();
    store.ensure_embedding_dimension(&name, 3).await.unwrap();
    let embedder = Arc::new(Embeddings::default());
    let engine = MemoryEngine::new(store.clone(), Arc::new(config), embedder.clone()).unwrap();
    let ctx = RequestContext {
        schema: Some(schema),
        ..Default::default()
    };
    (engine, store, embedder, ctx)
}

fn request(value: Value) -> RecallRequest {
    serde_json::from_value(value).unwrap()
}

fn fact(text: &str, embedding: Vec<f32>, date: &str, tags: &[&str]) -> NewUnit {
    let mut fact = NewUnit::new(text.into(), FactType::World);
    fact.embedding = Some(Vector::from(embedding));
    fact.occurred_start = Some(date.parse().unwrap());
    fact.tags = tags.iter().map(|s| (*s).to_owned()).collect();
    fact
}

async fn seed(store: &PgStore, s: &Schema<'_>, facts: &[NewUnit]) -> Vec<Uuid> {
    store
        .ensure_bank(s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    store
        .with_bank_commit(s, "bank", async |tx| {
            store.insert_facts_batch(tx, s, "bank", facts).await
        })
        .await
        .unwrap()
}

async fn clean(store: &PgStore, s: &Schema<'_>) {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(s.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
async fn hybrid_arms_temporal_spreading_fuzzy_tags_and_stage_floors() {
    let (engine,store,embedder,ctx)=fixture(json!({"llm":{"provider":"none"},"reranker_provider":"rrf","recency_alpha":0.0,"recall_trace_reranker_provider":true})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let ids = seed_hybrid(&store, &s).await;
    let req = request(
        json!({"query":"compiler","query_timestamp":"2025-01-15T00:00:00Z",
       "temporal_window":{"start":"2025-01-10T00:00:00Z","end":"2025-01-11T00:00:00Z"},
       "tag_groups":[{"tags":["name:typescropt"],"resolve":"fuzzy","match":"any_strict"}],
       "min_scores":{"semantic":0.9},"trace":true}),
    );
    let response = engine.recall("bank", req.clone(), &ctx).await.unwrap();
    let actual: Vec<_> = response.results.iter().map(|r| r.id).collect();
    assert!(ids[..5].iter().all(|id| actual.contains(id)), "{actual:?}");
    assert!(!actual.contains(&ids[5]));
    let scores = |index| {
        response
            .results
            .iter()
            .find(|r| r.id == ids[index])
            .unwrap()
            .scores
            .unwrap()
    };
    assert!(scores(0).semantic.unwrap() > 0.9);
    assert!(scores(2).keyword.unwrap() > 0.0);
    for index in [1, 3, 4] {
        assert!(scores(index).semantic.is_none() && scores(index).keyword.is_none());
    }
    assert!(scores(0).reranker.is_none());
    assert_eq!(response.trace.unwrap()["reranker_provider"], "rrf");
    let mut high = req.clone();
    high.min_scores.as_mut().unwrap().r#final = Some(2.0);
    assert!(
        engine
            .recall("bank", high, &ctx)
            .await
            .unwrap()
            .results
            .is_empty()
    );
    let mut internal = req.clone();
    internal.reranking = Reranking::Interleave;
    let interleaved = engine.recall("bank", internal.clone(), &ctx).await.unwrap();
    assert_eq!(interleaved.results[0].id, ids[0]);
    assert!(interleaved.results[0].scores.unwrap().r#final > 1.0);
    internal.reranking = Reranking::Rrf;
    assert_eq!(
        engine.recall("bank", internal, &ctx).await.unwrap().results[0].id,
        ids[0]
    );
    let mut no_words = req;
    no_words.query = "!?".into();
    let previous = embedder.0.load(Ordering::Relaxed);
    assert!(
        engine
            .recall("bank", no_words, &ctx)
            .await
            .unwrap()
            .results
            .is_empty()
    );
    assert_eq!(previous, embedder.0.load(Ordering::Relaxed));
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
async fn observation_provenance_chunks_and_document_tags_have_independent_budgets() {
    let (engine, store, _, ctx) = fixture(
        json!({"llm":{"provider":"none"},"retain_extraction_mode":"chunks",
        "enable_temporal_retrieval":false,"reranker_provider":"rrf"}),
    )
    .await;
    let s = Schema::from_context(&ctx).unwrap();
    let retained = engine
        .retain_batch(
            "bank",
            vec![serde_json::from_value::<RetainItem>(json!({
      "content":"Compiler facts about Alice and Rust.","document_id":"doc","tags":["team"],
      "entities":[{"text":"Alice"}],"timestamp":"2025-01-01T00:00:00Z"
    })).unwrap()],
            RetainOptions::default(),
            &ctx,
        )
        .await
        .unwrap();
    let source = retained.unit_ids[0][0];
    let mut observation = NewUnit::new("Alice uses Rust compiler.".into(), FactType::Observation);
    observation.embedding = Some(Vector::from(vec![1.0, 0.0, 0.0]));
    observation.source_memory_ids = vec![source];
    observation.tags = vec!["team".into()];
    let obs = store
        .with_bank_commit(&s, "bank", async |tx| {
            store.insert_observation(tx, &s, "bank", &observation).await
        })
        .await
        .unwrap();
    let mut req = request(json!({"query":"compiler","prefer_observations":true,
        "tags":["team"],"tags_match":"any_strict","include":{"chunks":{"max_tokens":3},"source_facts":{"max_tokens":0}}}));
    let response = engine.recall("bank", req.clone(), &ctx).await.unwrap();
    assert_eq!(response.results.len(), 1);
    assert_eq!(response.results[0].id, obs);
    assert_eq!(response.results[0].source_fact_ids, Some(vec![source]));
    assert_eq!(response.results[0].proof_count, Some(1));
    assert_eq!(response.source_facts_truncated, Some(true));
    assert!(response.source_facts.unwrap().is_empty());
    // Tag visibility is checked against documents, independently of individual facts.
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET tags=ARRAY['private'] WHERE id='doc'",
        s.qualify("documents")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    assert!(
        engine
            .recall("bank", req.clone(), &ctx)
            .await
            .unwrap()
            .chunks
            .unwrap()
            .is_empty()
    );
    req.tags_match = TagsMatch::Any;
    req.tags = None;
    req.max_tokens = 0;
    let response = engine.recall("bank", req.clone(), &ctx).await.unwrap();
    assert!(response.results.is_empty());
    let chunks = response.chunks.unwrap();
    assert_eq!(chunks.len(), 1);
    assert!(chunks.values().next().unwrap().truncated);
    req.max_tokens = 4096;
    req.include
        .source_facts
        .as_mut()
        .unwrap()
        .max_tokens_per_observation = 100;
    let response = engine.recall("bank", req.clone(), &ctx).await.unwrap();
    assert_eq!(response.source_facts_truncated, Some(false));
    assert_eq!(
        response.source_facts.unwrap()[&source].text,
        "Compiler facts about Alice and Rust."
    );
    req.prefer_observations = Some(false);
    let response = engine.recall("bank", req, &ctx).await.unwrap();
    let returned = response
        .results
        .iter()
        .find(|fact| fact.id == source)
        .unwrap();
    let provenance = &response.source_facts.unwrap()[&source];
    assert_eq!(returned.text, provenance.text);
    assert!(returned.scores.is_some());
    assert!(provenance.scores.is_none());
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
async fn large_observation_provenance_selects_payloads_after_budgeting() {
    let (engine, store, _, ctx) = fixture(
        json!({"llm":{"provider":"none"},"enable_temporal_retrieval":false,
        "enable_graph_retrieval":false,"enable_text_search":false,"reranker_provider":"rrf"}),
    )
    .await;
    let s = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let units = s.qualify("memory_units");
    let ids: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("WITH inserted AS (INSERT INTO {units}(id,bank_id,text,fact_type,metadata)
        SELECT md5('source'||n)::uuid,'bank',CASE WHEN n=2 THEN 'tea' WHEN n=3 THEN '' ELSE repeat('evidence ',100) END,'world',jsonb_build_object('n',n)
        FROM generate_series(1,300) n RETURNING id) SELECT id FROM inserted JOIN generate_series(1,300) n ON id=md5('source'||n)::uuid ORDER BY n")))
        .fetch_all(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {}(bank_id,id) VALUES ('bank','doc')",
        s.qualify("documents")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {}(bank_id,document_id,chunk_id,chunk_index,chunk_text) VALUES ('bank','doc','source-chunk',0,'independent chunk')", s.qualify("chunks")))).execute(store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {units} SET chunk_id='source-chunk',document_id='doc' WHERE id=$1"
    )))
    .bind(ids[0])
    .execute(store.pool())
    .await
    .unwrap();
    let observations: Vec<Uuid> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {units}(bank_id,text,fact_type,embedding,source_memory_ids,proof_count)
        SELECT 'bank','tea evidence '||n,'observation','[1,0,0]'::public.vector,$1,300
        FROM generate_series(1,2) n RETURNING id"
    )))
    .bind(&ids)
    .fetch_all(store.pool())
    .await
    .unwrap();
    for options in [
        json!({"max_tokens":2}),
        json!({"max_tokens":0,"max_tokens_per_observation":2}),
    ] {
        let mut req = request(
            json!({"query":"tea", "types":["observation"],"include":{"source_facts":options,"chunks":{"max_tokens":8}}}),
        );
        req.query_embedding = Some(vec![1.0, 0.0, 0.0]);
        let result = engine.recall("bank", req, &ctx).await.unwrap();
        assert_eq!(result.results.len(), 2);
        for fact in &result.results {
            assert!(observations.contains(&fact.id));
            assert_eq!(fact.source_fact_ids.as_deref(), Some(ids.as_slice()));
        }
        assert_eq!(result.source_facts_truncated, Some(true));
        let sources = result.source_facts.unwrap();
        assert_eq!(sources.len(), 2);
        assert_eq!(sources[&ids[1]].text, "tea");
        assert_eq!(sources[&ids[1]].metadata["n"], 2);
        assert_eq!(sources[&ids[2]].text, "");
        assert_eq!(
            result.chunks.unwrap()["source-chunk"].text,
            "independent chunk"
        );
    }
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
async fn large_chunk_recall_preserves_rank_order_and_independent_fact_budget() {
    let (engine, store, embedder, ctx) = fixture(json!({"llm":{"provider":"none"},"enable_temporal_retrieval":false,
        "enable_graph_retrieval":false,"enable_text_search":false,"reranker_provider":"rrf","recency_alpha":0.0})).await;
    let s = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {}(id,bank_id) VALUES ('doc','bank')",
        s.qualify("documents")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {}(chunk_id,document_id,bank_id,chunk_index,chunk_text)
        SELECT 'chunk'||n,'doc','bank',n,repeat('Compiler information '||n||'。 ',400)
        FROM generate_series(1,80) n",
        s.qualify("chunks")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {}(bank_id,document_id,chunk_id,text,fact_type,embedding)
        SELECT 'bank','doc','chunk'||n,'fact '||n,'world','[1,0,0]'::public.vector
        FROM generate_series(1,80) n",
        s.qualify("memory_units")
    )))
    .execute(store.pool())
    .await
    .unwrap();
    let mut req = request(json!({"query":"compiler","types":["world"],"max_tokens":4096}));
    req.query_embedding = Some(vec![1.0, 0.0, 0.0]);
    let all = engine.recall("bank", req.clone(), &ctx).await.unwrap();
    assert_eq!(all.results.len(), 80);
    let first_chunk = all.results[0].chunk_id.as_ref().unwrap();
    req.max_tokens = 0;
    req.include.chunks = Some(hs_engine::recall::ChunkIncludeOptions { max_tokens: 5 });
    let response = engine.recall("bank", req, &ctx).await.unwrap();
    assert!(response.results.is_empty());
    let chunks = response.chunks.unwrap();
    assert_eq!(chunks.len(), 1);
    let chunk = &chunks[first_chunk];
    assert!(chunk.truncated);
    assert!(hs_core::tokens::Encoding::O200kBase.count(&chunk.text) <= 5);
    assert_eq!(embedder.0.load(Ordering::Relaxed), 0);
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector and loopback provider"]
async fn decision_rank_prune_and_dedup_honor_request_overrides() {
    let provider = MockServer::start().await;
    let prefixes = std::sync::Mutex::new(std::collections::HashMap::<&str, String>::new());
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(move |request: &Request| {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            assert!(body["state"].as_str().unwrap().contains("Current date:"));
            let answers: serde_json::Map<_, _> = body["questions"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(key, question)| {
                    let label = |text: &str| {
                        if text.contains("first") {
                            "first"
                        } else if text.contains("duplicate") {
                            "duplicate"
                        } else {
                            "unrelated"
                        }
                    };
                    let score = if key.starts_with('r') {
                        let prefixes = prefixes.lock().unwrap();
                        for field in ["memory_a", "memory_b"] {
                            let prefix = question["instructions"][field].as_str().unwrap();
                            assert_eq!(prefixes[label(prefix)], prefix);
                        }
                        0.9
                    } else {
                        let prefix = question["instructions"]["memory"].as_str().unwrap();
                        let count = hs_core::tokens::Encoding::O200kBase.count(prefix);
                        assert!((1000..=1024).contains(&count));
                        let label = label(prefix);
                        prefixes.lock().unwrap().insert(label, prefix.to_owned());
                        match label {
                            "first" => 0.95,
                            "duplicate" => 0.9,
                            _ => 0.1,
                        }
                    };
                    (key.clone(), json!({"noul":score}))
                })
                .collect();
            ResponseTemplate::new(200).set_body_json(
                json!({"answers":answers,"usage":{"input_tokens":1,"output_tokens":1}}),
            )
        })
        .expect(2)
        .mount(&provider)
        .await;
    let (engine,store,_,ctx)=fixture(json!({"llm":{"provider":"none"},"enable_temporal_retrieval":false,
       "decision_model_provider":"typesafe","decision_model_api_key":"fixture","decision_model_base_url":provider.uri(),
       "decision_model_max_request_tokens":4096,"reranker_provider":"rrf"})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let ids = seed(
        &store,
        &s,
        &[
            fact(
                &"first compiler fact ".repeat(600),
                vec![1.0, 0.0, 0.0],
                "2025-01-01T00:00:00Z",
                &[],
            ),
            fact(
                &"duplicate compiler fact ".repeat(600),
                vec![1.0, 0.0, 0.0],
                "2025-01-01T00:00:00Z",
                &[],
            ),
            fact(
                &"unrelated compiler fact ".repeat(600),
                vec![1.0, 0.0, 0.0],
                "2025-01-01T00:00:00Z",
                &[],
            ),
        ],
    )
    .await;
    let req = request(json!({"query":"compiler","rerank":{"prune":true,"dedup":true}}));
    let response = engine.recall("bank", req.clone(), &ctx).await.unwrap();
    assert_eq!(response.results.len(), 1);
    assert_eq!(response.results[0].id, ids[0]);
    assert!(response.results[0].scores.unwrap().reranker.is_none());
    let mut rejected = req;
    rejected.min_scores = Some(hs_engine::recall::MinScores {
        reranker: Some(0.5),
        ..Default::default()
    });
    assert!(matches!(
        engine.recall("bank", rejected, &ctx).await,
        Err(Error::BadRequest(_))
    ));
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector and loopback provider"]
async fn large_pruned_decision_pool_deduplicates_only_survivors() {
    use std::sync::atomic::AtomicBool;
    let provider = MockServer::start().await;
    let rank_count = Arc::new(AtomicUsize::new(0));
    let repeat_count = Arc::new(AtomicUsize::new(0));
    let single = Arc::new(AtomicBool::new(false));
    let (ranked, repeats, one) = (rank_count.clone(), repeat_count.clone(), single.clone());
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(move |request: &Request| {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            let answers: serde_json::Map<_, _> = body["questions"]
                .as_object()
                .unwrap()
                .keys()
                .map(|key| {
                    let score = if key.starts_with('r') {
                        repeats.fetch_add(1, Ordering::Relaxed);
                        0.0
                    } else {
                        ranked.fetch_add(1, Ordering::Relaxed);
                        if key == "m0" || (!one.load(Ordering::Relaxed) && key == "m1") {
                            1.0
                        } else {
                            0.01
                        }
                    };
                    (key.clone(), json!({"noul":score}))
                })
                .collect();
            ResponseTemplate::new(200).set_body_json(
                json!({"answers":answers,"usage":{"input_tokens":1,"output_tokens":1}}),
            )
        })
        .mount(&provider)
        .await;
    let (engine,store,_,ctx)=fixture(json!({"llm":{"provider":"none"},"enable_temporal_retrieval":false,
        "enable_graph_retrieval":false,"enable_text_search":false,"decision_model_provider":"typesafe",
        "decision_model_api_key":"fixture","decision_model_base_url":provider.uri(),
        "recall_budget_fixed_high":1500,"reranker_max_candidates":1300,"reranker_provider":"rrf"})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let facts: Vec<_> = (0..1200)
        .map(|index| {
            fact(
                &format!("compiler fact {index}"),
                vec![1.0, 0.0, 0.0],
                "2025-01-01T00:00:00Z",
                &[],
            )
        })
        .collect();
    seed(&store, &s, &facts).await;
    // Exercise the large exact candidate pool independently of ANN scan limits.
    let bank = store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap()
        .0;
    let index = s.qualify(&hs_store::bank_index_name(
        FactType::World,
        bank.internal_id,
    ));
    sqlx::query(sqlx::AssertSqlSafe(format!("DROP INDEX IF EXISTS {index}")))
        .execute(store.pool())
        .await
        .unwrap();
    let req = request(
        json!({"query":"compiler","budget":"high","types":["world"],"rerank":{"prune":true,"dedup":true}}),
    );
    let result = engine.recall("bank", req.clone(), &ctx).await.unwrap();
    assert_eq!(rank_count.load(Ordering::Relaxed), 1200);
    assert_eq!(result.results.len(), 2);
    assert_eq!(repeat_count.load(Ordering::Relaxed), 1);
    single.store(true, Ordering::Relaxed);
    let result = engine.recall("bank", req, &ctx).await.unwrap();
    assert_eq!(result.results.len(), 1);
    assert_eq!(repeat_count.load(Ordering::Relaxed), 1);
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
async fn capped_completed_arms_respect_global_candidate_limit() {
    let (engine, store, _, ctx) =
        fixture(json!({"llm":{"provider":"none"},"reranker_provider":"rrf",
        "recall_max_candidates_per_source":1,"recency_alpha":0.0}))
        .await;
    let s = Schema::from_context(&ctx).unwrap();
    seed_hybrid(&store, &s).await;
    let req = request(
        json!({"query":"compiler","query_timestamp":"2025-01-15T00:00:00Z",
        "temporal_window":{"start":"2025-01-10T00:00:00Z","end":"2025-01-11T00:00:00Z"},
        "min_scores":{"semantic":0.9},"trace":true}),
    );
    let response = engine.recall("bank", req, &ctx).await.unwrap();
    let count = response.trace.unwrap()["candidate_count"].as_u64().unwrap();
    assert!((1..=4).contains(&count));
    assert_ne!(response.results.len(), 0);
    clean(&store, &s).await;
}

async fn seed_hybrid(store: &PgStore, s: &Schema<'_>) -> Vec<Uuid> {
    let mut span = fact(
        "Calendar span",
        vec![0.2, 0.98, 0.0],
        "2025-01-01T00:00:00Z",
        &["name:typescript"],
    );
    span.occurred_end = Some("2025-02-01T00:00:00Z".parse().unwrap());
    let ids = seed(
        store,
        s,
        &[
            fact(
                "Rust compiler",
                vec![1.0, 0.0, 0.0],
                "2024-01-01T00:00:00Z",
                &["name:typescript"],
            ),
            fact(
                "linked detail",
                vec![0.0, 1.0, 0.0],
                "2024-01-01T00:00:00Z",
                &["name:typescript"],
            ),
            fact(
                "compiler diagnostics",
                vec![0.0, 1.0, 0.0],
                "2024-01-01T00:00:00Z",
                &["name:typescript"],
            ),
            span,
            fact(
                "later account",
                vec![0.2, 0.98, 0.0],
                "2025-02-04T00:00:00Z",
                &["name:typescript"],
            ),
            fact(
                "compiler private",
                vec![1.0, 0.0, 0.0],
                "2025-01-10T00:00:00Z",
                &["scope:typescript"],
            ),
        ],
    )
    .await;
    store
        .with_bank_commit(s, "bank", async |tx| {
            store
                .insert_links(
                    tx,
                    s,
                    &[
                        NewLink {
                            from_unit_id: ids[0],
                            to_unit_id: ids[1],
                            link_type: LinkType::Causes,
                            entity_id: None,
                            weight: 0.8,
                        },
                        NewLink {
                            from_unit_id: ids[3],
                            to_unit_id: ids[4],
                            link_type: LinkType::Temporal,
                            entity_id: None,
                            weight: 0.8,
                        },
                    ],
                )
                .await
        })
        .await
        .unwrap();
    ids
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
async fn observation_graph_crosses_shared_source_entities() {
    let (engine, store, _, ctx) = fixture(
        json!({"llm":{"provider":"none"},"enable_temporal_retrieval":false,
        "enable_text_search":false,"reranker_provider":"rrf"}),
    )
    .await;
    let s = Schema::from_context(&ctx).unwrap();
    store
        .ensure_bank(&s, "bank", &BankDefaults::default())
        .await
        .unwrap();
    let ids = store
        .with_bank_commit(&s, "bank", async |tx| {
            let entity = store
                .insert_entities(
                    tx,
                    &s,
                    "bank",
                    &[NewEntity {
                        canonical_name: "Alice".into(),
                        metadata: serde_json::Map::new(),
                        label: false,
                    }],
                )
                .await?[0];
            let mut source_a = fact(
                "Alice's first source",
                vec![1.0, 0.0, 0.0],
                "2025-01-01T00:00:00Z",
                &[],
            );
            let mut source_b = fact(
                "Alice's second source",
                vec![0.0, 1.0, 0.0],
                "2025-01-01T00:00:00Z",
                &[],
            );
            source_a.entity_ids = vec![entity];
            source_b.entity_ids = vec![entity];
            let sources = store
                .insert_facts_batch(tx, &s, "bank", &[source_a, source_b])
                .await?;
            let mut a = NewUnit::new("first observation".into(), FactType::Observation);
            let mut b = NewUnit::new("related observation".into(), FactType::Observation);
            a.embedding = Some(Vector::from(vec![1.0, 0.0, 0.0]));
            b.embedding = Some(Vector::from(vec![0.0, 1.0, 0.0]));
            a.source_memory_ids = vec![sources[0]];
            b.source_memory_ids = vec![sources[1]];
            Ok([
                store.insert_observation(tx, &s, "bank", &a).await?,
                store.insert_observation(tx, &s, "bank", &b).await?,
            ])
        })
        .await
        .unwrap();
    let result = engine
        .recall(
            "bank",
            request(json!({"query":"Alice","types":["observation"]})),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(result.results.iter().map(|r| r.id).collect::<Vec<_>>(), ids);
    assert!(result.results[1].scores.unwrap().semantic.is_none());
    assert_eq!(
        result.results[1].entities.as_deref(),
        Some(&["Alice".to_owned()][..])
    );
    assert_eq!(result.entities.unwrap()["Alice"].observations.len(), 0);
    clean(&store, &s).await;
}

// Run separately with TEXT2DATE_WEIGHTS or the pinned cache. CI's offline database
// fixtures cover explicit windows and leave model weight installation to Doc 04.
#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector and pinned text2date weights"]
async fn native_temporal_recall() {
    let (engine, store, _, ctx) =
        fixture(json!({"llm":{"provider":"none"},"enable_text_search":false,
       "enable_graph_retrieval":false,"reranker_provider":"rrf","semantic_min_similarity":0.9}))
        .await;
    let s = Schema::from_context(&ctx).unwrap();
    let ids = seed(
        &store,
        &s,
        &[
            fact(
                "temporal match",
                vec![0.2, 0.98, 0.0],
                "2024-02-28T10:00:00Z",
                &[],
            ),
            fact(
                "other day",
                vec![0.2, 0.98, 0.0],
                "2024-02-27T10:00:00Z",
                &[],
            ),
        ],
    )
    .await;
    let result = engine
        .recall(
            "bank",
            request(json!({"query":"yesterday","query_timestamp":"2024-02-29T01:00:00+02:00"})),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(
        result.results.iter().map(|r| r.id).collect::<Vec<_>>(),
        vec![ids[0]]
    );
    clean(&store, &s).await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector and loopback provider"]
async fn cross_encoder_scores_and_decision_error_fallback() {
    let provider = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(403))
        .expect(1)
        .mount(&provider)
        .await;
    Mock::given(method("POST")).and(path("/rerank")).respond_with(|request:&Request| {
        let body:Value=serde_json::from_slice(&request.body).unwrap();
        let results:Vec<_>=body["documents"].as_array().unwrap().iter().enumerate().map(|(index,doc)| {
            let doc=doc.as_str().unwrap();
            json!({"index":index,"relevance_score":if doc.contains("relevant"){0.9}else{0.2}})
        }).collect();
        ResponseTemplate::new(200).set_body_json(json!({"results":results}))
    }).expect(1).mount(&provider).await;
    let (engine,store,_,ctx)=fixture(json!({"llm":{"provider":"none"},"enable_temporal_retrieval":false,
        "decision_model_provider":"typesafe","decision_model_api_key":"fixture","decision_model_base_url":provider.uri(),
        "recall_decision_model_fallback":true,"reranker_provider":"cohere","reranker_cohere_api_key":"fixture",
        "reranker_cohere_base_url":format!("{}/rerank",provider.uri()),"recall_trace_reranker_provider":true})).await;
    let s = Schema::from_context(&ctx).unwrap();
    let ids = seed(
        &store,
        &s,
        &[
            fact(
                "relevant compiler fact",
                vec![1.0, 0.0, 0.0],
                "2025-01-01T00:00:00Z",
                &[],
            ),
            fact(
                "other compiler fact",
                vec![1.0, 0.0, 0.0],
                "2025-01-01T00:00:00Z",
                &[],
            ),
        ],
    )
    .await;
    let result = engine
        .recall(
            "bank",
            request(json!({"query":"compiler","trace":true,"min_scores":{"final":0.5}})),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(
        result.results.iter().map(|r| r.id).collect::<Vec<_>>(),
        vec![ids[0]]
    );
    assert!(result.results[0].scores.unwrap().reranker.unwrap() > 0.8);
    assert_eq!(result.trace.unwrap()["reranker_provider"], "cohere");
    clean(&store, &s).await;
}
