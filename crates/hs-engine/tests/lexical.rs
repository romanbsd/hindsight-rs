use hs_core::{RequestContext, config::HindsightConfig};
use hs_engine::{MemoryEngine, retain::RetainOptions};
use hs_models::embed::Embedder;
use hs_store::{PgStore, Schema};
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;
use uuid::Uuid;

#[path = "support/lexical.rs"]
mod support;
use support::LexicalEmbedder;

#[derive(Deserialize)]
struct Fixture {
    text: String,
    embedding: Vec<f64>,
}

#[tokio::test]
async fn lexical_embedder_matches_python_system_stub() {
    let embedder = LexicalEmbedder;
    let golden: Vec<Fixture> =
        serde_json::from_str(include_str!("golden/lexical_embeddings.json")).unwrap();
    let texts: Vec<_> = golden.iter().map(|row| row.text.clone()).collect();
    let docs = embedder.embed_documents(&texts).await.unwrap();
    for (actual, row) in docs.iter().zip(golden) {
        assert_eq!(actual.len(), 384);
        assert_eq!(embedder.embed_query(&row.text).await.unwrap(), *actual);
        for (actual, expected) in actual.iter().zip(row.embedding) {
            assert!((f64::from(*actual) - expected).abs() < 1e-7, "{}", row.text);
        }
    }
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18"]
async fn lexical_stub_retain_and_recall_ranks_english_and_cjk() {
    let mut config: HindsightConfig = serde_json::from_value(json!({
        "llm":{"provider":"none"},
        "retain_extraction_mode":"chunks",
        "enable_observations":false,
        "enable_graph_retrieval":false,
        "enable_temporal_retrieval":false,
        "enable_text_search":false,
        "reranker_provider":"rrf",
        "recency_alpha":0.0,
    }))
    .unwrap();
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("set HINDSIGHT_STORAGE_TEST_URL"));
    config.db_pool_min_size = 0;
    config.db_pool_max_size = 8;
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let name = format!("hs_lexical_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    let embedder = Arc::new(LexicalEmbedder);
    store
        .ensure_embedding_dimension(&schema, embedder.dimension())
        .await
        .unwrap();
    let engine = MemoryEngine::new(store.clone(), Arc::new(config), embedder).unwrap();
    let ctx = RequestContext::internal(name.clone());
    let items = serde_json::from_value(json!([
        {"document_id":"europe","content":"Alice moved to Berlin"},
        {"document_id":"music","content":"Bob plays cello professionally"},
        {"document_id":"tokyo","content":"東京の庭園 神社"},
    ]))
    .unwrap();
    let retained = engine
        .retain_batch("bank", items, RetainOptions::default(), &ctx)
        .await
        .unwrap();
    assert!(retained.unit_ids.iter().all(|ids| !ids.is_empty()));
    for (query, expected) in [
        ("Alice Berlin", "Alice moved to Berlin"),
        ("東京 庭園", "東京の庭園 神社"),
    ] {
        let recall = engine
            .recall(
                "bank",
                serde_json::from_value(json!({"query":query,"max_tokens":512})).unwrap(),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(recall.results[0].text, expected);
    }
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(&name)
    )))
    .execute(store.pool())
    .await
    .unwrap();
}
