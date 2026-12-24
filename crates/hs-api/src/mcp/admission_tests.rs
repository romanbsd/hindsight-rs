//! MCP tools share the HTTP admission lanes (D-099).
use super::{
    CallScope, Server,
    catalog::{Mode, ToolId, ToolSet},
};
use crate::{AppState, extract::ResolvedBank};
use hs_core::{RequestContext, config::HindsightConfig};
use hs_engine::MemoryEngine;
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{PgStore, Schema};
use serde_json::json;
use std::sync::Arc;
use uuid::Uuid;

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

async fn fixture_with(ttl: f64, configure: impl FnOnce(&mut HindsightConfig)) -> Arc<AppState> {
    let mut config: HindsightConfig =
        serde_json::from_value(json!({"llm":{"provider":"none"},"reranker_provider":"none"}))
            .unwrap();
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("PostgreSQL 18 fixture"));
    config.database_schema = format!("hs_mcp_admission_{}", Uuid::new_v4().simple());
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
