use std::sync::Arc;

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{HeaderMap, Method, Request, StatusCode},
};
use hs_core::{Result, config::HindsightConfig};
use hs_engine::MemoryEngine;
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{PgStore, Schema};
use serde_json::{Value, json};
use tower::ServiceExt;
use uuid::Uuid;

struct EmbeddingFixture;
#[async_trait::async_trait]
impl Embedder for EmbeddingFixture {
    fn dimension(&self) -> usize {
        3
    }
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(vec![vec![1., 0., 0.]; texts.len()])
    }
    async fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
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

pub struct Fixture {
    pub router: Router,
    pub store: Arc<PgStore>,
    #[allow(dead_code)] // Shared fixtures expose the engine for worker-driven tests.
    pub engine: Arc<MemoryEngine>,
    pub schema: String,
    state: Arc<hs_api::AppState>,
}

#[allow(dead_code)] // Some integration binaries supply their own extension fixture.
pub async fn fixture() -> Fixture {
    fixture_with(|_| {}).await
}

pub async fn fixture_with(configure: impl FnOnce(&mut HindsightConfig)) -> Fixture {
    fixture_with_extensions(configure, hs_engine::ext::ExtensionSet::default()).await
}

pub async fn fixture_with_extensions(
    configure: impl FnOnce(&mut HindsightConfig),
    extensions: hs_engine::ext::ExtensionSet,
) -> Fixture {
    fixture_with_embedder(configure, extensions, Arc::new(EmbeddingFixture)).await
}

pub async fn fixture_with_embedder(
    configure: impl FnOnce(&mut HindsightConfig),
    extensions: hs_engine::ext::ExtensionSet,
    embedder: Arc<dyn Embedder>,
) -> Fixture {
    let mut config: HindsightConfig =
        serde_json::from_value(json!({"llm":{"provider":"none"},"reranker_provider":"none"}))
            .unwrap();
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("PostgreSQL 18 fixture"));
    configure(&mut config);
    config.db_pool_min_size = 0;
    config.database_schema = format!("hs_http_{}", Uuid::new_v4().simple());
    let config = Arc::new(config);
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let schema = Schema::new(&config.database_schema).unwrap();
    store.migrate(&schema).await.unwrap();
    store
        .ensure_embedding_dimension(&schema, embedder.dimension())
        .await
        .unwrap();
    let engine = Arc::new(
        MemoryEngine::with_extensions(store.clone(), config.clone(), embedder, extensions).unwrap(),
    );
    engine.initialize_tenants().await.unwrap();
    let state = hs_api::AppState::new(
        store.clone(),
        engine.clone(),
        config.clone(),
        engine.config_resolver(),
    )
    .unwrap();
    let state = Arc::new(state);
    Fixture {
        router: hs_api::router(state.clone()).unwrap(),
        store,
        engine,
        schema: config.database_schema.clone(),
        state,
    }
}

impl Fixture {
    pub async fn request(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value, HeaderMap) {
        let mut req = Request::builder().method(method).uri(path);
        let body = if let Some(value) = body {
            req = req.header("content-type", "application/json");
            Body::from(value.to_string())
        } else {
            Body::empty()
        };
        let response = self
            .router
            .clone()
            .oneshot(req.body(body).unwrap())
            .await
            .unwrap();
        let (parts, body) = response.into_parts();
        let bytes = to_bytes(body, 64 * 1024 * 1024).await.unwrap();
        let value = serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()));
        (parts.status, value, parts.headers)
    }

    pub async fn cleanup(self) {
        self.state.shutdown().await.unwrap();
        sqlx::query(&format!(
            "DROP SCHEMA {} CASCADE",
            hs_store::quote_ident(&self.schema)
        ))
        .execute(self.store.pool())
        .await
        .unwrap();
        self.store.pool().close().await;
    }
}

#[allow(dead_code)] // Shared across independent integration test binaries.
pub fn validate_schema(name: &str, value: &Value) {
    let spec = hs_api::openapi();
    let schema = json!({"$schema":"https://json-schema.org/draft/2020-12/schema","components":spec["components"],"$ref":format!("#/components/schemas/{name}")});
    let validator = jsonschema::validator_for(&schema).unwrap();
    let errors: Vec<_> = validator
        .iter_errors(value)
        .map(|err| err.to_string())
        .collect();
    assert!(errors.is_empty(), "{name}: {errors:?}; {value}");
}
