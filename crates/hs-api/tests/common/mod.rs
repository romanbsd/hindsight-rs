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
        let mut req = Request::builder().method(method.clone()).uri(path);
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
        validate_wire_response(&method, path, parts.status, &parts.headers, &value);
        (parts.status, value, parts.headers)
    }

    pub async fn cleanup(self) {
        self.state.shutdown().await.unwrap();
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "DROP SCHEMA {} CASCADE",
            hs_store::quote_ident(&self.schema)
        )))
        .execute(self.store.pool())
        .await
        .unwrap();
        self.store.pool().close().await;
    }
}

/// Validate the actual successful JSON response (or structured validation
/// error) against the reference route's declared schema and status.
pub fn validate_wire_response(
    method: &Method,
    path: &str,
    status: StatusCode,
    headers: &HeaderMap,
    value: &Value,
) {
    use std::{
        collections::HashMap,
        sync::{Mutex, OnceLock},
    };
    type Cache = HashMap<(String, Method, StatusCode), Arc<jsonschema::Validator>>;
    static VALIDATORS: OnceLock<Mutex<Cache>> = OnceLock::new();
    if !(status.is_success()
        || status == StatusCode::UNPROCESSABLE_ENTITY && value["detail"].is_array())
    {
        return;
    }
    let path = path.split('?').next().unwrap_or(path);
    let spec = hs_api::openapi();
    let Some((pattern, operation)) = spec["paths"]
        .as_object()
        .unwrap()
        .iter()
        .filter_map(|(pattern, methods)| {
            let operation = methods.get(method.as_str().to_ascii_lowercase())?;
            let expected: Vec<_> = pattern.split('/').collect();
            let actual: Vec<_> = path.split('/').collect();
            (expected.len() == actual.len()
                && expected.iter().zip(actual).all(|(segment, actual)| {
                    *segment == actual || segment.starts_with('{') && segment.ends_with('}')
                }))
            .then_some((pattern, operation))
        })
        .max_by_key(|(pattern, _)| {
            pattern
                .split('/')
                .filter(|segment| !segment.starts_with('{'))
                .count()
        })
    else {
        return;
    };
    let response = operation["responses"]
        .get(status.as_u16().to_string())
        .unwrap_or_else(|| panic!("{method} {pattern}: undeclared response status {status}"));
    let Some(schema) = response["content"]["application/json"].get("schema") else {
        return;
    };
    // The reference uses an unconstrained response schema for byte and text
    // responses such as the Prometheus scrape (D-110).
    if schema.as_object().is_some_and(serde_json::Map::is_empty) {
        return;
    }
    assert!(
        headers
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.starts_with("application/json")),
        "{method} {pattern}: expected JSON response"
    );
    let validator = VALIDATORS.get_or_init(Mutex::default).lock().unwrap()
        .entry((pattern.clone(), method.clone(), status))
        .or_insert_with(|| Arc::new(jsonschema::validator_for(&json!({"$schema":"https://json-schema.org/draft/2020-12/schema","components":spec["components"],"allOf":[schema]})).unwrap()))
        .clone();
    let errors: Vec<_> = validator
        .iter_errors(value)
        .map(|error| error.to_string())
        .collect();
    assert!(
        errors.is_empty(),
        "{method} {pattern} ({status}): {errors:?}; {value}"
    );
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
