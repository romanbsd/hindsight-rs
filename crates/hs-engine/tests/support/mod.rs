//! Engine over a disposable PostgreSQL schema, shared by the live tests.

use std::sync::Arc;

use hs_core::{RequestContext, config::HindsightConfig};
use hs_engine::MemoryEngine;
use hs_models::embed::Embedder;
use hs_store::{PgStore, Schema};
use uuid::Uuid;

/// Migrate a fresh schema whose name starts with `prefix` and open an engine on it.
pub async fn engine(
    prefix: &str,
    mut config: Box<HindsightConfig>,
    embedder: Arc<dyn Embedder>,
) -> (MemoryEngine, Arc<PgStore>, RequestContext) {
    config.database_url =
        Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").expect("set HINDSIGHT_STORAGE_TEST_URL"));
    config.db_pool_min_size = 0;
    let store = Arc::new(PgStore::connect(&config).await.unwrap());
    let name = format!("{prefix}_{}", Uuid::new_v4().simple());
    let schema = Schema::new(&name).unwrap();
    store.migrate(&schema).await.unwrap();
    store
        .ensure_embedding_dimension(&schema, embedder.dimension())
        .await
        .unwrap();
    let engine = MemoryEngine::new(store.clone(), Arc::from(config), embedder).unwrap();
    let context = RequestContext {
        schema: Some(name),
        ..Default::default()
    };
    (engine, store, context)
}

pub async fn clean(store: &PgStore, ctx: &RequestContext) {
    let schema = Schema::from_context(ctx).unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(schema.as_str())
    )))
    .execute(store.pool())
    .await
    .unwrap();
}
