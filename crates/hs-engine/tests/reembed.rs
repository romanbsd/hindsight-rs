//! Live online model swap and write guard integration.
use async_trait::async_trait;
use hs_core::{Error, Result, config::HindsightConfig};
use hs_engine::reembed::{ReembedOptions, reembed_schema};
use hs_models::embed::{Embedder, ProviderInfo};
use hs_store::{
    BankDefaults, PgStore, Schema,
    reembed::{self, Preparation, ReembedTable},
};
use jiff::tz::TimeZone;
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};
use uuid::Uuid;

#[derive(Default)]
struct NewModel {
    calls: AtomicUsize,
}
#[async_trait]
impl Embedder for NewModel {
    fn dimension(&self) -> usize {
        4
    }
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(texts.iter().map(|_| vec![0., 1., 0., 0.]).collect())
    }
    async fn embed_query(&self, _: &str) -> Result<Vec<f32>> {
        Ok(vec![0., 1., 0., 0.])
    }
    fn describe(&self) -> ProviderInfo {
        ProviderInfo {
            provider: "test",
            model: "new".into(),
            dimension: 4,
        }
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // One live schema exercises the interrupted and completed rollout.
async fn migration_resumes_and_guards_old_model() {
    let config = HindsightConfig {
        database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
        db_pool_min_size: 0,
        vector_index_min_rows: 0,
        ..HindsightConfig::default()
    };
    let old = PgStore::connect_with_embedding_model(&config, Some("test:old:3"))
        .await
        .unwrap();
    let name = format!("hs_reembed_{}", Uuid::new_v4().simple());
    let s = Schema::new(&name).unwrap();
    old.migrate(&s).await.unwrap();
    old.ensure_embedding_dimension(&s, 3).await.unwrap();
    for bank in ["b", "other"] {
        old.ensure_bank(&s, bank, &BankDefaults::default())
            .await
            .unwrap();
    }
    let mem = s.qualify("memory_units");
    let mm = s.qualify("mental_models");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {mem}(bank_id,text,embedding) VALUES('b','fact','[1,0,0]')"
    )))
    .execute(old.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {mm}(bank_id,id,name,source_query,content,embedding) VALUES('b','same','name','query','content','[1,0,0]'),('other','same','name','query','content','[1,0,0]')"))).execute(old.pool()).await.unwrap();
    let mut conn = old.pool().acquire().await.unwrap();
    let model = NewModel::default();
    let id = model.describe().storage_model_id();
    assert_eq!(
        reembed::prepare(&mut conn, &s, 4, &id).await.unwrap(),
        Preparation::Fill
    );
    let rows = reembed::next_rows(&mut conn, &s, ReembedTable::Memories, None, 10)
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {mem} SET text='edited'"
    )))
    .execute(&mut *conn)
    .await
    .unwrap();
    assert_eq!(
        reembed::write_rows(
            &mut conn,
            &s,
            ReembedTable::Memories,
            &rows,
            vec![vec![0., 1., 0., 0.]]
        )
        .await
        .unwrap(),
        0
    );
    drop(conn);
    let options = ReembedOptions {
        batch_size: 2,
        concurrency: 2,
        sleep: Duration::ZERO,
    };
    let result = reembed_schema(&old, &s, Some(&model), &TimeZone::UTC, options)
        .await
        .unwrap();
    assert_eq!(result.status, "swapped");
    assert_eq!(result.rows_embedded, 3);
    // One memory batch and one two-bank mental-model batch. Logical model
    // traces retain each bank incarnation without splitting the provider call.
    assert_eq!(model.calls.load(Ordering::Relaxed), 2);
    old.flush_observability().await.unwrap();
    let traces:Vec<(String,bool)>=sqlx::query_as(sqlx::AssertSqlSafe(format!("SELECT r.bank_id,r.metadata->>'bank_internal_id'=b.internal_id::text FROM {} r JOIN {} b USING(bank_id) WHERE r.operation='reembed' AND r.scope='embedding_document' ORDER BY r.bank_id",s.qualify("llm_requests"),s.qualify("banks")))).fetch_all(old.pool()).await.unwrap();
    assert_eq!(
        traces,
        [
            (String::from("b"), true),
            (String::from("b"), true),
            (String::from("other"), true)
        ]
    );
    let vectors: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT embedding::text FROM {mm} ORDER BY bank_id"
    )))
    .fetch_all(old.pool())
    .await
    .unwrap();
    assert_eq!(vectors, ["[0,1,0,0]", "[0,1,0,0]"]);
    let again = reembed_schema(&old, &s, Some(&model), &TimeZone::UTC, options)
        .await
        .unwrap();
    assert_eq!(again.rows_embedded, 0);
    let err = sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {mem} SET embedding='[1,0,0,0]'"
    )))
    .execute(old.pool())
    .await
    .unwrap_err();
    assert_eq!(
        err.as_database_error().unwrap().code().as_deref(),
        Some("HS503")
    );
    let mut fact = hs_store::NewUnit::new("old vector".into(), hs_core::types::FactType::World);
    fact.embedding = Some(hs_store::Vector::from(vec![1., 0., 0.]));
    let rejected = old
        .with_bank_commit(&s, "b", async |tx| {
            old.insert_facts_batch(tx, &s, "b", &[fact]).await
        })
        .await;
    assert!(matches!(rejected, Err(Error::Overloaded(_))));
    let fresh = PgStore::connect_with_embedding_model(&config, Some(&id))
        .await
        .unwrap();
    fresh.ensure_embedding_dimension(&s, 4).await.unwrap();
    assert!(matches!(
        old.ensure_embedding_dimension(&s, 3).await,
        Err(Error::Conflict(_))
    ));
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {mem} SET embedding='[1,0,0,0]'"
    )))
    .execute(fresh.pool())
    .await
    .unwrap();
    assert_eq!(
        reembed_schema(&fresh, &s, None, &TimeZone::UTC, options)
            .await
            .unwrap()
            .status,
        "finished"
    );
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {mem} SET embedding='[0,1,0,0]'"
    )))
    .execute(old.pool())
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "DROP SCHEMA {} CASCADE",
        hs_store::quote_ident(&name)
    )))
    .execute(fresh.pool())
    .await
    .unwrap();
}
