mod common;
use axum::http::{Method, StatusCode};
use hs_core::types::{LinkType, OperationStatus};
use hs_store::{NewLink, PgStore, Schema};
use serde_json::{Value, json};
use uuid::Uuid;

const BANK: &str = "/v1/default/banks/curation";
async fn ok(f: &common::Fixture, method: Method, path: &str, body: Option<Value>) -> Value {
    let (status, value, _) = f.request(method, &format!("{BANK}{path}"), body).await;
    assert!(status.is_success(), "{path}: {status} {value}");
    value
}

async fn observation(f: &common::Fixture, schema: &Schema<'_>, sources: &[Uuid]) -> Uuid {
    let mut row = hs_store::NewUnit::new(
        "A derived observation".into(),
        hs_core::types::FactType::Observation,
    );
    row.source_memory_ids = sources.to_vec();
    f.store
        .with_bank_commit(schema, "curation", async |tx| {
            f.store
                .insert_facts_batch(tx, schema, "curation", &[row])
                .await
        })
        .await
        .unwrap()[0]
}

async fn assert_memory_absent(f: &common::Fixture, schema: &Schema<'_>, id: Uuid) {
    assert_eq!(
        f.store
            .get_units(schema, "curation", &[id])
            .await
            .unwrap()
            .len(),
        0
    );
}

async fn assert_combined_curation(f: &common::Fixture, schema: &Schema<'_>, id: Uuid) {
    let path = format!("/memories/{id}");
    let corrected = ok(
        f,
        Method::PATCH,
        &path,
        Some(json!({
            "text":"Bob completed the corrected project",
            "tags":["topic:c","topic:c"],
            "state":"invalidated","reason":"combined correction"
        })),
    )
    .await;
    assert_eq!(corrected["text"], "Bob completed the corrected project");
    assert_eq!(corrected["state"], "invalidated");
    assert_eq!(corrected["tags"], json!(["topic:c"]));
    assert_memory_absent(f, schema, id).await;
    let revised = ok(
        f,
        Method::PATCH,
        &path,
        Some(json!({"state":"invalidated","reason":"revised reason"})),
    )
    .await;
    assert_eq!(revised["invalidation_reason"], "revised reason");
    let unchanged = ok(
        f,
        Method::PATCH,
        &path,
        Some(json!({"state":"invalidated"})),
    )
    .await;
    assert_eq!(unchanged["invalidation_reason"], "revised reason");
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
async fn memory_edit_invalidate_restore_preserves_causal_links_and_search() {
    let f = common::fixture_with(|config| {
        config.retain_extraction_mode = "chunks".into();
        config.enable_auto_consolidation = true;
    })
    .await;
    ok(&f,Method::POST,"/memories",Some(json!({"items":[{"content":"Alice started the project","document_id":"first","timestamp":"2026-11-01","tags":["topic:a"],"entities":[{"text":"Alice"}]},{"content":"Bob completed the project","document_id":"second","timestamp":"2026-11-02","tags":["topic:b"]}]}))).await;
    let schema = Schema::new(&f.schema).unwrap();
    let first = f
        .store
        .retained_units(&schema, "curation", "first")
        .await
        .unwrap()[0]
        .id;
    let second = f
        .store
        .retained_units(&schema, "curation", "second")
        .await
        .unwrap()[0]
        .id;
    f.store
        .with_bank_commit(&schema, "curation", async |tx| {
            PgStore::insert_retain_links_in(
                tx,
                &schema,
                "curation",
                &[NewLink {
                    from_unit_id: first,
                    to_unit_id: second,
                    link_type: LinkType::Causes,
                    entity_id: None,
                    weight: 1.0,
                }],
            )
            .await
        })
        .await
        .unwrap();
    let path = format!("/memories/{first}");
    let edited=ok(&f,Method::PATCH,&path,Some(json!({"text":"Alice launched the corrected project","context":"updated context","occurred_start":"2026-11-05","entities":["Alice","New Entity"],"resolve_entities":false}))).await;
    assert_eq!(edited["text"], "Alice launched the corrected project");
    common::validate_schema("MemoryUnitResponse", &edited);
    let before = f
        .store
        .get_units(&schema, "curation", &[first])
        .await
        .unwrap()
        .remove(0);
    assert!(before.search_vector.as_deref().unwrap().contains("correct"));
    let archived = ok(&f, Method::GET, "/memories/list?state=invalidated", None).await;
    assert_eq!(archived["total"], 1);
    assert_eq!(archived["items"][0]["text"], "Alice started the project");
    let invalidated = ok(
        &f,
        Method::PATCH,
        &path,
        Some(json!({"state":"invalidated","reason":"superseded"})),
    )
    .await;
    assert_eq!(invalidated["state"], "invalidated");
    assert_eq!(invalidated["invalidation_reason"], "superseded");
    assert_memory_absent(&f, &schema, first).await;
    assert_eq!(
        ok(&f, Method::GET, "/memories/list?state=invalidated", None).await["total"],
        1
    );
    let restored = ok(&f, Method::PATCH, &path, Some(json!({"state":"valid"}))).await;
    assert_eq!(restored["state"], "valid");
    let after = f
        .store
        .get_units(&schema, "curation", &[first])
        .await
        .unwrap()
        .remove(0);
    assert_eq!(
        (after.text, after.embedding, after.search_vector),
        (before.text, before.embedding, before.search_vector)
    );
    let causal: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT count(*) FROM {} WHERE from_unit_id=$1 AND to_unit_id=$2 AND link_type='causes'",
        schema.qualify("memory_links")
    )))
    .bind(first)
    .bind(second)
    .fetch_one(f.store.pool())
    .await
    .unwrap();
    assert_eq!(causal, 1);
    let history = ok(&f, Method::GET, "/documents/first/history", None).await;
    common::validate_schema("DocumentHistoryResponse", &history);
    let events = history["items"].as_array().unwrap();
    assert!(events.iter().any(|event| event["kind"] == "fact_edited"));
    assert!(
        events
            .iter()
            .any(|event| event["kind"] == "fact_invalidated")
    );
    assert!(events.iter().any(|event| event["kind"] == "fact_restored"));
    assert_combined_curation(&f, &schema, second).await;
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // One fixture verifies retagging, preview, durable deletion and graph repair.
async fn partial_retag_and_bulk_delete_preview_and_worker() {
    let f = common::fixture_with(|config| {
        config.retain_extraction_mode = "chunks".into();
        config.enable_auto_consolidation = false;
    })
    .await;
    ok(&f,Method::POST,"/memories",Some(json!({"items":[{"content":"first document","document_id":"remove-a","tags":["old","other"],"metadata":{"project":"a"},"observation_scopes":[["old"]]},{"content":"second document","document_id":"remove-b","tags":["old"],"metadata":{"project":"b"}},{"content":"keep this","document_id":"keep","tags":["old"]}]}))).await;
    let schema = Schema::new(&f.schema).unwrap();
    let id = f
        .store
        .retained_units(&schema, "curation", "remove-a")
        .await
        .unwrap()[0]
        .id;
    let keep = f
        .store
        .retained_units(&schema, "curation", "keep")
        .await
        .unwrap()[0]
        .id;
    let stale = observation(&f, &schema, &[id, keep]).await;
    ok(
        &f,
        Method::PATCH,
        "/documents/remove-a",
        Some(json!({"add_tags":["new"],"remove_tags":["old"]})),
    )
    .await;
    let doc = ok(&f, Method::GET, "/documents/remove-a", None).await;
    assert_eq!(doc["tags"], json!(["other", "new"]));
    assert_memory_absent(&f, &schema, stale).await;
    ok(
        &f,
        Method::PATCH,
        "/documents/remove-a",
        Some(json!({"metadata":{"project":"updated"}})),
    )
    .await;
    let doc = ok(&f, Method::GET, "/documents/remove-a", None).await;
    assert_eq!(doc["document_metadata"], json!({"project":"updated"}));
    ok(
        &f,
        Method::PATCH,
        "/documents/remove-a",
        Some(json!({"context":"updated document context"})),
    )
    .await;
    let future = ok(
        &f,
        Method::POST,
        "/documents/delete",
        Some(json!({"start_date":"2099-01-01","end_date":"2099-01-02","dry_run":true})),
    )
    .await;
    assert_eq!(future["counts"]["documents"], 0);
    let stale = observation(&f, &schema, &[id, keep]).await;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {} SET consolidated_at=clock_timestamp() WHERE id=$1",
        schema.qualify("memory_units")
    )))
    .bind(keep)
    .execute(f.store.pool())
    .await
    .unwrap();
    let unit = f
        .store
        .get_units(&schema, "curation", &[id])
        .await
        .unwrap()
        .remove(0);
    assert_eq!(unit.observation_scopes, Some(json!([["new"]])));
    assert_eq!(unit.metadata.get("project"), Some(&json!("updated")));
    assert_eq!(unit.context.as_deref(), Some("updated document context"));
    let preview = ok(
        &f,
        Method::POST,
        "/documents/delete",
        Some(json!({"id_prefix":"remove-","dry_run":true})),
    )
    .await;
    common::validate_schema("DeleteDocumentsResponse", &preview);
    assert_eq!(preview["counts"]["documents"], 2);
    assert_eq!(preview["counts"]["memory_units"], 2);
    assert_eq!(preview["counts"]["observations"], 1);
    assert_eq!(preview["counts"]["sources_requeued"], 1);
    let submit = ok(
        &f,
        Method::POST,
        "/documents/delete",
        Some(json!({"id_prefix":"remove-"})),
    )
    .await;
    let operation = Uuid::parse_str(submit["operation_id"].as_str().unwrap()).unwrap();
    let worker = hs_engine::worker::Worker::new(f.engine.clone())
        .unwrap()
        .with_schemas(vec![f.schema.clone()])
        .unwrap();
    let shutdown = tokio_util::sync::CancellationToken::new();
    let (worker_result, result) = tokio::join!(worker.run(shutdown.clone()), async {
        let result = tokio::time::timeout(std::time::Duration::from_secs(15), async {
            loop {
                let row = f
                    .store
                    .get_operation(&schema, "curation", operation)
                    .await
                    .unwrap()
                    .unwrap();
                match row.status {
                    OperationStatus::Completed => break row.result_metadata,
                    OperationStatus::Failed | OperationStatus::Cancelled => {
                        panic!("bulk delete failed: {:?}", row.error_message)
                    }
                    _ => tokio::time::sleep(std::time::Duration::from_millis(50)).await,
                }
            }
        })
        .await;
        shutdown.cancel();
        result
    });
    worker_result.unwrap();
    let result = result.unwrap();
    assert_eq!(result["documents"], 2);
    assert_eq!(result["memory_units"], 2);
    assert_eq!(result["observations"], 1);
    assert_eq!(result["sources_requeued"], 1);
    assert_memory_absent(&f, &schema, stale).await;
    assert!(
        f.store
            .get_units(&schema, "curation", &[keep])
            .await
            .unwrap()[0]
            .consolidated_at
            .is_none()
    );
    assert_eq!(ok(&f, Method::GET, "/documents", None).await["total"], 1);
    let (status, _, _) = f
        .request(Method::GET, &format!("{BANK}/documents/remove-a"), None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "requires isolated PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // Exercise the complete scoped policy lifecycle in one fixture.
async fn curation_policy_and_scope_are_enforced_before_writes() {
    use hs_core::types::{TagGroup, TagResolution, TagsMatch};
    use hs_engine::ext::{BankAccess, ExtensionSet, OperationValidator, Validation};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Policy(AtomicBool);
    #[async_trait::async_trait]
    impl OperationValidator for Policy {
        async fn validate_memory_update(&self, _: BankAccess<'_>, _: Uuid) -> Validation {
            if self.0.load(Ordering::SeqCst) {
                Validation::reject("curation denied")
            } else {
                Validation::Accept
            }
        }
        async fn resolve_scopes(
            &self,
            access: BankAccess<'_>,
        ) -> hs_core::Result<(Option<Vec<TagGroup>>, Option<Vec<String>>)> {
            if matches!(
                access.operation,
                "update_memory" | "get_memory" | "update_document" | "delete_documents"
            ) {
                Ok((
                    Some(vec![TagGroup::Leaf {
                        tags: vec!["allowed".into()],
                        r#match: TagsMatch::AllStrict,
                        resolve: TagResolution::Exact,
                    }]),
                    Some(vec!["allowed".into()]),
                ))
            } else {
                Ok((None, None))
            }
        }
    }
    let policy = Arc::new(Policy(AtomicBool::new(true)));
    let f = common::fixture_with_extensions(
        |config| {
            config.retain_extraction_mode = "chunks".into();
            config.enable_auto_consolidation = false;
        },
        ExtensionSet {
            validator: Some(policy.clone()),
            ..Default::default()
        },
    )
    .await;
    ok(&f,Method::POST,"/memories",Some(json!({"items":[{"content":"visible","document_id":"public","tags":["allowed"]},{"content":"private","document_id":"private","tags":["denied"]}]}))).await;
    let schema = Schema::new(&f.schema).unwrap();
    let visible = f
        .store
        .retained_units(&schema, "curation", "public")
        .await
        .unwrap()[0]
        .id;
    let private = f
        .store
        .retained_units(&schema, "curation", "private")
        .await
        .unwrap()[0]
        .id;
    let (status, _, _) = f
        .request(
            Method::PATCH,
            &format!("{BANK}/memories/{visible}"),
            Some(json!({"state":"invalidated"})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    policy.0.store(false, Ordering::SeqCst);
    let (status, _, _) = f
        .request(
            Method::PATCH,
            &format!("{BANK}/memories/{private}"),
            Some(json!({"state":"invalidated"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _, _) = f
        .request(
            Method::PATCH,
            &format!("{BANK}/documents/public"),
            Some(json!({"add_tags":["forbidden"]})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _, _) = f
        .request(
            Method::POST,
            &format!("{BANK}/documents/delete"),
            Some(json!({"document_ids":["private"],"dry_run":true})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(
        f.store
            .get_units(&schema, "curation", &[visible, private])
            .await
            .unwrap()
            .len(),
        2
    );
    f.cleanup().await;
}

#[tokio::test]
#[ignore = "Doc 14 third-pass release curation and retag fixture"]
#[allow(clippy::too_many_lines)]
async fn benchmark_doc14_pass3_curation_and_retag() {
    use std::time::Instant;
    let f = common::fixture_with(|config| {
        config.retain_extraction_mode = "chunks".into();
        config.enable_auto_consolidation = false;
    })
    .await;
    let schema = Schema::new(&f.schema).unwrap();
    ok(&f,Method::POST,"/memories",Some(json!({"items":[{"content":"A source fact","document_id":"curate","tags":["old"],"entities":[{"text":"Some Entity"}]}]}))).await;
    let id = f
        .store
        .retained_units(&schema, "curation", "curate")
        .await
        .unwrap()[0]
        .id;
    let path = format!("/memories/{id}");
    let mut times = Vec::new();
    for i in 0..31 {
        let start = Instant::now();
        let result=ok(&f,Method::PATCH,&path,Some(json!({"text":format!("Corrected fact {i}"),"state":"invalidated","reason":"superseded"}))).await;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(result["text"], format!("Corrected fact {i}"));
        assert_eq!(result["state"], "invalidated");
        let restored = ok(&f, Method::PATCH, &path, Some(json!({"state":"valid"}))).await;
        assert_eq!(restored["state"], "valid");
        assert_eq!(restored["entities"], json!(["Some Entity"]));
        if i > 0 {
            times.push(elapsed);
        }
    }
    let docs = schema.qualify("documents");
    let units = schema.qualify("memory_units");
    let chunks = schema.qualify("chunks");
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {docs}(bank_id,id,tags,retain_params) VALUES('curation','retag',ARRAY['old'],jsonb_build_object('metadata',jsonb_build_object('large',repeat('x',1024))))"))).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {chunks}(bank_id,document_id,chunk_id,chunk_index,chunk_text) VALUES('curation','retag','curation_retag_0',0,'text')"))).execute(f.store.pool()).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {units}(bank_id,document_id,chunk_id,text,fact_type,tags,observation_scopes,metadata,context,consolidated_at) SELECT 'curation',CASE WHEN i%3=0 THEN NULL ELSE 'retag' END,'curation_retag_0','fact','world',ARRAY['old','other:'||(i%16)::text],jsonb_build_array(jsonb_build_array('old')),jsonb_build_object('large',repeat('x',1024)),'old context',clock_timestamp() FROM generate_series(1,4000)i"))).execute(f.store.pool()).await.unwrap();
    let mut retag = Vec::new();
    let mut context = Vec::new();
    for i in 0..7 {
        let tag = if i % 2 == 0 { "new" } else { "old" };
        let start = Instant::now();
        ok(
            &f,
            Method::PATCH,
            "/documents/retag",
            Some(json!({"tags":[tag]})),
        )
        .await;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let n:i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {units} WHERE bank_id='curation' AND chunk_id='curation_retag_0' AND $1=ANY(tags) AND observation_scopes=jsonb_build_array(jsonb_build_array($1::text))"))).bind(tag).fetch_one(f.store.pool()).await.unwrap();
        assert_eq!(n, 4000);
        if i > 0 {
            retag.push(elapsed);
        }
        let text = format!("context {i}");
        let start = Instant::now();
        ok(
            &f,
            Method::PATCH,
            "/documents/retag",
            Some(json!({"context":text})),
        )
        .await;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let n:i64=sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT count(*) FROM {units} WHERE bank_id='curation' AND chunk_id='curation_retag_0' AND context=$1 AND metadata->>'large'=repeat('x',1024)"))).bind(text).fetch_one(f.store.pool()).await.unwrap();
        assert_eq!(n, 4000);
        if i > 0 {
            context.push(elapsed);
        }
    }
    times.sort_by(f64::total_cmp);
    retag.sort_by(f64::total_cmp);
    context.sort_by(f64::total_cmp);
    println!(
        "PASS3 curation combined {:.3}ms; 4k retag {:.3}ms; 4k context {:.3}ms",
        times[times.len() / 2],
        retag[retag.len() / 2],
        context[context.len() / 2]
    );
    f.cleanup().await;
}
