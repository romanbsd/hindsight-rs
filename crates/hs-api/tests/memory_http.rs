mod common;

use axum::http::{Method, StatusCode};
use common::{Fixture, validate_schema};
use hs_store::Schema;
use serde_json::{Value, json};
use uuid::Uuid;

async fn request(
    fixture: &Fixture,
    method: Method,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let (status, value, _) = fixture.request(method, path, body).await;
    (status, value)
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // One fixture exercises the retain/browse/delete lifecycle end-to-end.
async fn retain_browse_documents_and_replay_async() {
    let router = common::fixture().await;
    let store = router.store.clone();
    let name = router.schema.clone();
    let path = "/v1/default/banks/example";
    let (status, response) = request(
        &router,
        Method::PATCH,
        &format!("{path}/config"),
        Some(json!({"updates":{"retain_extraction_mode":"chunks","enable_observations":false}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");

    let (status,response)=request(&router,Method::POST,&format!("{path}/memories"),Some(json!({"items":[{"content":"hello world","document_id":"alpha","tags":["one"],"entities":[{"text":"Alice"},{"text":"Bob"}],"resolve_entities":false},{"content":"second document","document_id":"beta","tags":["two"],"entities":[{"text":"Alice"},{"text":"Bob"},{"text":"Secret"}],"resolve_entities":false}]}))).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["items_count"], 2);
    validate_schema("RetainResponse", &response);

    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/memories/list?limit=1"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total"], 2);
    assert_eq!(response["items"].as_array().unwrap().len(), 1);
    validate_schema("ListMemoryUnitsResponse", &response);
    let id = response["items"][0]["id"].as_str().unwrap();
    let (status, response) =
        request(&router, Method::GET, &format!("{path}/memories/{id}"), None).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["id"], id);
    validate_schema("MemoryUnitResponse", &response);
    let missing_id = Uuid::new_v4();
    let (status, response) = request(
        &router,
        Method::POST,
        &format!("{path}/memories/get"),
        Some(json!({"ids":[id,missing_id,id]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["items"].as_object().unwrap().len(), 1);
    assert_eq!(response["missing"], json!([missing_id]));

    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/documents?q=alpha&tags=one"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total"], 1);
    assert_eq!(response["items"][0]["id"], "alpha");
    validate_schema("ListDocumentsResponse", &response);
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/documents/alpha"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["memory_unit_count"], 1);
    validate_schema("DocumentResponse", &response);
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/documents/alpha/chunks"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total"], 1);
    let (status, empty) = request(
        &router,
        Method::GET,
        &format!("{path}/documents/alpha/chunks?offset=1000"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{empty}");
    assert_eq!(empty["total"], 1);
    assert_eq!(empty["items"], json!([]));
    assert_eq!(
        request(
            &router,
            Method::GET,
            &format!("{path}/documents/missing/chunks"),
            None
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    let chunk_id = response["items"][0]["chunk_id"].as_str().unwrap();
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("/v1/default/chunks/{chunk_id}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["document_id"], "alpha");
    validate_schema("ChunkResponse", &response);
    let (status, response) = request(&router, Method::GET, &format!("{path}/tags"), None).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total"], 2);
    let (status, filtered) =
        request(&router, Method::GET, &format!("{path}/tags?q=o*"), None).await;
    assert_eq!(status, StatusCode::OK, "{filtered}");
    assert_eq!(filtered["total"], 1);
    assert_eq!(filtered["items"][0]["tag"], "one");

    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/entities?tags=one&tags_match=any_strict"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total"], 2);
    assert!(
        response["items"]
            .as_array()
            .unwrap()
            .iter()
            .all(|item| item["mention_count"] == 1)
    );
    let alice = response["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["canonical_name"] == "Alice")
        .unwrap()["id"]
        .as_str()
        .unwrap();
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/entities/{alice}?tags=one&tags_match=any_strict"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["mention_count"], 1);
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/entities/{alice}?tags=hidden&tags_match=any_strict"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{response}");
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/entities/graph?tags=one&tags_match=any_strict"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total_entities"], 2);
    assert_eq!(response["total_edges"], 1);
    assert_eq!(response["edges"][0]["data"]["weight"], 1);
    validate_schema("EntityGraphResponse", &response);

    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/graph?tags=one"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total_units"], 1);
    assert_eq!(response["nodes"].as_array().unwrap().len(), 1);
    validate_schema("GraphDataResponse", &response);
    let (status, response) = request(&router, Method::GET, &format!("{path}/graph"), None).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total_units"], 2);
    assert!(
        response["edges"]
            .as_array()
            .unwrap()
            .iter()
            .any(|edge| edge["data"]["linkType"] == "entity"
                && edge["data"]["entityName"] == "Alice")
    );

    assert_eq!(response["nodes"].as_array().unwrap().len(), 2);
    validate_schema("GraphDataResponse", &response);
    // Exercise a cursor through tied primary and secondary timestamps.
    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {} SET updated_at='2025-01-01T00:00:00Z',created_at='2025-01-01T00:00:00Z' WHERE bank_id='example'",Schema::new(&name).unwrap().qualify("documents"))))
        .execute(store.pool()).await.unwrap();
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/documents?limit=1"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let first_id = response["items"][0]["id"].as_str().unwrap();
    assert_eq!(first_id, "alpha");
    let cursor = response["next_cursor"].as_str().unwrap();
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/documents?limit=1&cursor={cursor}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total"], 2);
    assert_eq!(response["items"][0]["id"], "beta");
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/documents?cursor={cursor}&time_field=created_at"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    for axis in ["created_at", "updated_at"] {
        let query = format!(
            "{path}/documents?limit=1&time_field={axis}&start_date=2025-01-01&end_date=2025-01-02"
        );
        let (status, response) = request(&router, Method::GET, &query, None).await;
        assert_eq!(status, StatusCode::OK, "{response}");
        assert_eq!(response["total"], 2);
        assert_eq!(response["items"][0]["id"], "alpha");
        let cursor = response["next_cursor"].as_str().unwrap();
        let (status, response) = request(
            &router,
            Method::GET,
            &format!("{query}&cursor={cursor}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{response}");
        assert_eq!(response["items"][0]["id"], "beta");
    }
    let (status, response) = request(
        &router,
        Method::GET,
        &format!("{path}/documents?time_field=unknown"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");

    let (status, response) = request(
        &router,
        Method::POST,
        &format!("{path}/documents/alpha/reprocess"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["items_count"], 1);
    let id = Uuid::parse_str(response["operation_id"].as_str().unwrap()).unwrap();
    let queued = store
        .get_operation(&Schema::new(&name).unwrap(), "example", id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(queued.task_payload.unwrap()["reprocess_document"], "alpha");

    let parent = Uuid::new_v4();
    let body = json!({"async":true,"operation_id":parent,"items":[{"content":"queued","document_id":"pending"}]});
    for _ in 0..2 {
        let (status, response) = request(
            &router,
            Method::POST,
            &format!("{path}/memories"),
            Some(body.clone()),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{response}");
        assert_eq!(response["operation_id"], json!(parent));
        assert_eq!(response["items_count"], 1);
    }
    let schema = Schema::new(&name).unwrap();
    let children = store
        .operation_children(&schema, "example", parent, hs_store::Page::default())
        .await
        .unwrap();
    assert_eq!(children.items.len(), 1);
    let (status, detail) = request(
        &router,
        Method::GET,
        &format!("{path}/operations/{parent}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{detail}");
    assert_eq!(detail["child_operations"].as_array().unwrap().len(), 1);
    assert_eq!(
        detail["child_operations"][0]["operation_id"],
        json!(children.items[0].operation_id)
    );
    assert!(detail["task_payload"].is_null());

    let (status, _) = request(
        &router,
        Method::POST,
        "/v1/default/banks/another/memories",
        Some(body),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (status, response) = request(
        &router,
        Method::DELETE,
        &format!("{path}/documents/alpha"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["memory_units_deleted"], 1);
    let failure = store
        .get_operation(&schema, "example", Uuid::new_v4())
        .await;
    assert!(matches!(failure, Ok(None)));
    router.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // One fixture checks archive precedence, source scope, history and typed filtering.
async fn identity_lookup_and_history_preserve_archive_priority_and_source_scope() {
    let app = common::fixture().await;
    let schema = Schema::new(&app.schema).unwrap();
    for bank in ["lookup-test", "other"] {
        app.store
            .ensure_bank(&schema, bank, &hs_store::BankDefaults::default())
            .await
            .unwrap();
    }
    let (source, other, archived, observation, missing) = (
        Uuid::new_v4(),
        Uuid::new_v4(),
        Uuid::new_v4(),
        Uuid::new_v4(),
        Uuid::new_v4(),
    );
    let units = schema.qualify("memory_units");
    let archive = schema.qualify("invalidated_memory_units");
    let history = schema.qualify("observation_history");
    let pool = app.store.pool();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {units}(id,bank_id,text,fact_type,source_memory_ids,mentioned_at,event_date)
        VALUES($1,'lookup-test','active source','world','{{}}','2025-01-01T00:00:00.1Z',NULL),
        ($2,'other','other bank source','world','{{}}',NULL,NULL),
        ($3,'lookup-test','observation','observation',$4,NULL,NULL)"
    )))
    .bind(source)
    .bind(other)
    .bind(observation)
    .bind(vec![source, other, source])
    .execute(pool)
    .await
    .unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("INSERT INTO {archive}(id,bank_id,text,invalidation_reason) VALUES
        ($1,'lookup-test','archived source','old copy'),($2,'lookup-test','archived fact','invalidated')")))
        .bind(source).bind(archived).execute(pool).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {history}(bank_id,observation_id,content,changed_at) VALUES
        ('lookup-test',$1,$2,'2025-01-01T00:00:00Z')"
    )))
    .bind(observation)
    .bind(json!({"new_source_memory_ids":[source],"previous_text":"prior"}))
    .execute(pool)
    .await
    .unwrap();
    let base = "/v1/default/banks/lookup-test";
    let (status, body) = request(
        &app,
        Method::POST,
        &format!("{base}/memories/get"),
        Some(json!({"ids":[source,archived,observation,missing,missing,other,source]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["missing"], json!([missing, other]));
    assert_eq!(body["items"][source.to_string()]["text"], "active source");
    assert_eq!(body["items"][archived.to_string()]["state"], "invalidated");
    let sources = body["items"][observation.to_string()]["source_memories"]
        .as_array()
        .unwrap();
    assert_eq!(sources.len(), 2);
    assert!(sources.iter().all(|entry| entry["id"] == json!(source)
        && entry["mentioned_at"] == "2025-01-01T00:00:00.100000+00:00"));
    let (status, body) = request(
        &app,
        Method::GET,
        &format!("{base}/memories/{observation}/history"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let facts = body[0]["source_facts"].as_array().unwrap();
    assert_eq!(facts.len(), 3);
    assert_eq!(facts[0]["text"], "active source");
    assert_eq!(facts[0]["is_new"], true);
    assert!(facts[1]["text"].is_null());
    assert_eq!(facts[2]["id"], json!(source));
    let (status, body) = request(
        &app,
        Method::GET,
        &format!("{base}/memories/{source}/history"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!([]));
    let (status, body) = request(
        &app,
        Method::GET,
        &format!("{base}/memories/list?state=invalidated&limit=1"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["total"], 2);
    assert_eq!(body["items"][0]["state"], "invalidated");
    let (status, body) = request(
        &app,
        Method::GET,
        &format!("{base}/memories/list?time_field=mentioned_at"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["total"], 1);
    assert_eq!(
        body["items"][0]["mentioned_at"],
        "2025-01-01T00:00:00.100000+00:00"
    );
    let (status, body) = request(
        &app,
        Method::POST,
        &format!("{base}/memories/get"),
        Some(json!({"ids":[]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, json!({"items":{},"missing":[]}));
    for suffix in [String::new(), "/history".to_owned()] {
        let (status, body) = request(
            &app,
            Method::GET,
            &format!("{base}/memories/{missing}{suffix}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    }
    for (query, total) in [
        ("consolidation_state=pending", 1),
        ("consolidation_state=done", 0),
        ("consolidation_state=failed", 0),
        ("time_field=created_at", 2),
        ("time_field=updated_at", 2),
        ("time_field=occurred_start", 0),
        ("time_field=occurred_end", 0),
        (
            "time_field=mentioned_at&start_date=2025-01-01&end_date=2025-01-02",
            1,
        ),
        ("time_field=mentioned_at&end_date=2025-01-01", 0),
    ] {
        let (status, body) = request(
            &app,
            Method::GET,
            &format!("{base}/memories/list?{query}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["total"], total, "{query}: {body}");
    }
    for query in [
        "time_field=unknown",
        "consolidation_state=unknown",
        "start_date=2025-01-02&end_date=2025-01-01",
    ] {
        let (status, body) = request(
            &app,
            Method::GET,
            &format!("{base}/memories/list?{query}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    app.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn observations_inherit_entity_mentions_from_compatible_sources_once() {
    let router = common::fixture().await;
    let path = "/v1/default/banks/inherited";
    let (status, response) = request(
        &router,
        Method::PATCH,
        &format!("{path}/config"),
        Some(json!({"updates":{"retain_extraction_mode":"chunks","enable_observations":false}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let (status, response) = request(
        &router,
        Method::POST,
        &format!("{path}/memories"),
        Some(json!({"items":[
            {"content":"first","tags":["one"],"entities":[{"text":"Alice"}],"resolve_entities":false},
            {"content":"second","tags":["two"],"entities":[{"text":"Alice"},{"text":"Secret"}],"resolve_entities":false},
        ]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    // The first source is listed twice; the second has incompatible tags.
    let units = Schema::new(&router.schema).unwrap().qualify("memory_units");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {units}(bank_id,text,fact_type,tags,event_date,source_memory_ids)
         SELECT 'inherited','derived','observation',ARRAY['one'],now(),
            array_agg(id)||array_agg(id) FILTER (WHERE tags=ARRAY['one']::varchar[])
         FROM {units} WHERE bank_id='inherited'"
    )))
    .execute(router.store.pool())
    .await
    .unwrap();

    let (status, response) = request(&router, Method::GET, &format!("{path}/entities"), None).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let mentions = |name: &str| {
        let items = response["items"].as_array().unwrap();
        let item = items.iter().find(|item| item["canonical_name"] == name);
        item.unwrap()["mention_count"].clone()
    };
    assert_eq!(response["total"], 2);
    assert_eq!(mentions("Alice"), 3);
    assert_eq!(mentions("Secret"), 1);
    router.cleanup().await;
}
