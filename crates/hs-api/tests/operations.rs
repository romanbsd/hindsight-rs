//! Live HTTP operations, webhooks and observation contracts.
mod common;

use axum::http::{Method, StatusCode};
use common::validate_schema;
use hs_core::types::FactType;
use hs_store::{BankDefaults, NewOperation, NewUnit, Schema, Vector};
use serde_json::json;
use uuid::Uuid;

const BANK: &str = "/v1/default/banks/operations-test";

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // Each transition tests the same durable operation or subscription.
async fn operations_and_webhooks_are_scoped_and_payloads_redacted() {
    let fixture = common::fixture().await;
    let schema = Schema::new(&fixture.schema).unwrap();
    fixture
        .store
        .ensure_bank(&schema, "operations-test", &BankDefaults::default())
        .await
        .unwrap();
    let id = Uuid::new_v4();
    fixture
        .store
        .insert_operation(
            &schema,
            "operations-test",
            &NewOperation {
                id,
                operation_type: "retain".into(),
                payload: json!({"type":"retain","secret":"private","contents":[{"content":"private text"}]}),
                serialization_key: None,
            },
        )
        .await
        .unwrap();
    let resource = format!("{BANK}/operations/{id}");
    let (status, op, _) = fixture
        .request(
            Method::GET,
            &format!("{resource}?include_payload=true"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    validate_schema("OperationStatusResponse", &op);
    assert_eq!(op["operation_id"], id.to_string());
    assert_eq!(op["status"], "pending");
    assert!(op["task_payload"].is_null());
    let (status, list, _) = fixture
        .request(
            Method::GET,
            &format!("{BANK}/operations?type=retain&status=pending&limit=1"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    validate_schema("OperationsListResponse", &list);
    assert_eq!(list["total"], 1);
    assert_eq!(list["operations"][0]["id"], id.to_string());
    assert_eq!(list["operations"][0]["items_count"], 1);
    assert!(!list.to_string().contains("private text"));
    let table = schema.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!("UPDATE {table} SET result_metadata=jsonb_build_object('items_count',NULL::integer,'internal_unused','large metadata') WHERE operation_id=$1")))
        .bind(id).execute(fixture.store.pool()).await.unwrap();
    let (status, list, _) = fixture
        .request(Method::GET, &format!("{BANK}/operations?type=retain"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{list}");
    assert_eq!(list["operations"][0]["items_count"], 0);
    assert!(!list.to_string().contains("large metadata"));

    let (_, empty, _) = fixture
        .request(
            Method::GET,
            &format!("{BANK}/operations?type=retain&offset=1000"),
            None,
        )
        .await;
    assert_eq!(empty["total"], 1);
    assert_eq!(empty["operations"], json!([]));

    assert_eq!(
        fixture.request(Method::DELETE, &resource, None).await.0,
        StatusCode::OK
    );
    assert_eq!(
        fixture.request(Method::DELETE, &resource, None).await.0,
        StatusCode::CONFLICT
    );
    assert_eq!(
        fixture
            .request(Method::POST, &format!("{resource}/retry"), None)
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        fixture
            .request(Method::DELETE, &format!("{resource}/delete"), None)
            .await
            .0,
        StatusCode::CONFLICT
    );
    let (status, _, _) = fixture.request(Method::DELETE, &resource, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        fixture
            .request(Method::DELETE, &format!("{resource}/delete"), None)
            .await
            .0,
        StatusCode::OK
    );
    let (_, missing, _) = fixture.request(Method::GET, &resource, None).await;
    validate_schema("OperationStatusResponse", &missing);
    assert_eq!(missing["status"], "not_found");

    let webhooks = format!("{BANK}/webhooks");
    assert_eq!(
        fixture
            .request(
                Method::POST,
                &webhooks,
                Some(json!({"url":"http://127.0.0.1"}))
            )
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    let invalid = json!({"url":"https://example.com/events","http_config":{"timeout_seconds":301}});
    assert_eq!(
        fixture
            .request(Method::POST, &webhooks, Some(invalid.clone()))
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    let (status, hook, _) = fixture
        .request(
            Method::POST,
            &webhooks,
            Some(json!({"url":"https://example.com/events","secret":"signing-secret"})),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{hook}");
    validate_schema("WebhookResponse", &hook);
    assert!(hook["secret"].is_null());
    assert_eq!(hook["http_config"]["method"], "POST");
    let hook_id: Uuid = hook["id"].as_str().unwrap().parse().unwrap();
    let path = format!("{webhooks}/{hook_id}");
    assert_eq!(
        fixture.request(Method::PATCH, &path, Some(invalid)).await.0,
        StatusCode::BAD_REQUEST
    );
    let (status, updated, _) = fixture
        .request(
            Method::PATCH,
            &path,
            Some(json!({"secret":null,"enabled":false,"http_config":{"timeout_seconds":300}})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    validate_schema("WebhookResponse", &updated);
    assert_eq!(updated["enabled"], false);
    assert!(
        fixture
            .store
            .get_webhook(&schema, Some("operations-test"), hook_id)
            .await
            .unwrap()
            .unwrap()
            .secret
            .is_none()
    );
    assert_eq!(
        fixture
            .request(Method::PATCH, &path, Some(json!({"enabled":true})))
            .await
            .0,
        StatusCode::OK
    );
    let (status, empty, _) = fixture
        .request(Method::GET, &format!("{path}/deliveries"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{empty}");
    assert_eq!(empty["items"], json!([]));
    let (status, _, _) = fixture
        .request(
            Method::GET,
            &format!("{webhooks}/{}/deliveries", Uuid::new_v4()),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    fixture
        .store
        .enqueue_webhook_delivery(
            &schema,
            "operations-test",
            Some("operations-test"),
            hook_id,
            "consolidation.completed",
            json!({}),
        )
        .await
        .unwrap();
    let (status, delivery, _) = fixture
        .request(Method::GET, &format!("{path}/deliveries"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{delivery}");
    validate_schema("WebhookDeliveryListResponse", &delivery);
    assert_eq!(delivery["items"][0]["webhook_id"], hook_id.to_string());
    assert_eq!(
        delivery["items"][0]["event_type"],
        "consolidation.completed"
    );
    assert_eq!(delivery["items"][0]["url"], "https://example.com/events");
    assert!(delivery["items"][0]["last_response_body"].is_null());
    let (_, page, _) = fixture
        .request(Method::GET, &format!("{webhooks}?limit=0"), None)
        .await;
    validate_schema("WebhookListResponse", &page);
    assert_eq!(page["total"], 1);
    assert_eq!(page["items"], json!([]));
    assert_eq!(
        fixture.request(Method::DELETE, &path, None).await.0,
        StatusCode::OK
    );
    assert_eq!(
        fixture
            .request(Method::GET, &format!("{path}/deliveries"), None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );

    fixture.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // The same observation must survive preview and be removed by clear.
async fn consolidation_scope_preview_tree_and_clear() {
    let fixture = common::fixture().await;
    let schema = Schema::new(&fixture.schema).unwrap();
    fixture
        .store
        .ensure_bank(&schema, "operations-test", &BankDefaults::default())
        .await
        .unwrap();
    let source = hs_store::bank_commit!(fixture.store, &schema, "operations-test", async |tx| {
        let mut source = NewUnit::new("Original fact".into(), FactType::World);
        source.embedding = Some(Vector::from(vec![1., 0., 0.]));
        let source = fixture
            .store
            .insert_facts_batch(tx, &schema, "operations-test", &[source])
            .await?[0];
        let mut observation = NewUnit::new("Consolidated fact".into(), FactType::Observation);
        observation.tags = vec!["topic".into()];
        observation.source_memory_ids = vec![source];
        observation.embedding = Some(Vector::from(vec![1., 0., 0.]));
        fixture
            .store
            .insert_observation(tx, &schema, "operations-test", &observation)
            .await?;
        Ok(source)
    })
    .await
    .unwrap();
    let (status, scopes, _) = fixture
        .request(Method::GET, &format!("{BANK}/observations/scopes"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{scopes}");
    validate_schema("ObservationScopesResponse", &scopes);
    assert_eq!(scopes["scopes"], json!([{"tags":["topic"],"count":1}]));
    let (status, tree, _) = fixture
        .request(
            Method::GET,
            &format!("{BANK}/observations/tree?tags=topic&tags_match=exact"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{tree}");
    validate_schema("ObservationTreeFolder", &tree);
    assert_eq!(tree["observation_count"], 1);
    assert_eq!(
        tree["files"][1]["observations"][0]["text"],
        "Consolidated fact"
    );
    assert!(
        tree["files"][0]["content"]
            .as_str()
            .unwrap()
            .contains("Consolidated fact")
    );
    let (status, preview, _) = fixture
        .request(
            Method::POST,
            &format!("{BANK}/consolidation-strategies/preview"),
            Some(json!({"strategies":[
                {"scopes":[{"tags":["topic"],"tags_match":"exact"}],"max_observations_per_scope":3},
                {"scopes":[{"tags":["topic"]}],"observations_mission":"x"}
            ]})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    validate_schema("ConsolidationStrategiesPreview", &preview);
    assert_eq!(preview["strategies"][0]["claimed_count"], 1);
    assert_eq!(preview["strategies"][1]["claimed_count"], 0);
    assert_eq!(preview["strategies"][1]["rules"][0]["taken_count"], 1);
    let (status, clear, _) = fixture
        .request(
            Method::DELETE,
            &format!("{BANK}/memories/{source}/observations"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{clear}");
    validate_schema("ClearMemoryObservationsResponse", &clear);
    assert_eq!(clear["deleted_count"], 1);
    assert_eq!(
        fixture
            .store
            .get_units(&schema, "operations-test", &[source])
            .await
            .unwrap()
            .len(),
        1
    );
    let (status, submission, _) = fixture
        .request(Method::POST, &format!("{BANK}/consolidate"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{submission}");
    let (status, duplicate, _) = fixture
        .request(
            Method::POST,
            &format!("{BANK}/consolidate"),
            Some(json!({})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{duplicate}");
    validate_schema("ConsolidationResponse", &submission);
    validate_schema("ConsolidationResponse", &duplicate);
    assert_eq!(duplicate["operation_id"], submission["operation_id"]);
    assert_eq!(duplicate["deduplicated"], true);
    let (status, recover, _) = fixture
        .request(Method::POST, &format!("{BANK}/consolidation/recover"), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    validate_schema("RecoverConsolidationResponse", &recover);
    assert_eq!(recover["retried_count"], 0);
    let (status, all, _) = fixture
        .request(Method::DELETE, &format!("{BANK}/observations"), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    validate_schema("DeleteResponse", &all);
    assert_eq!(all["deleted_count"], 0);
    fixture.cleanup().await;
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 with pgvector"]
async fn worker_readiness_filters_irrelevant_deferred_and_missing_types() {
    let f = common::fixture().await;
    let schema = Schema::new(&f.schema).unwrap();
    f.store
        .ensure_bank(&schema, "ready-bank", &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let table = schema.qualify("async_operations");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {table}(bank_id,operation_type,task_payload,next_retry_at) VALUES
        ('ready-bank','batch_retain','{{}}',null),
        ('ready-bank','batch_retain','{{}}',null),
        ('ready-bank','consolidation','{{}}',now()+interval '1 hour'),
        ('ready-bank','webhook_delivery','{{}}',null)"
    )))
    .execute(f.store.pool())
    .await
    .unwrap();
    let names = [f.schema.as_str()];
    let types = ["consolidation", "retain", "batch_retain"];
    let ready = f
        .store
        .ready_operation_types(&names, &types, true)
        .await
        .unwrap();
    assert_eq!(
        ready,
        vec![(f.schema.clone(), Some(vec![String::from("batch_retain")]))]
    );
    assert_eq!(
        f.store
            .ready_operation_types(&names, &["retain"], true)
            .await
            .unwrap(),
        Vec::new()
    );
    let absent = format!("{}_gone", f.schema);
    let fallback = f
        .store
        .ready_operation_types(&[&absent, &f.schema], &types, true)
        .await
        .unwrap();
    assert_eq!(fallback.len(), 1);
    assert_eq!(fallback[0].0, f.schema);
    assert!(fallback[0].1.is_none());
    f.cleanup().await;
}
