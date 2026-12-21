mod common;

use axum::http::{Method, StatusCode};
use common::{Fixture, fixture};
use serde_json::{Value, json};

async fn request(
    fixture: &Fixture,
    method: &str,
    path: &str,
    body: Value,
    status: StatusCode,
) -> Value {
    let (actual, value, _) = fixture
        .request(
            Method::from_bytes(method.as_bytes()).unwrap(),
            path,
            (!body.is_null()).then_some(body),
        )
        .await;
    assert_eq!(actual, status, "{method} {path}: {value}");
    value
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL 18 with pgvector"]
async fn banks_config_aliases_stats_and_legacy_contract() {
    let app = fixture().await;
    exercise_profile(&app).await;
    exercise_aliases(&app).await;
    exercise_stats(&app).await;
    exercise_delete(&app).await;
    app.cleanup().await;
}

async fn exercise_profile(app: &Fixture) {
    let base = "/v1/default/banks";
    let bank = format!("{base}/alpha");
    let config = format!("{bank}/config");
    let missing = format!("{base}/missing");
    request(
        app,
        "PUT",
        &format!("{base}/_reserved"),
        json!({}),
        StatusCode::BAD_REQUEST,
    )
    .await;
    request(
        app,
        "PATCH",
        &missing,
        json!({"name":"does not create"}),
        StatusCode::NOT_FOUND,
    )
    .await;
    request(app, "GET", &config, Value::Null, StatusCode::NOT_FOUND).await;
    request(
        app,
        "PUT",
        &bank,
        json!({"retain_chunk_size":-1}),
        StatusCode::BAD_REQUEST,
    )
    .await;
    request(app, "GET", &config, Value::Null, StatusCode::NOT_FOUND).await;
    let created = request(
        app,
        "PUT",
        &bank,
        json!({
            "name":"Alpha","mission":"Old way","reflect_mission":"New way","disposition":{
                "skepticism":2,"literalism":4,"empathy":5
            },"disposition_skepticism":3
        }),
        StatusCode::OK,
    )
    .await;
    assert_eq!(created["mission"], "New way");
    assert_eq!(
        created["disposition"],
        json!({"skepticism":3,"literalism":4,"empathy":5})
    );
    request(
        app,
        "GET",
        &format!("{bank}/profile"),
        Value::Null,
        StatusCode::GONE,
    )
    .await;
    request(
        app,
        "POST",
        &format!("{bank}/background"),
        json!({"content":"test"}),
        StatusCode::GONE,
    )
    .await;
    let saved = request(
        app,
        "PATCH",
        &config,
        json!({"updates":{"retain_chunk_size":3510}}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(saved["overrides"]["retain_chunk_size"], 3510);
    let renamed = request(
        app,
        "PATCH",
        &bank,
        json!({"name":"Renamed"}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(renamed["mission"], "New way");
    exercise_concurrent_profile(app, &bank, &config, base).await;
}

async fn exercise_concurrent_profile(app: &Fixture, bank: &str, config: &str, base: &str) {
    // An invalid config change must leave the name and the old config intact.
    request(
        app,
        "PATCH",
        bank,
        json!({"name":"Invalid","retain_chunk_size":0}),
        StatusCode::BAD_REQUEST,
    )
    .await;
    let unchanged = app
        .store
        .get_bank(&hs_store::Schema::new(&app.schema).unwrap(), "alpha")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(unchanged.name.as_deref(), Some("Renamed"));
    let (a, b) = tokio::join!(
        app.request(
            Method::PATCH,
            bank,
            Some(json!({"name":"Concurrent","retain_chunk_size":3600}))
        ),
        app.request(
            Method::PATCH,
            bank,
            Some(json!({"reflect_mission":"Concurrent mission"}))
        ),
    );
    assert_eq!(a.0, StatusCode::OK, "{}", a.1);
    assert_eq!(b.0, StatusCode::OK, "{}", b.1);
    let listed = request(app, "GET", base, Value::Null, StatusCode::OK).await;
    let alpha = listed["banks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["bank_id"] == "alpha")
        .unwrap();
    assert_eq!(alpha["name"], "Concurrent");
    assert_eq!(alpha["mission"], "Concurrent mission");
    let saved = request(app, "GET", config, Value::Null, StatusCode::OK).await;
    assert_eq!(saved["overrides"]["retain_chunk_size"], 3600);
    assert_eq!(saved["overrides"]["reflect_mission"], "Concurrent mission");
}

async fn exercise_aliases(app: &Fixture) {
    let base = "/v1/default/banks";
    let aliases = format!("{base}/alpha/aliases");
    let response = request(
        app,
        "POST",
        &aliases,
        json!({"alias":"one","primary":true}),
        StatusCode::CREATED,
    )
    .await;
    assert_eq!(response["aliases"], json!([{"alias":"one","primary":true}]));
    request(
        app,
        "POST",
        &aliases,
        json!({"alias":"one"}),
        StatusCode::CONFLICT,
    )
    .await;
    request(
        app,
        "POST",
        &aliases,
        json!({"alias":"two","primary":true}),
        StatusCode::CREATED,
    )
    .await;
    let list = request(
        app,
        "GET",
        &format!("{base}?q=one"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_eq!(list["total"], 1);
    assert_eq!(list["banks"][0]["bank_id"], "alpha");
    assert_eq!(list["banks"][0]["display_alias"], "two");
    assert_eq!(list["banks"][0]["matched_aliases"], json!(["one"]));
    let result = request(
        app,
        "PATCH",
        &format!("{base}/one/aliases/one"),
        json!({"primary":true}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(
        result["aliases"],
        json!([{"alias":"one","primary":true},{"alias":"two","primary":false}])
    );
}

async fn exercise_stats(app: &Fixture) {
    let base = "/v1/default/banks";
    let bank = format!("{base}/alpha");
    request(
        app,
        "POST",
        &format!("{bank}/health/llm"),
        Value::Null,
        StatusCode::NOT_FOUND,
    )
    .await;
    let mut fact = hs_store::NewUnit::new(
        "Saved design decision".into(),
        hs_core::types::FactType::World,
    );
    fact.mentioned_at = Some("2025-01-01T12:34:56Z".parse().unwrap());
    let schema = hs_store::Schema::new(&app.schema).unwrap();
    app.store
        .with_bank_commit(&schema, "alpha", async |tx| {
            app.store
                .insert_facts_batch(tx, &schema, "alpha", &[fact])
                .await
        })
        .await
        .unwrap();
    let result = request(
        app,
        "GET",
        &format!("{base}/one/stats"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_eq!(result["bank_id"], "alpha");
    assert_eq!(result["total_nodes"], 1);
    assert_eq!(result["nodes_by_fact_type"]["world"], 1);
    assert_eq!(result["pending_consolidation"], 1);
    let timeseries = request(
        app,
        "GET",
        &format!("{bank}/stats/memories-timeseries?period=1h"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_eq!(timeseries["buckets"].as_array().unwrap().len(), 60);
    assert_eq!(
        timeseries["buckets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|bucket| bucket["world"].as_i64().unwrap())
            .sum::<i64>(),
        1
    );
    let summary = request(
        app,
        "GET",
        &format!("{bank}/stats/summary?start_date=2025-01-01&end_date=2025-01-02"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_eq!(
        summary["hours"],
        json!([{"time":"2025-01-01T12:00:00+00:00","world":1,"experience":0,"observation":0}])
    );
    assert_eq!(summary["first_memory"]["text"], "Saved design decision");
    assert_eq!(summary["documents"], 0);
    assert_eq!(summary["entities"], json!([]));
}

async fn exercise_delete(app: &Fixture) {
    let base = "/v1/default/banks";
    let bank = format!("{base}/alpha");
    let config = format!("{bank}/config");
    request(
        app,
        "DELETE",
        &format!("{base}/one/aliases/one"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    request(
        app,
        "GET",
        &format!("{base}/one/config"),
        Value::Null,
        StatusCode::NOT_FOUND,
    )
    .await;
    let reset = request(app, "DELETE", &config, Value::Null, StatusCode::OK).await;
    assert_eq!(reset["overrides"], json!({}));
    request(app, "DELETE", &bank, Value::Null, StatusCode::OK).await;
    request(
        app,
        "GET",
        &format!("{base}/two/stats"),
        Value::Null,
        StatusCode::NOT_FOUND,
    )
    .await;
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL 18 with pgvector"]
async fn alias_and_canonical_bank_cannot_claim_same_name_concurrently() {
    use hs_core::Error;
    use hs_store::{BankDefaults, Schema};
    use std::time::Duration;
    use tokio::sync::oneshot;

    let app = fixture().await;
    let schema = Schema::new(&app.schema).unwrap();
    app.store
        .ensure_bank(&schema, "target", &BankDefaults::default())
        .await
        .unwrap();

    let (created, creation_ready) = oneshot::channel();
    let (release, released) = oneshot::channel();
    let canonical = app
        .store
        .with_bank_commit(&schema, "collision", async |tx| {
            let (_, created_now) = app
                .store
                .ensure_bank_in(tx, &schema, "collision", &BankDefaults::default())
                .await?;
            assert!(created_now);
            created.send(()).unwrap();
            released.await.unwrap();
            Ok(())
        });
    let alias = async {
        creation_ready.await.unwrap();
        let claim = app
            .store
            .create_bank_alias(&schema, "target", "collision", false);
        tokio::pin!(claim);

        // Observe the contender reach the name lock while the canonical insert is
        // still uncommitted. An implementation that inserts without the lock wins
        // this race prematurely, before the conflicting canonical row is visible.
        let waiting = async {
            loop {
                let blocked: bool = sqlx::query_scalar(
                    "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype='advisory'
                      AND NOT granted AND objsubid=2
                      AND classid=hashtext($1)::oid AND objid=hashtext($2)::oid)",
                )
                .bind(schema.as_str())
                .bind("collision")
                .fetch_one(app.store.pool())
                .await
                .unwrap();
                if blocked {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let early = tokio::select! {
            result = &mut claim => Some(result),
            () = waiting => None,
        };
        release.send(()).unwrap();
        match early {
            Some(result) => result,
            None => claim.await,
        }
    };
    let (canonical, alias) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(canonical, alias)
    })
    .await
    .expect("contenders must complete");
    canonical.unwrap();
    assert!(matches!(alias, Err(Error::Conflict(_))));
    assert_eq!(
        app.store
            .list_bank_aliases(&schema, "target")
            .await
            .unwrap(),
        [] as [hs_store::BankAliasEntry; 0]
    );
    assert_eq!(
        app.store
            .resolve_alias(&schema, "collision")
            .await
            .unwrap()
            .as_deref(),
        Some("collision")
    );

    app.store
        .create_bank_alias(&schema, "target", "alias-first", false)
        .await
        .unwrap();
    assert!(matches!(
        app.store
            .ensure_bank(&schema, "alias-first", &BankDefaults::default())
            .await,
        Err(Error::Conflict(_))
    ));
    assert!(
        app.store
            .get_bank(&schema, "alias-first")
            .await
            .unwrap()
            .is_none()
    );
    app.cleanup().await;
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL 18 with pgvector"]
async fn session_and_knowledge_feature_flags_match_routes() {
    let disabled = common::fixture_with(|config| {
        config.enable_kb = false;
    })
    .await;
    let (status, version, _) = disabled.request(Method::GET, "/version", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(version["features"]["sessions"], false);
    assert_eq!(version["features"]["knowledge_banks"], false);
    for path in [
        "/v1/default/banks/default/sessions",
        "/v1/default/knowledge-banks",
    ] {
        let (status, body, _) = disabled.request(Method::GET, path, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path}: {body}");
    }
    disabled.cleanup().await;

    let enabled = common::fixture_with(|config| {
        config.enable_sessions = true;
        config.enable_kb = true;
        config.kb_embeddings_provider = "text".into();
    })
    .await;
    let (status, version, _) = enabled.request(Method::GET, "/version", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(version["features"]["sessions"], true);
    assert_eq!(version["features"]["knowledge_banks"], true);
    let (status, body, _) = enabled
        .request(Method::GET, "/v1/default/knowledge-banks", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    enabled.cleanup().await;
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL 18 with pgvector"]
#[allow(clippy::too_many_lines)] // The first-write and recreated-bank assertions share one scenario.
async fn default_bank_template_is_applied_on_first_write_and_keeps_explicit_overrides() {
    let app = common::fixture_with(|config| {
        config.default_bank_template=Some(json!({
            "version":"1",
            "bank":{"retain_chunk_size":1024,"reflect_mission":"Track the repository"},
            "mental_models":[{"id":"welcome","name":"Welcome","source_query":"What was learned?"}],
            "directives":[{"name":"House rules","content":"Use the terminology of the repository"}]
        }).as_object().unwrap().clone());
    })
    .await;
    let base = "/v1/default/banks/folder-first";
    request(
        &app,
        "POST",
        &format!("{base}/pages/folders"),
        json!({"name":"Initiatives"}),
        StatusCode::CREATED,
    )
    .await;
    let config = request(
        &app,
        "GET",
        &format!("{base}/config"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_eq!(
        config["overrides"],
        json!({"retain_chunk_size":1024,"reflect_mission":"Track the repository"})
    );
    let template = request(
        &app,
        "GET",
        &format!("{base}/export"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_eq!(template["mental_models"][0]["id"], "welcome");
    assert_eq!(template["directives"][0]["name"], "House rules");
    request(
        &app,
        "POST",
        &format!("{base}/pages/folders"),
        json!({"name":"Another"}),
        StatusCode::CREATED,
    )
    .await;
    let template = request(
        &app,
        "GET",
        &format!("{base}/export"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_eq!(template["mental_models"].as_array().unwrap().len(), 1);
    assert_eq!(template["directives"].as_array().unwrap().len(), 1);

    let config_first = "/v1/default/banks/config-first";
    let config = request(
        &app,
        "PATCH",
        &format!("{config_first}/config"),
        json!({"updates":{"retain_chunk_size":2048}}),
        StatusCode::OK,
    )
    .await;
    assert_eq!(
        config["overrides"],
        json!({"retain_chunk_size":2048,"reflect_mission":"Track the repository"})
    );
    let template = request(
        &app,
        "GET",
        &format!("{config_first}/export"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert_eq!(template["directives"][0]["name"], "House rules");

    let schema = hs_store::Schema::new(&app.schema).unwrap();
    let old = app
        .store
        .get_bank_identity(&schema, "folder-first")
        .await
        .unwrap()
        .unwrap();
    app.store
        .delete_bank(&schema, "folder-first")
        .await
        .unwrap();
    app.store
        .ensure_bank(&schema, "folder-first", &hs_store::BankDefaults::default())
        .await
        .unwrap();
    let ctx = hs_core::RequestContext {
        schema: Some(app.schema.clone()),
        ..Default::default()
    };
    app.engine
        .apply_default_bank_resources("folder-first", Some(old), &ctx)
        .await;
    let template = request(
        &app,
        "GET",
        &format!("{base}/export"),
        Value::Null,
        StatusCode::OK,
    )
    .await;
    assert!(template["mental_models"].is_null());
    assert!(template["directives"].is_null());
    app.cleanup().await;
}
