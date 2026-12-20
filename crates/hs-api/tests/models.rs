//! Doc 11 mental model, page and directive route contracts.
mod common;

use axum::http::{Method, StatusCode};
use serde_json::{Value, json};

#[test]
fn model_routes_cover_reference_paths() {
    let actual = hs_api::openapi();
    let reference: Value =
        serde_json::from_str(include_str!("../../../docs/reference/openapi.json")).unwrap();
    for (path, operations) in reference["paths"].as_object().unwrap() {
        if ["/mental-models", "/pages", "/knowledge-base", "/directives"]
            .iter()
            .any(|group| path.contains(group))
        {
            for method in operations.as_object().unwrap().keys() {
                assert_eq!(
                    actual["paths"][path][method], operations[method],
                    "{method} {path}"
                );
            }
        }
    }
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn model_list_details_and_page_aliases() {
    let f = common::fixture().await;
    let base = "/v1/default/banks/models-bank";
    let models = format!("{base}/mental-models");
    let (status,model,_) = f.request(Method::POST, &models, Some(json!({"id":"status","name":"Status","source_query":"Project status","tags":["alpha"],"content":"must be ignored"}))).await;
    assert_eq!(status, StatusCode::OK, "{model}");
    common::validate_schema("CreateMentalModelResponse", &model);
    assert_eq!(model["mental_model_id"], "status");
    assert!(model["operation_id"].is_string());
    let (_, folder, _) = f
        .request(
            Method::POST,
            &format!("{base}/knowledge-base/folders"),
            Some(json!({"name":"Projects"})),
        )
        .await;
    common::validate_schema("PageNode", &folder);
    let parent = folder["id"].as_str().unwrap();
    let (status,page,_) = f.request(Method::POST, &format!("{base}/pages"), Some(json!({"name":"Alpha","source_query":"What is alpha?","parent_id":parent,"tags":["alpha","type:project"]}))).await;
    common::validate_schema("CreatePageResponse", &page);
    assert_eq!(status, StatusCode::CREATED, "{page}");
    let id = page["page_id"].as_str().unwrap();
    let backing = page["mental_model_id"].as_str().unwrap();
    let (status, list, _) = f
        .request(
            Method::GET,
            &format!("{models}?detail=basic&limit=1&tags=alpha"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{list}");
    common::validate_schema("MentalModelListResponse", &list);
    assert_eq!(list["total"], 2);
    assert_eq!(list["items"].as_array().unwrap().len(), 1);
    assert!(list["items"][0]["content"].is_null());
    assert!(list["items"][0]["is_stale"].is_null());
    let (_, list, _) = f
        .request(
            Method::GET,
            &format!("{models}?exclude_knowledge_pages=true"),
            None,
        )
        .await;
    assert_eq!(list["total"], 1);
    assert_eq!(list["items"][0]["id"], "status");
    assert_eq!(list["items"][0]["is_page"], false);
    let (_, past_end, _) = f
        .request(Method::GET, &format!("{models}?offset=10"), None)
        .await;
    assert_eq!(past_end["total"], 2);
    assert_eq!(past_end["items"], json!([]));
    let (_, model, _) = f
        .request(
            Method::GET,
            &format!("{models}/{backing}?detail=full"),
            None,
        )
        .await;
    common::validate_schema("MentalModelResponse", &model);
    assert_eq!(model["is_page"], true);
    assert_eq!(model["is_knowledge_page"], true);
    assert_eq!(model["content"], "");
    assert!(model["is_stale"].is_boolean());
    let (_, model, _) = f
        .request(Method::GET, &format!("{models}/status"), None)
        .await;
    assert_eq!(model["content"], "");
    let (status, queued, _) = f
        .request(Method::POST, &format!("{models}/status/refresh"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{queued}");
    common::validate_schema("AsyncOperationSubmitResponse", &queued);
    assert_eq!(queued["status"], "queued");
    let (status, _, _) = f
        .request(
            Method::POST,
            &format!("{models}/status/refresh"),
            Some(json!({"mode":"delta"})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_page_routes(&f, base, parent, id).await;
    assert_model_mutations(&f, &models).await;
    f.cleanup().await;
}

async fn assert_model_mutations(f: &common::Fixture, models: &str) {
    let model = format!("{models}/status");
    let (status, updated, _) = f
        .request(
            Method::PATCH,
            &model,
            Some(json!({"name":"Updated","trigger":{"mode":"delta"}})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    common::validate_schema("MentalModelResponse", &updated);
    assert_eq!(updated["trigger"]["mode"], "delta");
    assert_eq!(updated["name"], "Updated");
    assert!(updated["trigger"].get("scope_tag_groups").is_none());
    let (status, hits, _) = f
        .request(Method::GET, &format!("{models}/search?q=Updated"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{hits}");
    assert_eq!(hits["total"], 1);
    common::validate_schema("MentalModelSearchResponse", &hits);
    assert_eq!(hits["results"][0]["id"], "status");
    assert!(hits["results"][0].get("mental_model_id").is_none());
    let (status, cleared, _) = f
        .request(Method::POST, &format!("{model}/clear"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{cleared}");
    assert_eq!(cleared["content"], "");
    let (status, history, _) = f
        .request(Method::GET, &format!("{model}/history"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{history}");
    assert!(history.is_array());
    let (status, _, _) = f.request(Method::DELETE, &model, None).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _, _) = f
        .request(Method::POST, &format!("{model}/dry-run-refresh"), None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

async fn assert_page_routes(f: &common::Fixture, base: &str, parent: &str, id: &str) {
    let (_, canonical, _) = f
        .request(
            Method::GET,
            &format!("{base}/pages/tree?detail=basic"),
            None,
        )
        .await;
    let (_, alias, _) = f
        .request(
            Method::GET,
            &format!("{base}/knowledge-base/tree?detail=basic"),
            None,
        )
        .await;
    common::validate_schema("PageTreeResponse", &canonical);
    assert_eq!(canonical, alias);
    assert_eq!(canonical["roots"][0]["id"], parent);
    assert_eq!(canonical["roots"][0]["children"][0]["id"], id);
    assert!(canonical["roots"][0]["children"][0]["is_stale"].is_null());
    assert_eq!(
        canonical["roots"][0]["children"][0]["description"],
        "What is alpha?"
    );
    let (status, metadata, _) = f
        .request(Method::GET, &format!("{base}/pages/tree?tags=alpha"), None)
        .await;
    assert_eq!(status, StatusCode::OK, "{metadata}");
    assert_eq!(
        metadata["roots"][0]["children"][0]["description"],
        "What is alpha?"
    );
    assert!(metadata["roots"][0]["children"][0]["is_stale"].is_boolean());
    let (status, page, _) = f
        .request(
            Method::GET,
            &format!("{base}/knowledge-base/pages/{id}"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{page}");
    common::validate_schema("PageResponse", &page);
    assert_eq!(page["type"], "project");
    assert_eq!(page["tags"], json!(["alpha"]));
    let markdown = page["markdown"].as_str().unwrap();
    assert!(markdown.contains(id) && markdown.contains("No content yet."));
    let (status, moved, _) = f
        .request(
            Method::PATCH,
            &format!("{base}/pages/nodes/{id}"),
            Some(json!({"parent_id":null,"name":"Renamed"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{moved}");
    common::validate_schema("PageNode", &moved);
    assert_eq!(moved["name"], "Renamed");
    assert!(moved["parent_id"].is_null());
    let (status, bundle, _) = f
        .request(Method::GET, &format!("{base}/knowledge-base/export"), None)
        .await;
    common::validate_schema("PageBundleResponse", &bundle);
    assert_eq!(status, StatusCode::OK, "{bundle}");
    assert!(bundle["files"].as_array().unwrap().iter().any(|file| {
        file["content"]
            .as_str()
            .is_some_and(|s| s.contains("Renamed"))
    }));
    let (_, hits, _) = f
        .request(
            Method::GET,
            &format!("{base}/pages/search?q=Renamed&tags=type%3Aproject&tags_match=all_strict"),
            None,
        )
        .await;
    assert_eq!(hits["total"], 1);
    common::validate_schema("PageSearchResponse", &hits);
    assert_eq!(hits["results"][0]["id"], id);
    let (status, deleted, _) = f
        .request(
            Method::DELETE,
            &format!("{base}/knowledge-base/nodes/{id}"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{deleted}");
    assert_eq!(deleted["status"], "deleted");
    let (status, _, _) = f
        .request(Method::GET, &format!("{base}/pages/{id}"), None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn directive_pagination_active_and_tag_filters() {
    let f = common::fixture().await;
    let url = "/v1/default/banks/directive-bank/directives";
    let (status, global, _) = f
        .request(
            Method::POST,
            url,
            Some(json!({"name":"Global","content":"Use citations"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{global}");
    common::validate_schema("DirectiveResponse", &global);
    assert!(global["is_active"].as_bool().unwrap());
    let (_, tagged, _) = f
        .request(
            Method::POST,
            url,
            Some(json!({"name":"Team","content":"Be concise","tags":["alpha"],"priority":4})),
        )
        .await;
    let id = tagged["id"].as_str().unwrap();
    let (_,inactive,_) = f.request(Method::POST,url,Some(json!({"name":"Inactive","content":"Old guidance","tags":["alpha"],"is_active":false}))).await;
    assert_eq!(inactive["is_active"], false);
    let (status, list, _) = f
        .request(
            Method::GET,
            &format!("{url}?limit=1&tags=alpha&tags_match=exact"),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{list}");
    assert_eq!(list["total"], 2);
    common::validate_schema("DirectiveListResponse", &list);
    assert_eq!(list["items"][0]["id"], id);
    let (_, list, _) = f
        .request(
            Method::GET,
            &format!("{url}?active_only=false&offset=100"),
            None,
        )
        .await;
    assert_eq!(list["total"], 3);
    let (status, updated, _) = f
        .request(
            Method::PATCH,
            &format!("{url}/{id}"),
            Some(json!({"is_active":false,"content":"Updated"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{updated}");
    assert_eq!(updated["content"], "Updated");
    assert_eq!(updated["is_active"], false);
    let (_, retrieved, _) = f.request(Method::GET, &format!("{url}/{id}"), None).await;
    assert_eq!(retrieved, updated);
    let (status, _, _) = f
        .request(Method::DELETE, &format!("{url}/{id}"), None)
        .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _, _) = f.request(Method::GET, &format!("{url}/{id}"), None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _, _) = f
        .request(Method::GET, &format!("{url}/invalid-uuid"), None)
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    f.cleanup().await;
}
