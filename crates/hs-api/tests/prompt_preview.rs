//! Provider-free prompt preview contract.
mod common;
use axum::http::{Method, StatusCode};
use hs_store::Schema;
use serde_json::{Value, json};

fn message(preview: &Value, role: &str) -> String {
    preview["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == role)
        .flat_map(|m| m["blocks"].as_array().unwrap())
        .filter(|b| b["active"] == true)
        .map(|b| b["text"].as_str().unwrap())
        .collect()
}
#[tokio::test]
#[ignore = "requires PostgreSQL 18 + pgvector"]
async fn preview_renders_actual_prompts_and_strategies_without_a_provider() {
    let f = common::fixture().await;
    let bank = "/v1/default/banks/preview-bank";
    let url = format!("{bank}/prompts/preview");
    let (status, preview, _) = f.request(Method::POST, &url, Some(json!({}))).await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    common::validate_schema("PromptPreviewResponse", &preview);
    assert!(message(&preview, "user").contains("«the text being retained»"));
    assert!(preview["response_schema"].is_object());
    assert!(
        f.store
            .get_bank(&Schema::new(&f.schema).unwrap(), "preview-bank")
            .await
            .unwrap()
            .is_none()
    );
    let (status,config,_) = f.request(Method::PATCH,&format!("{bank}/config"),Some(json!({"updates":{"retain_mission":"Keep launch plans.","observations_mission":"Combine launch plans.","reflect_mission":"Answer about launch plans.","retain_strategies":{"verbatim_chunks":{"retain_extraction_mode":"chunks"}}}}))).await;
    assert_eq!(status, StatusCode::OK, "{config}");
    let (status, preview, _) = f
        .request(Method::POST, &url, Some(json!({"operation":"retain"})))
        .await;
    assert_eq!(status, StatusCode::OK, "{preview}");
    common::validate_schema("PromptPreviewResponse", &preview);
    assert!(message(&preview, "user").contains("Keep launch plans."));
    assert!(!message(&preview, "system").contains("Keep launch plans."));
    assert_eq!(preview["strategies"], json!(["verbatim_chunks"]));
    let mission = preview["messages"][1]["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["field"] == "retain_mission")
        .unwrap();
    assert_eq!(mission["editable"], true);
    assert_eq!(mission["active"], true);
    let (_, chunks, _) = f
        .request(
            Method::POST,
            &url,
            Some(json!({"strategy":"verbatim_chunks"})),
        )
        .await;
    common::validate_schema("PromptPreviewResponse", &chunks);
    assert_eq!(chunks["strategy"], "verbatim_chunks");
    assert!(chunks["skipped_reason"].is_string());
    assert_eq!(message(&chunks, "system"), "");
    let (_, consolidation, _) = f
        .request(
            Method::POST,
            &url,
            Some(json!({"operation":"consolidation"})),
        )
        .await;
    common::validate_schema("PromptPreviewResponse", &consolidation);
    assert!(message(&consolidation, "user").contains("Combine launch plans."));
    assert!(
        message(&consolidation, "user").contains("«the batch of new facts being consolidated»")
    );
    assert!(!message(&consolidation, "system").contains("Combine launch plans."));
    let (status, directive, _) = f
        .request(
            Method::POST,
            &format!("{bank}/directives"),
            Some(json!({"name":"Hard rule","content":"Always cite launch evidence."})),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{directive}");
    let (_, reflect, _) = f
        .request(Method::POST, &url, Some(json!({"operation":"reflect"})))
        .await;
    common::validate_schema("PromptPreviewResponse", &reflect);
    assert!(message(&reflect, "system").contains("Always cite launch evidence."));
    assert!(message(&reflect, "system").contains("Answer about launch plans."));
    assert!(message(&reflect, "user").contains("«the question being asked»"));
    f.cleanup().await;
}
