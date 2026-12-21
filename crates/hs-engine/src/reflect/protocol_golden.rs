use super::*;
use crate::reflect::{
    ReflectRequest,
    prompt::{Availability, Prompts},
};
use hs_core::config::BankProfile;
use jiff::tz::TimeZone;
use std::collections::BTreeSet;

fn fields(schema: &Value) -> BTreeSet<&str> {
    schema["properties"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect()
}

#[test]
fn reflect_turn_names_and_arguments_match_pinned_reference() {
    let golden: Value =
        serde_json::from_str(include_str!("../../tests/golden/response_schemas.json")).unwrap();
    let reference = &golden["reflect_tools"];
    let prompts_golden: Vec<Value> =
        serde_json::from_str(include_str!("../../../../prompts/reflect__golden.json")).unwrap();
    let mut profile = prompts_golden[0]["profile"].clone();
    profile["bank_id"] = json!("fixture");
    let profile: BankProfile = serde_json::from_value(profile).unwrap();
    let request = ReflectRequest::default();
    let zone = TimeZone::UTC;
    let prompts = Prompts::new(
        &request,
        &profile,
        Vec::new(),
        None,
        &zone,
        "2026-12-19T06:00:00Z".parse().unwrap(),
        Availability {
            pages: true,
            observations: true,
            recall: true,
            expand: true,
        },
    );
    let turns = prompts.turns().unwrap();
    let free = serde_json::to_value(turns.turn(None).unwrap().0).unwrap();
    assert_eq!(free["title"], reference["free"]["name"]);
    assert_eq!(fields(&free), fields(&reference["free"]["schema"]));
    let variants = free["properties"]["call"]["anyOf"].as_array().unwrap();
    let named = reference["named"].as_object().unwrap();
    assert_eq!(variants.len(), named.len());
    for (name, expected) in named {
        let tool = serde_json::from_value(json!(name)).unwrap();
        // D-084: only the three tool names that can be forced by the live
        // native loop have eager named schemas. Every declaration is available
        // through the free turn, with the same reference argument names.
        if matches!(
            tool,
            ToolName::SearchMentalModels | ToolName::Recall | ToolName::Done
        ) {
            let schema = serde_json::to_value(turns.turn(Some(tool)).unwrap().0).unwrap();
            assert_eq!(schema["title"], expected["name"]);
            assert_eq!(fields(&schema), fields(&expected["schema"]));
        }
        assert!(variants.iter().any(|variant| {
            variant["properties"]["name"]["enum"][0] == expected["name"]
                && fields(&variant["properties"]["arguments"]) == fields(&expected["schema"])
        }));
    }
}
