use super::*;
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
fn consolidation_response_fields_match_pinned_schemas() {
    let golden: Value =
        serde_json::from_str(include_str!("../../tests/golden/response_schemas.json")).unwrap();
    let models = &golden["models"];
    for (strict, fixture) in [
        (false, "consolidation_facts_constrained"),
        (true, "consolidation_facts_strict"),
    ] {
        let reference = &models[fixture]["schema"];
        let actual = serde_json::to_value(schema(2, strict).unwrap()).unwrap();
        assert_eq!(fields(&actual), fields(reference));
        let fact = &actual["properties"]["facts"]["items"];
        let reference_fact = &reference["$defs"]["_Fact"];
        assert_eq!(fields(fact), fields(reference_fact));
        for name in ["fact_id", "kind", "adds"] {
            let values = |model: &Value| {
                model["properties"][name]["enum"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|item| item.as_str().unwrap().to_owned())
                    .collect::<BTreeSet<_>>()
            };
            assert_eq!(values(fact), values(reference_fact));
        }
        assert_eq!(
            fields(&actual["properties"]["deletes"]["items"]),
            fields(&reference["$defs"]["_DeleteAction"])
        );
        let existing = &fact["properties"]["existing"]["items"];
        if strict {
            for (index, name) in ["_UnrelatedChange", "_RepeatChange", "_RewriteChange"]
                .into_iter()
                .enumerate()
            {
                assert_eq!(
                    fields(&existing["anyOf"][index]),
                    fields(&reference["$defs"][name])
                );
            }
        } else {
            assert_eq!(fields(existing), fields(&reference["$defs"]["_Change"]));
        }
    }
}
