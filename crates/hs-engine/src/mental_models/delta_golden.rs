use super::*;
use std::collections::{BTreeMap, BTreeSet};

fn fields(schema: &Value) -> BTreeSet<&str> {
    schema["properties"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect()
}

#[test]
fn delta_schema_operations_match_pinned_reference() {
    let golden: Value =
        serde_json::from_str(include_str!("../../tests/golden/response_schemas.json")).unwrap();
    let reference = &golden["models"]["delta_operations"]["schema"];
    let actual = serde_json::to_value(schema().unwrap()).unwrap();
    assert_eq!(fields(&actual), fields(reference));
    // D-087: Rig uses anyOf where the reference emits discriminated oneOf.
    // Resolve the operation variants and compare the complete declared field sets.
    let items = &actual["properties"]["operations"]["items"];
    let union = if let Some(pointer) = items["$ref"].as_str() {
        actual.pointer(pointer.strip_prefix('#').unwrap()).unwrap()
    } else {
        items
    };
    let mut actual_operations = BTreeMap::new();
    for variant in union["anyOf"].as_array().unwrap() {
        let variant = if let Some(pointer) = variant["$ref"].as_str() {
            actual.pointer(pointer.strip_prefix('#').unwrap()).unwrap()
        } else {
            variant
        };
        let op = variant["properties"]["op"]["const"].as_str().unwrap();
        actual_operations.insert(op, fields(variant));
    }
    let reference_operations =
        reference["properties"]["operations"]["items"]["discriminator"]["mapping"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(op, pointer)| {
                let variant = reference
                    .pointer(pointer.as_str().unwrap().strip_prefix('#').unwrap())
                    .unwrap();
                (op.as_str(), fields(variant))
            })
            .collect::<BTreeMap<_, _>>();
    assert_eq!(actual_operations, reference_operations);
}
