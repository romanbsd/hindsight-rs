use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock},
};

use axum::{
    Router,
    handler::Handler,
    routing::{self, MethodRouter},
};
use serde_json::Value;

use crate::AppState;

pub(crate) fn reference() -> &'static Value {
    static REFERENCE: OnceLock<Value> = OnceLock::new();
    REFERENCE.get_or_init(|| {
        serde_json::from_str(include_str!("../../../docs/reference/openapi.json"))
            .expect("checked-in OpenAPI contract must be valid")
    })
}

/// D-093: register each handler and its operation in one place. The operation metadata is
/// maintained in the reference contract and filtered to the implemented surface.
#[derive(Default)]
pub(crate) struct Routes {
    pub router: Router<Arc<AppState>>,
    pub admissions: BTreeMap<&'static str, AdmissionLane>,
    operations: BTreeSet<(&'static str, &'static str)>,
}

#[derive(Clone, Copy)]
pub(crate) enum AdmissionLane {
    Retain,
    Recall,
    Reflect,
}

macro_rules! method {
    ($name:ident) => {
        pub fn $name<H, T>(&mut self, path: &'static str, handler: H)
        where
            H: Handler<T, Arc<AppState>>,
            T: 'static,
        {
            self.add(path, stringify!($name), routing::$name(handler));
        }
    };
}

impl Routes {
    method!(get);
    method!(post);
    method!(put);
    method!(patch);
    method!(delete);

    pub fn post_admitted<H, T>(&mut self, path: &'static str, handler: H, lane: AdmissionLane)
    where
        H: Handler<T, Arc<AppState>>,
        T: 'static,
    {
        self.post(path, handler);
        self.admissions.insert(path, lane);
    }

    fn add(
        &mut self,
        path: &'static str,
        method: &'static str,
        router: MethodRouter<Arc<AppState>>,
    ) {
        assert!(
            operation(path, method).is_some(),
            "Route missing from the reference contract: {method} {path}"
        );
        self.router = std::mem::take(&mut self.router).route(path, router);
        self.operations.insert((path, method));
    }

    pub fn openapi(&self) -> Value {
        let mut document = reference().clone();
        if let Some(paths) = document["paths"].as_object_mut() {
            paths.retain(|path, methods| {
                if let Some(methods) = methods.as_object_mut() {
                    methods.retain(|method, _| {
                        self.operations.contains(&(path.as_str(), method.as_str()))
                    });
                    !methods.is_empty()
                } else {
                    false
                }
            });
        }
        document
    }
}

pub(crate) fn schema(value: &'static Value) -> &'static Value {
    value
        .get("$ref")
        .and_then(Value::as_str)
        .and_then(|path| path.strip_prefix('#'))
        .and_then(|path| reference().pointer(path))
        .unwrap_or(value)
}

#[derive(Clone, Copy)]
pub(crate) enum QueryKind {
    Integer,
    Boolean,
    Array,
    Text,
}
pub(crate) struct QueryParameter {
    pub kind: QueryKind,
    pub default: Option<&'static Value>,
}
impl QueryParameter {
    fn from_schema(parameter: &'static Value) -> Self {
        let schema = &parameter["schema"];
        let kind = schema["type"].as_str().or_else(|| {
            schema["anyOf"]
                .as_array()?
                .iter()
                .find_map(|value| value["type"].as_str().filter(|kind| *kind != "null"))
        });
        Self {
            kind: match kind {
                Some("integer") => QueryKind::Integer,
                Some("boolean") => QueryKind::Boolean,
                Some("array") => QueryKind::Array,
                _ => QueryKind::Text,
            },
            default: schema.get("default"),
        }
    }
}
pub(crate) struct Operation {
    // A path parameter is recognized for ignored-parameter reporting but never deserialized as a query parameter.
    pub(crate) has_query: bool,
    pub(crate) parameters: BTreeMap<&'static str, Option<QueryParameter>>,
    pub(crate) required_query_fields: Vec<&'static str>,
    pub(crate) body_fields: Option<&'static serde_json::Map<String, Value>>,
    pub(crate) required_body_fields: Vec<&'static str>,
    pub(crate) body_required: bool,
}
type MethodIndex = BTreeMap<&'static str, Operation>;
static OPERATIONS: OnceLock<BTreeMap<&'static str, MethodIndex>> = OnceLock::new();

pub(crate) fn operation(path: &str, method: &str) -> Option<&'static Operation> {
    OPERATIONS
        .get_or_init(|| {
            reference()["paths"]
                .as_object()
                .expect("reference paths are an object")
                .iter()
                .map(|(path, methods)| {
                    let methods = methods
                        .as_object()
                        .expect("reference operations are an object")
                        .iter()
                        .map(|(method, operation)| {
                            let parameters = operation["parameters"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(|param| {
                                    Some((
                                        param["name"].as_str()?,
                                        (param["in"] == "query")
                                            .then(|| QueryParameter::from_schema(param)),
                                    ))
                                })
                                .collect();
                            let body = schema(
                                &operation["requestBody"]["content"]["application/json"]["schema"],
                            );
                            let body = body["anyOf"]
                                .as_array()
                                .and_then(|variants| {
                                    variants
                                        .iter()
                                        .map(schema)
                                        .find(|schema| schema["type"] == "object")
                                })
                                .unwrap_or(body);
                            (
                                method.as_str(),
                                Operation {
                                    has_query: operation["parameters"]
                                        .as_array()
                                        .into_iter()
                                        .flatten()
                                        .any(|param| param["in"] == "query"),
                                    parameters,
                                    required_query_fields: operation["parameters"]
                                        .as_array()
                                        .into_iter()
                                        .flatten()
                                        .filter(|param| {
                                            param["in"] == "query" && param["required"] == true
                                        })
                                        .filter_map(|param| param["name"].as_str())
                                        .collect(),
                                    body_fields: body["properties"].as_object(),
                                    required_body_fields: body["required"]
                                        .as_array()
                                        .into_iter()
                                        .flatten()
                                        .filter_map(Value::as_str)
                                        .collect(),
                                    body_required: operation["requestBody"]["required"] == true,
                                },
                            )
                        })
                        .collect();
                    (path.as_str(), methods)
                })
                .collect()
        })
        .get(path)?
        .get(method)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_reference_method_is_registered_or_explicitly_staged() {
        let pending: BTreeSet<_> = include_str!("../../../tests/openapi-pending.txt")
            .lines()
            .filter_map(|line| line.split('#').next())
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect();
        let mut removed = BTreeSet::new();
        let mut expected = reference().clone();
        expected["paths"]
            .as_object_mut()
            .unwrap()
            .retain(|_, methods| {
                let methods = methods.as_object_mut().unwrap();
                methods.retain(|_, op| {
                    let id = op["operationId"].as_str().unwrap();
                    if pending.contains(id) {
                        removed.insert(id.to_owned());
                        false
                    } else {
                        true
                    }
                });
                !methods.is_empty()
            });
        assert_eq!(
            removed.iter().map(String::as_str).collect::<BTreeSet<_>>(),
            pending
        );
        assert_eq!(&expected, crate::openapi());
    }
}
