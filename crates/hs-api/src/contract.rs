use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock},
};

use axum::{
    Router,
    handler::Handler,
    http::{Method, StatusCode},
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

/// HTTP metadata shared by the router and direct MCP invocation.
pub(crate) struct Endpoint {
    pub path: &'static str,
    pub method: Method,
    pub lane: Option<AdmissionLane>,
    pub status: StatusCode,
    contract: OnceLock<&'static Operation>,
}

impl Endpoint {
    const fn new(
        path: &'static str,
        method: Method,
        lane: Option<AdmissionLane>,
        status: StatusCode,
    ) -> Self {
        Self {
            path,
            method,
            lane,
            status,
            contract: OnceLock::new(),
        }
    }
    fn method_name(&self) -> &'static str {
        match self.method {
            Method::GET => "get",
            Method::POST => "post",
            Method::PATCH => "patch",
            Method::PUT => "put",
            Method::DELETE => "delete",
            _ => unreachable!("shared endpoint method"),
        }
    }
    pub fn operation(&self) -> &'static Operation {
        self.contract.get_or_init(|| {
            operation(self.path, self.method_name()).expect("shared endpoint is in OpenAPI")
        })
    }
}

pub(crate) mod endpoints {
    use super::{AdmissionLane, Endpoint, Method, StatusCode};
    pub(crate) static LIST_BANKS: Endpoint =
        Endpoint::new("/v1/default/banks", Method::GET, None, StatusCode::OK);
    pub(crate) static BANK_STATS: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/stats",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static DELETE_BANK: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}",
        Method::DELETE,
        None,
        StatusCode::OK,
    );
    pub(crate) static RETAIN: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/memories",
        Method::POST,
        Some(AdmissionLane::Retain),
        StatusCode::OK,
    );
    pub(crate) static PUT_BANK: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}",
        Method::PUT,
        None,
        StatusCode::OK,
    );
    pub(crate) static RECALL: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/memories/recall",
        Method::POST,
        Some(AdmissionLane::Recall),
        StatusCode::OK,
    );
    pub(crate) static REFLECT: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/reflect",
        Method::POST,
        Some(AdmissionLane::Reflect),
        StatusCode::OK,
    );
    pub(crate) static CLEAR_MEMORIES: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/memories",
        Method::DELETE,
        None,
        StatusCode::OK,
    );
    pub(crate) static LIST_MEMORIES: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/memories/list",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static GET_MEMORY: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/memories/{memory_id}",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static LIST_TAGS: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/tags",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static LIST_DOCUMENTS: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/documents",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static GET_DOCUMENT: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/documents/{document_id}",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static DELETE_DOCUMENT: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/documents/{document_id}",
        Method::DELETE,
        None,
        StatusCode::OK,
    );
    pub(crate) static LIST_OPERATIONS: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/operations",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static GET_OPERATION: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/operations/{operation_id}",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static CANCEL_OPERATION: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/operations/{operation_id}",
        Method::DELETE,
        None,
        StatusCode::OK,
    );
    pub(crate) static LIST_MODELS: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/mental-models",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static SEARCH_MODELS: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/mental-models/search",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static GET_MODEL: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static CREATE_MODEL: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/mental-models",
        Method::POST,
        None,
        StatusCode::OK,
    );
    pub(crate) static UPDATE_MODEL: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}",
        Method::PATCH,
        None,
        StatusCode::OK,
    );
    pub(crate) static DELETE_MODEL: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}",
        Method::DELETE,
        None,
        StatusCode::OK,
    );
    pub(crate) static REFRESH_MODEL: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}/refresh",
        Method::POST,
        None,
        StatusCode::OK,
    );
    pub(crate) static CLEAR_MODEL: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/mental-models/{mental_model_id}/clear",
        Method::POST,
        None,
        StatusCode::OK,
    );
    pub(crate) static PAGE_TREE: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/pages/tree",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static SEARCH_PAGES: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/pages/search",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static GET_PAGE: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/pages/{page_id}",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static CREATE_FOLDER: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/pages/folders",
        Method::POST,
        None,
        StatusCode::CREATED,
    );
    pub(crate) static CREATE_PAGE: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/pages",
        Method::POST,
        None,
        StatusCode::CREATED,
    );
    pub(crate) static UPDATE_NODE: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/pages/nodes/{node_id}",
        Method::PATCH,
        None,
        StatusCode::OK,
    );
    pub(crate) static DELETE_NODE: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/pages/nodes/{node_id}",
        Method::DELETE,
        None,
        StatusCode::OK,
    );
    pub(crate) static LIST_DIRECTIVES: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/directives",
        Method::GET,
        None,
        StatusCode::OK,
    );
    pub(crate) static CREATE_DIRECTIVE: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/directives",
        Method::POST,
        None,
        StatusCode::OK,
    );
    pub(crate) static DELETE_DIRECTIVE: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/directives/{directive_id}",
        Method::DELETE,
        None,
        StatusCode::OK,
    );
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

    pub fn endpoint<H, T>(&mut self, endpoint: &'static Endpoint, handler: H)
    where
        H: Handler<T, Arc<AppState>>,
        T: 'static,
    {
        endpoint.operation();
        let router = match endpoint.method {
            Method::GET => routing::get(handler),
            Method::POST => routing::post(handler),
            Method::PATCH => routing::patch(handler),
            Method::PUT => routing::put(handler),
            Method::DELETE => routing::delete(handler),
            _ => unreachable!("shared endpoint method"),
        };
        self.add(endpoint.path, endpoint.method_name(), router);
        if let Some(lane) = endpoint.lane {
            self.admissions.insert(endpoint.path, lane);
        }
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
        }
    }
}
pub(crate) struct Operation {
    // A path parameter is recognized for ignored-parameter reporting but never deserialized as a query parameter.
    pub(crate) has_query: bool,
    pub(crate) parameters: BTreeMap<&'static str, Option<QueryParameter>>,
    pub(crate) required_query_fields: Vec<&'static str>,
    pub(crate) query_defaults: Vec<(&'static str, &'static Value)>,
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
                                    query_defaults: operation["parameters"]
                                        .as_array()
                                        .into_iter()
                                        .flatten()
                                        .filter(|param| param["in"] == "query")
                                        .filter_map(|param| {
                                            Some((
                                                param["name"].as_str()?,
                                                param["schema"].get("default")?,
                                            ))
                                        })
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
