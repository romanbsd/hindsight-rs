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
    pub(crate) static UPDATE_MEMORY: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/memories/{memory_id}",
        Method::PATCH,
        None,
        StatusCode::OK,
    );
    pub(crate) static UPDATE_DOCUMENT: Endpoint = Endpoint::new(
        "/v1/default/banks/{bank_id}/documents/{document_id}",
        Method::PATCH,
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

    /// Register a wildcard capture under its `OpenAPI` parameter spelling.
    pub fn get_path<H, T>(&mut self, spec_path: &'static str, route_path: &'static str, handler: H)
    where
        H: Handler<T, Arc<AppState>>,
        T: 'static,
    {
        assert!(operation(spec_path, "get").is_some());
        self.router = std::mem::take(&mut self.router).route(route_path, routing::get(handler));
        self.operations.insert((spec_path, "get"));
    }

    /// Register a static POST alias for a reserved dynamic path.
    pub fn post_path<H, T>(&mut self, spec_path: &'static str, route_path: &'static str, handler: H)
    where
        H: Handler<T, Arc<AppState>>,
        T: 'static,
    {
        assert!(operation(spec_path, "post").is_some());
        self.router = std::mem::take(&mut self.router).route(route_path, routing::post(handler));
        self.operations.insert((spec_path, "post"));
    }

    /// Multipart handlers enforce their own aggregate byte limits.
    pub fn post_multipart<H, T>(
        &mut self,
        path: &'static str,
        handler: H,
        lane: Option<AdmissionLane>,
    ) where
        H: Handler<T, Arc<AppState>>,
        T: 'static,
    {
        self.add(
            path,
            "post",
            routing::post(handler).layer(axum::extract::DefaultBodyLimit::disable()),
        );
        if let Some(lane) = lane {
            self.admissions.insert(path, lane);
        }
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
// D-103: authorization metadata shared by the HTTP contract and MCP tool names.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScopedAccess {
    Unrestricted,
    Read,
    Write,
}

#[derive(Clone, Copy)]
pub(crate) struct OperationPolicy {
    pub name: &'static str,
    pub write: bool,
    pub creates: bool,
    pub precheck: Option<&'static str>,
    pub audit_action: Option<&'static str>,
    scope: ScopedAccess,
}

// Reference HTTP @audited decorator actions, keyed by OpenAPI operation id.
fn http_audit_action(name: &'static str) -> Option<&'static str> {
    Some(match name {
        "recall_memories" => "recall",
        "retain_memories" => "retain",
        "create_or_update_bank" => "create_bank",
        "create_knowledge_folder" => "create_page_folder",
        "create_knowledge_page" => "create_page",
        "update_knowledge_node" => "update_page_node",
        "delete_knowledge_node" => "delete_page_node",
        "trigger_consolidation" => "consolidation",
        "clear_bank_memories" => "clear_memories",
        name @ ("update_memory"
        | "reflect"
        | "create_mental_model"
        | "refresh_mental_model"
        | "dry_run_refresh_mental_model"
        | "clear_mental_model"
        | "update_mental_model"
        | "delete_mental_model"
        | "create_page_folder"
        | "create_page"
        | "update_page_node"
        | "delete_page_node"
        | "create_directive"
        | "update_directive"
        | "delete_directive"
        | "reprocess_document"
        | "update_document"
        | "delete_documents"
        | "delete_document"
        | "cancel_operation"
        | "retry_operation"
        | "delete_operation"
        | "create_bank_alias"
        | "set_bank_alias_primary"
        | "delete_bank_alias"
        | "update_bank"
        | "delete_bank"
        | "import_bank_template"
        | "import_documents"
        | "import_bank_transfer"
        | "clone_bank"
        | "clear_observations"
        | "recover_consolidation"
        | "clear_memory_observations"
        | "update_bank_config"
        | "reset_bank_config"
        | "create_webhook"
        | "delete_webhook"
        | "update_webhook"
        | "file_retain") => name,
        _ => return None,
    })
}

impl OperationPolicy {
    #[allow(clippy::too_many_lines)] // Keep the endpoint policy table together.
    pub fn new(name: &'static str, write_default: bool) -> Self {
        let precheck = match hs_core::scopes::canonical_operation(name) {
            "create_mental_model" => Some("mental_model_create"),
            "dry_run_extract_memories" => Some("dry_run_extract"),
            "file_retain" => Some("files_retain"),
            "recall" => Some("recall"),
            "reflect" => Some("reflect"),
            "refresh_mental_model" => Some("mental_model_refresh"),
            "retain" => Some("retain"),
            _ => None,
        };
        let (write, creates, scope) = match name {
            "clear_memory_observations"
            | "clear_mental_model"
            | "delete_directive"
            | "delete_document"
            | "delete_knowledge_node"
            | "delete_mental_model"
            | "delete_page_node"
            | "reprocess_document"
            | "update_document"
            | "update_memory"
            | "invalidate_memory"
            | "update_directive"
            | "update_knowledge_node"
            | "update_mental_model"
            | "update_page_node"
            | "refresh_mental_model" => (write_default, false, ScopedAccess::Write),
            "create_bank" | "create_or_update_bank" => {
                (write_default, true, ScopedAccess::Unrestricted)
            }
            "create_directive"
            | "create_knowledge_folder"
            | "create_knowledge_page"
            | "create_page"
            | "create_page_folder"
            | "create_mental_model"
            | "file_retain"
            | "retain"
            | "retain_memories"
            | "sync_retain" => (write_default, true, ScopedAccess::Write),
            "dry_run_refresh_mental_model"
            | "export_knowledge_base"
            | "export_pages"
            | "get_chunk"
            | "get_directive"
            | "get_document"
            | "get_document_history"
            | "get_bank_attachment"
            | "get_entity"
            | "get_entity_graph"
            | "get_graph"
            | "get_knowledge_base_tree"
            | "get_knowledge_page"
            | "get_memories"
            | "get_memories_timeseries"
            | "get_memory"
            | "get_mental_model"
            | "get_mental_model_history"
            | "get_observation_history"
            | "get_observation_tree"
            | "get_page"
            | "get_page_tree"
            | "list_directives"
            | "list_document_chunks"
            | "list_documents"
            | "list_entities"
            | "list_memories"
            | "list_mental_models"
            | "list_observation_scopes"
            | "list_tags"
            | "search_knowledge_base"
            | "search_mental_models"
            | "search_pages"
            | "recall"
            | "recall_memories"
            | "reflect" => (false, false, ScopedAccess::Read),
            "export_documents"
            | "export_bank_transfer"
            | "export_bank_template"
            | "export_documents_sync_removed"
            | "clone_bank"
            | "get_bank"
            | "get_bank_stats"
            | "get_session"
            | "list_sessions"
            | "search_sessions"
            | "get_operation"
            | "list_operations"
            | "preview_prompt"
            | "dry_run_extract_memories" => (false, false, ScopedAccess::Unrestricted),
            "import_documents" | "import_bank_template" => (true, true, ScopedAccess::Unrestricted),
            _ => (write_default, false, ScopedAccess::Unrestricted),
        };
        Self {
            name,
            write,
            creates,
            precheck,
            audit_action: http_audit_action(name),
            scope,
        }
    }

    pub fn permits_scope(self, ctx: &hs_core::RequestContext) -> bool {
        (!ctx.has_read_scope() || self.scope != ScopedAccess::Unrestricted)
            && (!self.write || !ctx.has_write_scope() || self.scope == ScopedAccess::Write)
    }
}

pub(crate) struct Operation {
    pub(crate) policy: OperationPolicy,
    // A path parameter is recognized for ignored-parameter reporting but never deserialized as a query parameter.
    pub(crate) has_query: bool,
    pub(crate) parameters: BTreeMap<&'static str, Option<QueryParameter>>,
    pub(crate) required_query_fields: Vec<&'static str>,
    pub(crate) query_defaults: Vec<(&'static str, &'static Value)>,
    pub(crate) body_fields: Option<&'static serde_json::Map<String, Value>>,
    pub(crate) required_body_fields: Vec<&'static str>,
    pub(crate) body_required: bool,
}

impl Operation {
    // D-104: accept the documented native curation extensions in addition to
    // the pinned Python request schema.
    pub(crate) fn accepts_native_body_field(&self, field: &str) -> bool {
        matches!(
            (self.policy.name, field),
            ("update_memory", "tags")
                | ("update_document", "metadata" | "context")
                | ("delete_documents", "start_date" | "end_date")
        )
    }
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
                                    policy: OperationPolicy::new(
                                        operation["operationId"].as_str().unwrap_or_default(),
                                        !matches!(method.as_str(), "get" | "head"),
                                    ),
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
