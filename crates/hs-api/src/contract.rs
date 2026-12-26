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
    pub uploads: BTreeMap<&'static str, usize>,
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

    /// Reserve and enforce the same unknown-length body cap. The handlers
    /// separately bound file payloads and one MiB of request metadata.
    pub fn post_multipart<H, T>(
        &mut self,
        path: &'static str,
        handler: H,
        payload_limit: usize,
        lane: Option<AdmissionLane>,
    ) where
        H: Handler<T, Arc<AppState>>,
        T: 'static,
    {
        let limit = payload_limit.saturating_add(2 * 1024 * 1024);
        self.uploads.insert(path, limit);
        self.add(
            path,
            "post",
            routing::post(handler).layer(axum::extract::DefaultBodyLimit::max(limit)),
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
/// Which trusted tag scopes an operation can enforce.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScopedAccess {
    /// Cannot apply tag scopes, so a restricted caller is refused.
    Unrestricted,
    Read,
    Write,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Effect {
    Read,
    Write,
    /// A write that may create a missing bank.
    Create,
}

#[derive(Clone, Copy)]
pub(crate) struct OperationPolicy {
    pub name: &'static str,
    effect: Effect,
    scope: ScopedAccess,
    pub precheck: Option<&'static str>,
    /// Action of the reference HTTP `@audited` decorator.
    pub audit_action: Option<&'static str>,
}

macro_rules! operation_policies {
    ($($name:literal => $effect:ident, $scope:ident, $precheck:expr, $audit:expr;)+) => {
        #[cfg(test)]
        pub(crate) const POLICY_NAMES: &[&str] = &[$($name),+];

        fn operation_policy(name: &str) -> Option<OperationPolicy> {
            Some(match name {
                $($name => OperationPolicy {
                    name: $name,
                    effect: Effect::$effect,
                    scope: ScopedAccess::$scope,
                    precheck: $precheck,
                    audit_action: $audit,
                },)+
                _ => return None,
            })
        }
    };
}

// D-103: authorization metadata for every OpenAPI operation id and MCP tool name.
// Columns: effect, tag scope support, validator precheck, audit action.
operation_policies! {
    "add_bank_background"               => Write,  Unrestricted, None, None;
    "append_session"                    => Write,  Unrestricted, None, None;
    "audit_log_stats"                   => Read,   Unrestricted, None, None;
    "cancel_knowledge_bank_operation"   => Write,  Unrestricted, None, None;
    "cancel_operation"                  => Write,  Unrestricted, None, Some("cancel_operation");
    "clear_bank_memories"               => Write,  Unrestricted, None, Some("clear_memories");
    "clear_memories"                    => Write,  Unrestricted, None, None;
    "clear_memory_observations"         => Write,  Write,        None, Some("clear_memory_observations");
    "clear_mental_model"                => Write,  Write,        None, Some("clear_mental_model");
    "clear_observations"                => Write,  Unrestricted, None, Some("clear_observations");
    "clone_bank"                        => Read,   Unrestricted, None, Some("clone_bank");
    "create_bank"                       => Create, Unrestricted, None, None;
    "create_bank_alias"                 => Write,  Unrestricted, None, Some("create_bank_alias");
    "create_directive"                  => Create, Write,        None, Some("create_directive");
    "create_knowledge_bank"             => Write,  Unrestricted, None, None;
    "create_knowledge_folder"           => Create, Write,        None, Some("create_page_folder");
    "create_knowledge_page"             => Create, Write,        None, Some("create_page");
    "create_mental_model"               => Create, Write,        Some("mental_model_create"), Some("create_mental_model");
    "create_or_update_bank"             => Create, Unrestricted, None, Some("create_bank");
    "create_page"                       => Create, Write,        None, Some("create_page");
    "create_page_folder"                => Create, Write,        None, Some("create_page_folder");
    "create_webhook"                    => Write,  Unrestricted, None, Some("create_webhook");
    "delete_bank"                       => Write,  Unrestricted, None, Some("delete_bank");
    "delete_bank_alias"                 => Write,  Unrestricted, None, Some("delete_bank_alias");
    "delete_directive"                  => Write,  Write,        None, Some("delete_directive");
    "delete_document"                   => Write,  Write,        None, Some("delete_document");
    "delete_documents"                  => Write,  Unrestricted, None, Some("delete_documents");
    "delete_knowledge_bank"             => Write,  Unrestricted, None, None;
    "delete_knowledge_bank_operation"   => Write,  Unrestricted, None, None;
    "delete_knowledge_document"         => Write,  Unrestricted, None, None;
    "delete_knowledge_node"             => Write,  Write,        None, Some("delete_page_node");
    "delete_mental_model"               => Write,  Write,        None, Some("delete_mental_model");
    "delete_operation"                  => Write,  Unrestricted, None, Some("delete_operation");
    "delete_page_node"                  => Write,  Write,        None, Some("delete_page_node");
    "delete_session"                    => Write,  Unrestricted, None, None;
    "delete_webhook"                    => Write,  Unrestricted, None, Some("delete_webhook");
    "download_file"                     => Read,   Unrestricted, None, None;
    "dry_run_extract_memories"          => Read,   Unrestricted, Some("dry_run_extract"), None;
    "dry_run_refresh_mental_model"      => Read,   Read,         None, Some("dry_run_refresh_mental_model");
    "export_bank_template"              => Read,   Unrestricted, None, None;
    "export_bank_transfer"              => Read,   Unrestricted, None, None;
    "export_documents"                  => Read,   Unrestricted, None, None;
    "export_documents_sync_removed"     => Read,   Unrestricted, None, None;
    "export_knowledge_base"             => Read,   Read,         None, None;
    "export_pages"                      => Read,   Read,         None, None;
    "file_retain"                       => Create, Write,        Some("files_retain"), Some("file_retain");
    "get_agent_stats"                   => Read,   Unrestricted, None, None;
    "get_audit_log"                     => Read,   Unrestricted, None, None;
    "get_bank"                          => Read,   Unrestricted, None, None;
    "get_bank_attachment"               => Read,   Read,         None, None;
    "get_bank_config"                   => Read,   Unrestricted, None, None;
    "get_bank_profile"                  => Read,   Unrestricted, None, None;
    "get_bank_stats"                    => Read,   Unrestricted, None, None;
    "get_bank_template_schema"          => Read,   Unrestricted, None, None;
    "get_chunk"                         => Read,   Read,         None, None;
    "get_directive"                     => Read,   Read,         None, None;
    "get_document"                      => Read,   Read,         None, None;
    "get_document_history"              => Read,   Read,         None, None;
    "get_entity"                        => Read,   Read,         None, None;
    "get_entity_graph"                  => Read,   Read,         None, None;
    "get_graph"                         => Read,   Read,         None, None;
    "get_knowledge_bank"                => Read,   Unrestricted, None, None;
    "get_knowledge_bank_config"         => Read,   Unrestricted, None, None;
    "get_knowledge_bank_operation"      => Read,   Unrestricted, None, None;
    "get_knowledge_bank_timeseries"     => Read,   Unrestricted, None, None;
    "get_knowledge_base_tree"           => Read,   Read,         None, None;
    "get_knowledge_document"            => Read,   Unrestricted, None, None;
    "get_knowledge_document_file"       => Read,   Unrestricted, None, None;
    "get_knowledge_page"                => Read,   Read,         None, None;
    "get_knowledge_passage_media"       => Read,   Unrestricted, None, None;
    "get_liveness"                      => Read,   Unrestricted, None, None;
    "get_llm_request"                   => Read,   Unrestricted, None, None;
    "get_memories"                      => Read,   Read,         None, None;
    "get_memories_timeseries"           => Read,   Read,         None, None;
    "get_memory"                        => Read,   Read,         None, None;
    "get_mental_model"                  => Read,   Read,         None, None;
    "get_mental_model_history"          => Read,   Read,         None, None;
    "get_observation_history"           => Read,   Read,         None, None;
    "get_observation_tree"              => Read,   Read,         None, None;
    "get_operation"                     => Read,   Unrestricted, None, None;
    "get_operation_status"              => Read,   Unrestricted, None, None;
    "get_page"                          => Read,   Read,         None, None;
    "get_page_tree"                     => Read,   Read,         None, None;
    "get_readiness"                     => Read,   Unrestricted, None, None;
    "get_session"                       => Read,   Unrestricted, None, None;
    "get_stats_summary"                 => Read,   Unrestricted, None, None;
    "get_version"                       => Read,   Unrestricted, None, None;
    "health_endpoint_health_get"        => Read,   Unrestricted, None, None;
    "import_bank_template"              => Create, Unrestricted, None, Some("import_bank_template");
    "import_bank_transfer"              => Write,  Unrestricted, None, Some("import_bank_transfer");
    "import_documents"                  => Create, Unrestricted, None, Some("import_documents");
    "ingest_knowledge_files"            => Write,  Unrestricted, None, None;
    "ingest_knowledge_texts"            => Write,  Unrestricted, None, None;
    "invalidate_memory"                 => Write,  Write,        None, None;
    "list_audit_logs"                   => Read,   Unrestricted, None, None;
    "list_bank_aliases"                 => Read,   Unrestricted, None, None;
    "list_banks"                        => Read,   Unrestricted, None, None;
    "list_directives"                   => Read,   Read,         None, None;
    "list_document_chunks"              => Read,   Read,         None, None;
    "list_documents"                    => Read,   Read,         None, None;
    "list_entities"                     => Read,   Read,         None, None;
    "list_knowledge_bank_operations"    => Read,   Unrestricted, None, None;
    "list_knowledge_bank_tags"          => Read,   Unrestricted, None, None;
    "list_knowledge_banks"              => Read,   Unrestricted, None, None;
    "list_knowledge_documents"          => Read,   Unrestricted, None, None;
    "list_llm_requests"                 => Read,   Unrestricted, None, None;
    "list_memories"                     => Read,   Read,         None, None;
    "list_mental_models"                => Read,   Read,         None, None;
    "list_observation_scopes"           => Read,   Read,         None, None;
    "list_operations"                   => Read,   Unrestricted, None, None;
    "list_session_turns"                => Read,   Unrestricted, None, None;
    "list_sessions"                     => Read,   Unrestricted, None, None;
    "list_tags"                         => Read,   Read,         None, None;
    "list_webhook_deliveries"           => Read,   Unrestricted, None, None;
    "list_webhooks"                     => Read,   Unrestricted, None, None;
    "llm_request_stats"                 => Read,   Unrestricted, None, None;
    "metrics_endpoint_metrics_get"      => Read,   Unrestricted, None, None;
    "preview_consolidation_strategies"  => Write,  Unrestricted, None, None;
    "preview_prompt"                    => Read,   Unrestricted, None, None;
    "recall"                            => Read,   Read,         Some("recall"), None;
    "recall_memories"                   => Read,   Read,         Some("recall"), Some("recall");
    "recover_consolidation"             => Write,  Unrestricted, None, Some("recover_consolidation");
    "reflect"                           => Read,   Read,         Some("reflect"), Some("reflect");
    "refresh_mental_model"              => Write,  Write,        Some("mental_model_refresh"), Some("refresh_mental_model");
    "regenerate_entity_observations"    => Write,  Unrestricted, None, None;
    "reprocess_document"                => Write,  Write,        None, Some("reprocess_document");
    "reset_bank_config"                 => Write,  Unrestricted, None, Some("reset_bank_config");
    "reset_knowledge_bank_config"       => Write,  Unrestricted, None, None;
    "retain"                            => Create, Write,        Some("retain"), None;
    "retain_memories"                   => Create, Write,        Some("retain"), Some("retain");
    "retry_knowledge_bank_operation"    => Write,  Unrestricted, None, None;
    "retry_operation"                   => Write,  Unrestricted, None, Some("retry_operation");
    "search_knowledge_bank"             => Write,  Unrestricted, None, None;
    "search_knowledge_base"             => Read,   Read,         None, None;
    "search_mental_models"              => Read,   Read,         None, None;
    "search_pages"                      => Read,   Read,         None, None;
    "search_sessions"                   => Read,   Unrestricted, None, None;
    "set_bank_alias_primary"            => Write,  Unrestricted, None, Some("set_bank_alias_primary");
    "sync_retain"                       => Create, Write,        Some("retain"), None;
    "test_bank_llm"                     => Write,  Unrestricted, None, None;
    "trigger_consolidation"             => Write,  Unrestricted, None, Some("consolidation");
    "update_bank"                       => Write,  Unrestricted, None, Some("update_bank");
    "update_bank_config"                => Write,  Unrestricted, None, Some("update_bank_config");
    "update_bank_disposition"           => Write,  Unrestricted, None, None;
    "update_directive"                  => Write,  Write,        None, Some("update_directive");
    "update_document"                   => Write,  Write,        None, Some("update_document");
    "update_knowledge_bank_config"      => Write,  Unrestricted, None, None;
    "update_knowledge_node"             => Write,  Write,        None, Some("update_page_node");
    "update_memory"                     => Write,  Write,        None, Some("update_memory");
    "update_mental_model"               => Write,  Write,        None, Some("update_mental_model");
    "update_page_node"                  => Write,  Write,        None, Some("update_page_node");
    "update_session"                    => Write,  Unrestricted, None, None;
    "update_webhook"                    => Write,  Unrestricted, None, Some("update_webhook");
}

impl OperationPolicy {
    /// Look up a known operation.
    ///
    /// # Panics
    /// Panics when the operation has no row in the table; a test covers every caller's names.
    pub fn named(name: &str) -> Self {
        operation_policy(name)
            .unwrap_or_else(|| panic!("operation {name:?} has no authorization policy"))
    }

    /// Policy for a bank route outside the reference contract.
    pub fn unlisted(write: bool) -> Self {
        Self {
            name: "bank_operation",
            effect: if write { Effect::Write } else { Effect::Read },
            scope: ScopedAccess::Unrestricted,
            precheck: None,
            audit_action: None,
        }
    }

    pub fn writes(self) -> bool {
        self.effect != Effect::Read
    }

    pub fn creates(self) -> bool {
        self.effect == Effect::Create
    }

    pub fn permits_scope(self, ctx: &hs_core::RequestContext) -> bool {
        (!ctx.has_read_scope() || self.scope != ScopedAccess::Unrestricted)
            && (!self.writes() || !ctx.has_write_scope() || self.scope == ScopedAccess::Write)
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
                                    policy: OperationPolicy::named(
                                        operation["operationId"].as_str().unwrap_or_default(),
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
