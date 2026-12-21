//! Tool argument and result adapters. Domain mutations use the same engine and
//! the common CRUD endpoint service, in-process, with the MCP request context.

use axum::{Extension, Json, extract::State};
use hs_core::{Error, types::JsonObject};
use hs_engine::retain::{RetainItem, RetainOptions};
use serde_json::{Value, json};

use super::{CallScope, Server, ToolOutput, catalog::ToolId};
use crate::{
    ApiError, ApiResult, banks,
    contract::{self, endpoints},
    extract::{ApiJson, ApiQuery, PathParams},
    memory, models, operations,
};
use memory::documents;

fn required(args: &JsonObject, name: &str) -> ApiResult<String> {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| Error::BadRequest(format!("Missing {name}")).into())
}

fn take_id(args: &mut JsonObject, name: &str) -> ApiResult<String> {
    let id = take_string(args.remove(name))
        .ok_or_else(|| Error::BadRequest(format!("Missing {name}")))?;
    if id.is_empty() {
        return Err(Error::NotFound("Not Found".into()).into());
    }
    Ok(id)
}

fn take_string(value: Option<Value>) -> Option<String> {
    match value {
        Some(Value::String(value)) => Some(value),
        _ => None,
    }
}

fn take_object(value: Option<Value>) -> JsonObject {
    match value {
        Some(Value::Object(value)) => value,
        _ => JsonObject::new(),
    }
}

fn decode<T: serde::de::DeserializeOwned>(value: Value) -> ApiResult<T> {
    serde_json::from_value(value).map_err(|error| Error::BadRequest(error.to_string()).into())
}

// JSON strings can expand at most sixfold when escaped. Use both bounds to
// accept ordinary payloads and reject oversized payloads without scanning text.
const fn json_escape_extra() -> [u8; 256] {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 32 {
        table[byte] = 5;
        byte += 1;
    }
    // Short JSON escapes occupy two bytes, while other control bytes use \u00XX.
    table[8] = 1;
    table[9] = 1;
    table[10] = 1;
    table[12] = 1;
    table[13] = 1;
    table[b'"' as usize] = 1;
    table[b'\\' as usize] = 1;
    table
}
const JSON_ESCAPE_EXTRA: [u8; 256] = json_escape_extra();

struct BodyBounds {
    min: usize,
    max: usize,
    exact: bool,
}

impl BodyBounds {
    fn add(&mut self, min: usize, max: usize) {
        self.min = self.min.saturating_add(min);
        self.max = self.max.saturating_add(max);
    }

    fn exact(&mut self, bytes: usize) {
        self.add(bytes, bytes);
    }

    fn string(&mut self, text: &str, limit: usize) {
        if self.exact {
            // Every chunk's sum fits in usize (at most five bytes per byte).
            self.exact(text.len().saturating_add(2));
            for chunk in text.as_bytes().chunks(16 * 1024) {
                if self.min > limit {
                    break;
                }
                self.exact(
                    chunk
                        .iter()
                        .map(|byte| usize::from(JSON_ESCAPE_EXTRA[usize::from(*byte)]))
                        .sum(),
                );
            }
        } else {
            self.add(
                text.len().saturating_add(2),
                text.len().saturating_mul(6).saturating_add(2),
            );
        }
    }

    fn object(&mut self, fields: &JsonObject, limit: usize) {
        self.exact(
            fields
                .len()
                .saturating_add(fields.len().saturating_sub(1))
                .saturating_add(2),
        );
        for (key, value) in fields {
            self.string(key, limit);
            self.item(value, limit);
            if self.min > limit {
                break;
            }
        }
    }

    fn item(&mut self, value: &Value, limit: usize) {
        match value {
            Value::String(value) => self.string(value, limit),
            Value::Object(fields) => self.object(fields, limit),
            Value::Array(items) => {
                self.exact(items.len().saturating_sub(1).saturating_add(2));
                for item in items {
                    self.item(item, limit);
                    if self.min > limit {
                        break;
                    }
                }
            }
            Value::Number(value) => self.exact(value.to_string().len()),
            Value::Null | Value::Bool(true) => self.exact(4),
            Value::Bool(false) => self.exact(5),
        }
    }
}

fn body_too_large() -> ApiError {
    Error::Rejected {
        status: 413,
        reason: "Failed to buffer the request body: length limit exceeded".into(),
    }
    .into()
}

pub(super) fn check_body_limit(args: &JsonObject, limit: usize) -> ApiResult<()> {
    let mut bounds = BodyBounds {
        min: 0,
        max: 0,
        exact: false,
    };
    bounds.object(args, limit);
    if bounds.min > limit {
        return Err(body_too_large());
    }
    if bounds.max <= limit {
        return Ok(());
    }
    let mut size = BodyBounds {
        min: 0,
        max: 0,
        exact: true,
    };
    size.object(args, limit);
    if size.min > limit {
        Err(body_too_large())
    } else {
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn previous_body_limit(args: &JsonObject, limit: usize) -> ApiResult<()> {
    struct Remaining(usize);
    impl std::io::Write for Remaining {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_sub(bytes.len())
                .ok_or_else(|| std::io::Error::other("body limit exceeded"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut bounds = BodyBounds {
        min: 0,
        max: 0,
        exact: false,
    };
    bounds.object(args, limit);
    if bounds.min > limit {
        return Err(body_too_large());
    }
    if bounds.max <= limit {
        return Ok(());
    }
    match serde_json::to_writer(&mut Remaining(limit), args) {
        Ok(()) => Ok(()),
        Err(error) if error.is_io() => Err(body_too_large()),
        Err(error) => Err(Error::Other(error.into()).into()),
    }
}

// The exact limit applies to the transformed body, before endpoint filtering.
fn body<T: serde::de::DeserializeOwned>(
    args: JsonObject,
    operation: Option<&contract::Operation>,
    limit: usize,
) -> ApiResult<ApiJson<T>> {
    check_body_limit(&args, limit)?;
    ApiJson::from_value(Value::Object(args), operation, None)
}

impl Server {
    async fn retain(
        &self,
        scope: CallScope,
        args: JsonObject,
        asynchronous: bool,
    ) -> ApiResult<Value> {
        let mut args = args;
        if let Some(timestamp) = args.get("timestamp").and_then(Value::as_str) {
            if timestamp.is_empty() {
                args.remove("timestamp");
            } else if timestamp == "unset" {
                return Err(Error::BadRequest(
                    "Invalid timestamp format 'unset'. Expected ISO format".into(),
                )
                .into());
            }
        }
        // D-099: direct engine invocations honor the shared MCP body and admission policy.
        check_body_limit(&args, self.state.body_limit())?;
        let item: RetainItem = decode(Value::Object(args))?;
        let engine = self.state.engine.clone();
        self.state.local_executor.execute(move || async move {
            let result: hs_core::Result<Value> = if asynchronous {
                engine.submit_async_retain_with_config(&scope.bank.bank, vec![item], RetainOptions::default(), &scope.ctx, Some(&scope.config)).await
                    .map(|ids| json!({"status":"accepted","message":"Memory storage initiated","operation_id":ids.first()}))
            } else {
                engine.retain_batch_with_config(&scope.bank.bank, vec![item], RetainOptions::default(), &scope.ctx, Some(&scope.config)).await
                    .map(|outcome| json!({"status":"completed","message":"Memory stored successfully","memory_ids":outcome.unit_ids.into_iter().flatten().collect::<Vec<_>>()}))
            };
            result.map_err(ApiError)
        }).await?
    }

    #[allow(clippy::too_many_lines)] // Explicit mapping of the reference tool contract.
    pub(super) async fn dispatch(
        &self,
        id: ToolId,
        mut scope: CallScope,
        mut args: JsonObject,
        structured: bool,
    ) -> ApiResult<ToolOutput> {
        if let Some(limit) = args.get_mut("limit")
            && let Some(value) = limit.as_i64()
        {
            *limit = json!(match id {
                ToolId::ListOperations => value.min(100),
                ToolId::SearchPages | ToolId::SearchMentalModels => value.clamp(1, 50),
                _ => value.min(1000),
            });
        }
        if matches!(
            id,
            ToolId::ListBanks | ToolId::SearchPages | ToolId::SearchMentalModels
        ) && let Some(query) = args.remove("query")
        {
            args.insert("q".into(), query);
        }

        // Apply the operation policy before dispatching directly to shared HTTP handlers.
        if id != ToolId::ListBanks && !id.is_knowledge() && self.state.engine.validator().is_some()
        {
            crate::extract::authorize_operation(
                &self.state,
                &scope.bank.bank,
                contract::OperationPolicy::new(id.name(), true),
                scope.bank.identity.is_none(),
                &mut scope.ctx,
                None,
            )
            .await?;
        }
        scope.ctx.trace_bank_identity = scope
            .bank
            .identity
            .as_ref()
            .map(|(id, _)| (scope.bank.bank.clone(), *id));
        // child token belongs to this operation, including a cancelled waiter.
        let _cancel = scope.ctx.cancel.clone().drop_guard();
        let limit = self.state.body_limit();
        macro_rules! path {
            () => {
                scope.bank.into_path(scope.ctx, Default::default())
            };
            ($key:literal, $value:expr) => {
                scope
                    .bank
                    .into_path(scope.ctx, PathParams::Single($key, $value))
            };
        }
        macro_rules! endpoint {
            ($endpoint:ident, $future:expr) => {
                self.state
                    .mcp_endpoint(&endpoints::$endpoint, $future)
                    .await?
            };
        }
        macro_rules! query {
            ($endpoint:ident, $handler:path, $path:expr) => {{
                let path = $path;
                let state = State(self.state.clone());
                endpoint!($endpoint, async move {
                    let query =
                        ApiQuery::from_values(args, Some(endpoints::$endpoint.operation()))?;
                    $handler(state, path, query).await
                })
                .0
            }};
        }
        macro_rules! plain {
            ($endpoint:ident, $handler:path, $path:expr) => {{ endpoint!($endpoint, $handler(State(self.state.clone()), $path)).0 }};
        }
        macro_rules! local_plain {
            ($endpoint:ident, $handler:path, $path:expr) => {{
                let path = $path;
                let state = State(self.state.clone());
                endpoint!($endpoint, async {
                    self.state
                        .local_executor
                        .execute(move || $handler(state, path))
                        .await?
                })
                .0
            }};
        }
        macro_rules! local_body {
            ($endpoint:ident, $handler:path, $path:expr) => {{
                let path = $path;
                let state = State(self.state.clone());
                endpoint!($endpoint, async move {
                    let body = body(args, Some(endpoints::$endpoint.operation()), limit)?;
                    self.state
                        .local_executor
                        .execute(move || $handler(state, path, body))
                        .await?
                })
            }};
        }

        let value = match id {
            ToolId::CreateKnowledgeBank
            | ToolId::ListKnowledgeBanks
            | ToolId::GetKnowledgeBank
            | ToolId::DeleteKnowledgeBank
            | ToolId::ListKnowledgeDocuments
            | ToolId::GetKnowledgeDocument
            | ToolId::DeleteKnowledgeDocument
            | ToolId::IngestKnowledgeText
            | ToolId::SearchKnowledgeBank
            | ToolId::ListKnowledgeTags => {
                check_body_limit(&args, limit)?;
                let engine = self.state.engine.clone();
                let bank = scope.bank.bank;
                let ctx = scope.ctx;
                self.state
                    .local_executor
                    .execute(move || async move {
                        let result = match id {
                            ToolId::CreateKnowledgeBank => {
                                engine.create_knowledge_bank(&bank, &ctx).await?
                            }
                            ToolId::ListKnowledgeBanks => {
                                engine
                                    .list_knowledge_banks(
                                        args.get("q")
                                            .or_else(|| args.get("query"))
                                            .and_then(Value::as_str),
                                        args.get("limit").and_then(Value::as_i64).unwrap_or(100),
                                        args.get("offset").and_then(Value::as_i64).unwrap_or(0),
                                        &ctx,
                                    )
                                    .await?
                            }
                            ToolId::GetKnowledgeBank => {
                                engine.knowledge_bank_statistics(&bank, &ctx).await?
                            }
                            ToolId::DeleteKnowledgeBank => {
                                engine.remove_knowledge_bank(&bank, &ctx).await?
                            }
                            ToolId::ListKnowledgeDocuments => {
                                engine
                                    .list_knowledge_documents(
                                        &bank,
                                        decode(Value::Object(args))?,
                                        &ctx,
                                    )
                                    .await?
                            }
                            ToolId::GetKnowledgeDocument => {
                                engine
                                    .get_knowledge_document(
                                        &bank,
                                        &required(&args, "document_id")?,
                                        &ctx,
                                    )
                                    .await?
                            }
                            ToolId::DeleteKnowledgeDocument => {
                                engine
                                    .remove_knowledge_document(
                                        &bank,
                                        &required(&args, "document_id")?,
                                        &ctx,
                                    )
                                    .await?
                            }
                            ToolId::ListKnowledgeTags => {
                                engine
                                    .list_knowledge_tags(
                                        &bank,
                                        args.get("q")
                                            .or_else(|| args.get("query"))
                                            .and_then(Value::as_str),
                                        args.get("limit").and_then(Value::as_i64).unwrap_or(100),
                                        args.get("offset").and_then(Value::as_i64).unwrap_or(0),
                                        &ctx,
                                    )
                                    .await?
                            }
                            ToolId::IngestKnowledgeText => {
                                let item: hs_engine::knowledge::KnowledgeTextItem =
                                    decode(Value::Object(args))?;
                                let result = engine
                                    .ingest_knowledge(&bank, vec![item.into()], false, &ctx)
                                    .await?;
                                serde_json::to_value(result)
                                    .map_err(|error| Error::Other(error.into()))?
                            }
                            ToolId::SearchKnowledgeBank => {
                                engine
                                    .search_knowledge(&bank, decode(Value::Object(args))?, &ctx)
                                    .await?
                            }
                            _ => unreachable!("knowledge tools handled above"),
                        };
                        Ok::<_, ApiError>(result)
                    })
                    .await??
            }
            ToolId::ListSessions | ToolId::GetSession | ToolId::SearchSessions => {
                check_body_limit(&args, limit)?;
                let engine = &self.state.engine;
                match id {
                    ToolId::ListSessions => {
                        engine
                            .list_sessions(
                                &scope.bank.bank,
                                decode(Value::Object(args))?,
                                &scope.ctx,
                            )
                            .await?
                    }
                    ToolId::GetSession => {
                        engine
                            .get_session(
                                &scope.bank.bank,
                                &required(&args, "session_id")?,
                                &scope.ctx,
                            )
                            .await?
                    }
                    ToolId::SearchSessions => {
                        engine
                            .search_sessions(
                                &scope.bank.bank,
                                decode(Value::Object(args))?,
                                &scope.ctx,
                            )
                            .await?
                    }
                    _ => unreachable!("session tools handled above"),
                }
            }

            ToolId::Retain | ToolId::SyncRetain => {
                return ToolOutput::from_value(
                    endpoint!(RETAIN, self.retain(scope, args, id == ToolId::Retain)),
                    structured,
                );
            }
            ToolId::Recall => {
                recall_arguments(&mut args);
                let result = endpoint!(RECALL, async {
                    if scope.bank.identity.is_none() {
                        return Err(Error::NotFound("Bank not found".into()).into());
                    }
                    let ApiJson(input) = body(args, Some(endpoints::RECALL.operation()), limit)?;
                    self.state
                        .engine
                        .recall_with_config(&scope.bank.bank, input, &scope.ctx, &scope.config)
                        .await
                        .map_err(ApiError)
                });
                let bytes = super::wire::recall_work_bytes(&result);
                let config = scope.config;
                return self
                    .state
                    .engine
                    .cpu_work(bytes, move || {
                        super::wire::recall(&result, &config.default_timezone, structured)
                    })
                    .await?;
            }
            ToolId::Reflect => {
                let (based_on, trace) = reflect_arguments(&mut args);
                let result = endpoint!(REFLECT, async {
                    let input: ApiJson<hs_engine::reflect::ReflectRequest> =
                        body(args, Some(endpoints::REFLECT.operation()), limit)?;
                    let engine = self.state.engine.clone();
                    let config = scope.config;
                    let bank = scope.bank.bank;
                    let ctx = scope.ctx;
                    self.state
                        .local_executor
                        .execute(move || async move {
                            engine
                                .reflect_with_config(
                                    &bank,
                                    input.0,
                                    &ctx,
                                    &config,
                                    trace && !based_on,
                                )
                                .await
                                .map_err(ApiError)
                        })
                        .await?
                });
                let bytes = super::wire::reflect_work_bytes(&result, based_on, trace);
                return self
                    .state
                    .engine
                    .cpu_work(bytes, move || {
                        super::wire::reflect(&result, based_on, trace, structured)
                    })
                    .await?;
            }
            ToolId::ListBanks => {
                let page = endpoint!(LIST_BANKS, async {
                    banks::list_banks(
                        State(self.state.clone()),
                        Extension(scope.ctx),
                        ApiQuery::from_values(args, Some(endpoints::LIST_BANKS.operation()))?,
                    )
                    .await
                })
                .0;
                return ToolOutput::serialize(&page, structured);
            }
            ToolId::CreateBank | ToolId::UpdateBank => {
                endpoint!(PUT_BANK, self.write_bank(&scope, args))
            }
            ToolId::GetBank => {
                // There is no live HTTP GET profile endpoint to label this read.
                let profile = self
                    .state
                    .run_endpoint(None, async {
                        let profile = self
                            .state
                            .store
                            .get_bank_profile(&self.state.schema(&scope.ctx)?, &scope.bank.bank)
                            .await?
                            .ok_or_else(|| {
                                Error::NotFound(format!("Bank '{}' not found", scope.bank.bank))
                            })?;
                        scope.ctx.check_cancelled()?;
                        Ok::<_, ApiError>(profile)
                    })
                    .await??;
                return ToolOutput::serialize(&profile.apply_config(&scope.config), structured);
            }
            ToolId::GetBankStats => query!(BANK_STATS, banks::stats, path!()),
            ToolId::DeleteBank => {
                let bank_id = scope.bank.bank.clone();
                let mut value = local_plain!(DELETE_BANK, banks::delete_bank, path!());
                value["status"] = json!("deleted");
                value["bank_id"] = json!(bank_id);
                value
            }
            ToolId::ClearMemories => {
                let bank_id = scope.bank.bank.clone();
                let mut value = endpoint!(CLEAR_MEMORIES, async {
                    let state = State(self.state.clone());
                    let path = path!();
                    let query =
                        ApiQuery::from_values(args, Some(endpoints::CLEAR_MEMORIES.operation()))?;
                    self.state
                        .local_executor
                        .execute(move || memory::clear(state, path, query))
                        .await?
                })
                .0;
                value["status"] = json!("cleared");
                value["bank_id"] = json!(bank_id);
                value
            }
            ToolId::ListMemories => {
                return ToolOutput::serialize(
                    &query!(LIST_MEMORIES, memory::list_memories, path!()),
                    structured,
                );
            }
            ToolId::GetMemory => plain!(
                GET_MEMORY,
                memory::get_memory,
                path!("memory_id", take_id(&mut args, "memory_id")?)
            ),
            ToolId::UpdateMemory | ToolId::InvalidateMemory => {
                let resource = take_id(&mut args, "memory_id")?;
                if id == ToolId::InvalidateMemory {
                    let restore = args
                        .remove("restore")
                        .and_then(|value| value.as_bool())
                        .unwrap_or(false);
                    args.insert(
                        "state".into(),
                        json!(if restore { "valid" } else { "invalidated" }),
                    );
                }
                local_body!(
                    UPDATE_MEMORY,
                    memory::update_memory,
                    path!("memory_id", resource)
                )
                .0
            }
            ToolId::UpdateDocument => {
                let resource = take_id(&mut args, "document_id")?;
                let _ = local_body!(
                    UPDATE_DOCUMENT,
                    documents::update,
                    path!("document_id", resource.clone())
                );
                json!({"status":"updated","document_id":resource})
            }
            ToolId::ListDocuments => {
                return ToolOutput::serialize(
                    &query!(LIST_DOCUMENTS, documents::list, path!()),
                    structured,
                );
            }
            ToolId::GetDocument => plain!(
                GET_DOCUMENT,
                documents::get,
                path!("document_id", take_id(&mut args, "document_id")?)
            ),
            ToolId::DeleteDocument => {
                let resource = take_id(&mut args, "document_id")?;
                let mut value = local_plain!(
                    DELETE_DOCUMENT,
                    documents::delete,
                    path!("document_id", resource.clone())
                );
                value["status"] = json!("deleted");
                value["document_id"] = json!(resource);
                value
            }
            ToolId::ListOperations => {
                let path = path!();
                return Ok(endpoint!(LIST_OPERATIONS, async {
                    let query =
                        ApiQuery::from_values(args, Some(endpoints::LIST_OPERATIONS.operation()))?;
                    operations::list_operations_with(
                        State(self.state.clone()),
                        path,
                        query,
                        |page| ToolOutput::serialize(&page, structured),
                    )
                    .await
                }));
            }
            ToolId::GetOperation => {
                let path = path!("operation_id", take_id(&mut args, "operation_id")?);
                return Ok(endpoint!(GET_OPERATION, async {
                    let query =
                        ApiQuery::from_values(args, Some(endpoints::GET_OPERATION.operation()))?;
                    operations::get_operation_with(
                        State(self.state.clone()),
                        path,
                        query,
                        |detail| match detail {
                            Ok(detail) => ToolOutput::serialize(&detail, structured),
                            Err(missing) => ToolOutput::from_value(missing, structured),
                        },
                    )
                    .await
                }));
            }
            ToolId::CancelOperation => local_plain!(
                CANCEL_OPERATION,
                operations::cancel_operation,
                path!("operation_id", take_id(&mut args, "operation_id")?)
            ),
            ToolId::ListTags => {
                return ToolOutput::serialize(
                    &query!(LIST_TAGS, memory::tags, path!()),
                    structured,
                );
            }
            ToolId::ListMentalModels => {
                let page = query!(LIST_MODELS, models::list_models, path!());
                return ToolOutput::serialize(&page.page, structured);
            }
            ToolId::SearchMentalModels => {
                let config = scope.config.clone();
                let path = path!();
                let page = endpoint!(SEARCH_MODELS, async {
                    let ApiQuery(query) =
                        ApiQuery::from_values(args, Some(endpoints::SEARCH_MODELS.operation()))?;
                    models::query_search(&self.state, &path, query, false, Some(&config)).await
                })
                .0;
                return ToolOutput::serialize(&page, structured);
            }
            ToolId::GetMentalModel => {
                return ToolOutput::serialize(
                    &query!(
                        GET_MODEL,
                        models::get_model,
                        path!("mental_model_id", take_id(&mut args, "mental_model_id")?)
                    ),
                    structured,
                );
            }
            ToolId::CreateMentalModel => {
                let name = required(&args, "name")?;
                if let Some(value) = args.remove("mental_model_id") {
                    args.insert("id".into(), value);
                }
                trigger_patch(&mut args, TriggerTarget::NewModel)?;
                let Json(mut value) = local_body!(CREATE_MODEL, models::create_model, path!());
                created(&mut value, "Mental model", &name);
                value
            }
            ToolId::UpdateMentalModel => {
                trigger_patch(&mut args, TriggerTarget::Model)?;
                return ToolOutput::serialize(
                    &local_body!(
                        UPDATE_MODEL,
                        models::update_model,
                        path!("mental_model_id", take_id(&mut args, "mental_model_id")?)
                    )
                    .0,
                    structured,
                );
            }
            ToolId::DeleteMentalModel => {
                let resource = take_id(&mut args, "mental_model_id")?;
                local_plain!(
                    DELETE_MODEL,
                    models::delete_model,
                    path!("mental_model_id", resource.clone())
                );
                json!({"status":"deleted","mental_model_id":resource})
            }
            ToolId::RefreshMentalModel => {
                let resource = take_id(&mut args, "mental_model_id")?;
                let Json(mut value) = local_body!(
                    REFRESH_MODEL,
                    models::refresh_model,
                    path!("mental_model_id", resource.clone())
                );
                value["message"] = json!(format!("Refresh queued for mental model '{resource}'."));
                value
            }
            ToolId::ClearMentalModel => {
                let resource = take_id(&mut args, "mental_model_id")?;
                let value = local_plain!(
                    CLEAR_MODEL,
                    models::clear_model_id,
                    path!("mental_model_id", resource.clone())
                );
                json!({"status":"cleared","mental_model_id":value,"message":format!("Mental model '{resource}' content cleared. Call refresh_mental_model to rebuild.")})
            }
            ToolId::GetPageTree => {
                let path = path!();
                return Ok(endpoint!(PAGE_TREE, async {
                    let query =
                        ApiQuery::from_values(args, Some(endpoints::PAGE_TREE.operation()))?;
                    models::page_tree_with(State(self.state.clone()), path, query, move |tree| {
                        ToolOutput::serialize(&tree, structured)
                    })
                    .await
                }));
            }
            ToolId::SearchPages => {
                let config = scope.config.clone();
                let path = path!();
                let page = endpoint!(SEARCH_PAGES, async {
                    let ApiQuery(query) =
                        ApiQuery::from_values(args, Some(endpoints::SEARCH_PAGES.operation()))?;
                    models::query_search(&self.state, &path, query, true, Some(&config)).await
                })
                .0;
                return ToolOutput::serialize(&page, structured);
            }
            ToolId::GetPage => plain!(
                GET_PAGE,
                models::get_page_summary,
                path!("page_id", take_id(&mut args, "page_id")?)
            ),
            ToolId::CreatePageFolder => {
                let (_, Json(node)) = local_body!(CREATE_FOLDER, models::create_folder, path!());
                return ToolOutput::serialize(&node, structured);
            }
            ToolId::CreatePage => {
                let name = required(&args, "name")?;
                trigger_patch(&mut args, TriggerTarget::Page)?;
                let (_, Json(mut value)) = local_body!(CREATE_PAGE, models::create_page, path!());
                created(&mut value, "Page", &name);
                value
            }
            ToolId::UpdatePageNode => {
                trigger_patch(&mut args, TriggerTarget::Page)?;
                if args.get("parent_id").and_then(Value::as_str) == Some("root") {
                    args.insert("parent_id".into(), Value::Null);
                }
                let Json(node) = local_body!(
                    UPDATE_NODE,
                    models::update_node,
                    path!("node_id", take_id(&mut args, "node_id")?)
                );
                return ToolOutput::serialize(&node, structured);
            }
            ToolId::DeletePageNode => {
                let resource = take_id(&mut args, "node_id")?;
                local_plain!(
                    DELETE_NODE,
                    models::delete_node,
                    path!("node_id", resource.clone())
                );
                json!({"status":"deleted","node_id":resource})
            }
            ToolId::ListDirectives => {
                let page = query!(LIST_DIRECTIVES, models::list_directives, path!());
                return ToolOutput::serialize(&page.page, structured);
            }
            ToolId::CreateDirective => {
                local_body!(CREATE_DIRECTIVE, models::create_directive, path!()).0
            }
            ToolId::DeleteDirective => {
                let resource = take_id(&mut args, "directive_id")?;
                local_plain!(
                    DELETE_DIRECTIVE,
                    models::delete_directive,
                    path!("directive_id", resource.clone())
                );
                json!({"status":"deleted","directive_id":resource})
            }
        };
        ToolOutput::from_value(value, structured)
    }

    async fn write_bank(&self, scope: &CallScope, mut args: JsonObject) -> ApiResult<Value> {
        check_body_limit(&args, self.state.body_limit())?;
        if scope.bank.identity.is_none() {
            hs_store::validate_new_bank_id(&scope.bank.bank)?;
        }
        let name = take_string(args.remove("name"));
        let mut updates = take_object(args.remove("config_updates"));
        if let Some(mission) = args.remove("mission") {
            updates
                .entry("reflect_mission".to_owned())
                .or_insert(mission);
        }
        let profile = banks::write_profile(
            &self.state,
            &scope.bank.bank,
            &scope.ctx,
            true,
            name,
            updates,
        )
        .await?;
        Ok(banks::profile_payload(profile, false))
    }
}

fn created(value: &mut Value, kind: &str, name: &str) {
    value["status"] = json!("created");
    value["message"] = json!(format!(
        "{kind} '{name}' created. Content is being generated asynchronously."
    ));
}

fn normalize_budget(args: &mut JsonObject, default: &str) {
    let budget = args
        .get("budget")
        .and_then(Value::as_str)
        .unwrap_or(default)
        .to_ascii_lowercase();
    args.insert(
        "budget".into(),
        json!(if matches!(budget.as_str(), "low" | "mid" | "high") {
            budget.as_str()
        } else {
            default
        }),
    );
    if !args.contains_key("tags") {
        args.remove("tags_match");
    }
}
fn recall_arguments(args: &mut JsonObject) {
    normalize_budget(args, "high");
    let mut include = JsonObject::new();
    for (option, limit, field) in [
        ("include_chunks", "max_chunk_tokens", "chunks"),
        ("include_entities", "max_entity_tokens", "entities"),
        (
            "include_source_facts",
            "max_source_facts_tokens",
            "source_facts",
        ),
    ] {
        let enabled = args
            .remove(option)
            .and_then(|value| value.as_bool())
            .unwrap_or_default();
        let max_tokens = args.remove(limit).unwrap_or(Value::Null);
        include.insert(
            field.into(),
            if enabled {
                json!({"max_tokens":max_tokens})
            } else {
                Value::Null
            },
        );
    }
    args.insert("include".into(), Value::Object(include));
}
fn reflect_arguments(args: &mut JsonObject) -> (bool, bool) {
    normalize_budget(args, "low");
    let based_on = args
        .remove("include_based_on")
        .and_then(|value| value.as_bool())
        .unwrap_or_default();
    let trace = args
        .remove("include_trace")
        .and_then(|value| value.as_bool())
        .unwrap_or_default();
    args.insert("include".into(), json!({"facts": if based_on { json!({}) } else { Value::Null }, "tool_calls": if trace { json!({"output":true}) } else { Value::Null }}));
    (based_on, trace)
}
#[derive(Clone, Copy)]
enum TriggerTarget {
    NewModel,
    Model,
    Page,
}

fn trigger_patch(args: &mut JsonObject, target: TriggerTarget) -> ApiResult<()> {
    let mut trigger = take_object(args.remove("trigger"));
    let refresh = if matches!(target, TriggerTarget::Page) {
        "refresh_after_consolidation"
    } else {
        "trigger_refresh_after_consolidation"
    };
    for (legacy, field) in [
        ("tags_match", "tags_match"),
        (refresh, "refresh_after_consolidation"),
    ] {
        if let Some(value) = args.remove(legacy) {
            if trigger
                .get(field)
                .is_some_and(|existing| existing != &value)
            {
                return Err(Error::BadRequest(format!(
                    "trigger.{field} conflicts with {legacy}; set it in one place"
                ))
                .into());
            }
            trigger.insert(field.into(), value);
        }
    }
    if matches!(target, TriggerTarget::NewModel) && trigger.is_empty() {
        trigger.insert("refresh_after_consolidation".into(), json!(false));
    }
    if !trigger.is_empty() {
        args.insert("trigger".into(), Value::Object(trigger));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn body_limit_matches_exact_serialized_size() {
        let controls: String = (0..=127).map(char::from).collect();
        for value in [
            json!({}),
            json!({"a":false,"b":null,"c":42}),
            json!({"é": ["\u{0000}\n\t\\\"", "🌊", {"nested": 1.25}]}),
            json!({"controls": controls.repeat(200), "unicode": "é🌊界"}),
            json!({"text": "word".repeat(10000)}),
            json!({"items": ["word".repeat(10000), "tail"]}),
        ] {
            let args = value.as_object().unwrap();
            let len = serde_json::to_vec(args).unwrap().len();
            assert!(check_body_limit(args, len - 1).is_err());
            assert!(check_body_limit(args, 1).is_err());
            assert!(check_body_limit(args, len).is_ok());
            assert!(check_body_limit(args, len * 10).is_ok());
        }
    }

    #[test]
    fn trigger_patch_retains_null_and_rejects_conflicting_legacy_fields() {
        let mut args = json!({"trigger":{"refresh_cron":null},"tags_match":"all"})
            .as_object()
            .unwrap()
            .clone();
        trigger_patch(&mut args, TriggerTarget::Model).unwrap();
        assert_eq!(
            args["trigger"],
            json!({"refresh_cron":null,"tags_match":"all"})
        );
        let mut conflict = json!({"trigger":{"tags_match":"any"},"tags_match":"all"})
            .as_object()
            .unwrap()
            .clone();
        assert!(trigger_patch(&mut conflict, TriggerTarget::Model).is_err());
    }
}
