//! Streamable HTTP and local MCP adapters for the shared Hindsight services.
#[cfg(test)]
mod admission_tests;
mod aliases;
mod catalog;
mod catalog_index;
mod descriptions;
mod dispatch;
mod transport;
mod wire;

use std::{borrow::Cow, sync::Arc};

use axum::http::request::Parts;
use hs_core::{Error, RequestContext, Transport};
use rmcp::{
    ErrorData, RoleServer, ServerHandler,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
        InitializeRequestParams, InitializeResult, ListToolsResult, PaginatedRequestParams,
        ProtocolVersion, ServerCapabilities, ServerConfig,
    },
    service::RequestContext as McpContext,
};
use serde_json::{Value, json};

use crate::{ApiResult, AppState, extract::ResolvedBank};
use catalog::{Mode, ToolId, ToolSet, canonical, definition, listed_tools};
pub(crate) use transport::http_router;

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct ForwardedContext(pub RequestContext);

#[derive(Clone)]
struct AuthenticatedBank {
    bank: String,
    ctx: RequestContext,
}

struct Scope {
    bank: String,
    ctx: RequestContext,
}

struct CallScope {
    bank: ResolvedBank,
    config: Arc<hs_core::config::HindsightConfig>,
    ctx: RequestContext,
}

#[derive(Clone)]
struct Server {
    state: Arc<AppState>,
    global_policy: ToolSet,
    listed: Arc<[(ToolId, rmcp::model::Tool)]>,
    mode: Mode,
    local_bank: Option<String>,
}

impl Server {
    fn new(
        state: Arc<AppState>,
        mode: Mode,
        local_bank: Option<String>,
        global_policy: ToolSet,
    ) -> Self {
        let global_policy = global_policy.restrict_features(&state.config);
        let listed = listed_tools(
            mode,
            state.config.mcp_instructions.as_deref(),
            global_policy,
        )
        .into();
        Self {
            state,
            global_policy,
            listed,
            mode,
            local_bank,
        }
    }

    async fn scope(&self, context: &mut McpContext<RoleServer>) -> Result<Scope, ErrorData> {
        let cancel = context.ct.child_token();
        if let Some(parts) = context.extensions.get_mut::<Parts>()
            && let Some(auth) = parts.extensions.remove::<AuthenticatedBank>()
        {
            let mut ctx = auth.ctx;
            ctx.cancel = cancel;
            return Ok(Scope {
                bank: auth.bank,
                ctx,
            });
        }
        let bank = self
            .local_bank
            .as_ref()
            .ok_or_else(|| ErrorData::internal_error("MCP request scope missing", None))?;
        let ctx = RequestContext {
            transport: Transport::Mcp,
            api_key: self
                .state
                .config
                .mcp_local_api_key
                .as_deref()
                .map(Arc::from),
            user_initiated: true,
            cancel,
            ..Default::default()
        };
        let ctx = self
            .state
            .authenticate(ctx)
            .await
            .map_err(|error| Self::protocol_error(&error))?;
        Ok(Scope {
            bank: bank.clone(),
            ctx,
        })
    }

    async fn resolve_bank(&self, bank: &str, ctx: &RequestContext) -> ApiResult<ResolvedBank> {
        if bank.is_empty() || bank.contains('\0') {
            return Err(Error::BadRequest("Invalid bank ID".into()).into());
        }
        ResolvedBank::resolve(&self.state, bank, ctx).await
    }
    async fn bank_config(
        &self,
        scope: &Scope,
        bank: &str,
    ) -> ApiResult<Arc<hs_core::config::HindsightConfig>> {
        Ok(self.state.resolver.resolve(bank, &scope.ctx).await?)
    }
    async fn available_policy(
        &self,
        scope: &Scope,
        bank: &str,
        config: &hs_core::config::HindsightConfig,
    ) -> ApiResult<ToolSet> {
        let mut policy = self
            .global_policy
            .intersect(ToolSet::from_names(config.mcp_enabled_tools.as_deref()));
        if let Some(validator) = self.state.engine.validator() {
            let mut storage = [""; ToolId::COUNT];
            let names = policy.write_names(self.listed.iter().map(|(id, _)| *id), &mut storage);
            if let Some(names) = validator
                .filter_mcp_tools(
                    hs_engine::ext::BankAccess {
                        bank,
                        operation: "mcp_tools",
                        ctx: &scope.ctx,
                    },
                    names,
                )
                .await?
            {
                policy = policy.intersect(ToolSet::from_names(Some(&names)));
            }
        }
        Ok(policy)
    }
    async fn tool_allowed(
        &self,
        scope: &Scope,
        bank: &str,
        config: &hs_core::config::HindsightConfig,
        id: ToolId,
    ) -> ApiResult<bool> {
        if self.state.engine.validator().is_none() {
            return Ok(ToolSet::allows(config.mcp_enabled_tools.as_deref(), id));
        }
        Ok(self
            .available_policy(scope, bank, config)
            .await?
            .contains(id))
    }
    fn protocol_error(error: &crate::ApiError) -> ErrorData {
        ErrorData::internal_error(error_message(&error.0), None)
    }
}

impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
            .with_protocol_version(ProtocolVersion::V_2025_11_25)
            .with_server_info(Implementation::new(
                "hindsight-mcp-server",
                env!("CARGO_PKG_VERSION"),
            ))
    }

    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        Cow::Borrowed(&[
            ProtocolVersion::V_2025_11_25,
            ProtocolVersion::V_2025_06_18,
            ProtocolVersion::V_2025_03_26,
        ])
    }

    async fn initialize(
        &self,
        request: InitializeRequestParams,
        mut context: McpContext<RoleServer>,
    ) -> Result<InitializeResult, ErrorData> {
        context.peer.set_peer_info(request.clone());
        let mut result = self.negotiate_initialize(&request)?;
        if self.mode != Mode::Multi {
            let scope = self.scope(&mut context).await?;
            let bank = self
                .resolve_bank(&scope.bank, &scope.ctx)
                .await
                .map_err(|error| Self::protocol_error(&error))?;
            let config = self
                .bank_config(&scope, &bank.bank)
                .await
                .map_err(|error| Self::protocol_error(&error))?;
            result
                .instructions
                .clone_from(&config.mcp_server_instructions);
        }
        Ok(result)
    }

    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        mut context: McpContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        let scope = self.scope(&mut context).await?;
        let bank = self
            .resolve_bank(&scope.bank, &scope.ctx)
            .await
            .map_err(|error| Self::protocol_error(&error))?;
        let config = self
            .bank_config(&scope, &bank.bank)
            .await
            .map_err(|error| Self::protocol_error(&error))?;
        let policy = self
            .available_policy(&scope, &bank.bank, &config)
            .await
            .map_err(|error| Self::protocol_error(&error))?;
        let listed = self
            .listed
            .iter()
            .filter(|(id, _)| policy.contains(*id))
            .map(|(_, tool)| tool.clone())
            .collect();
        Ok(ListToolsResult::with_all_items(listed))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        mut context: McpContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let name = canonical(&request.name);
        let unknown = || ErrorData::invalid_params(format!("Unknown tool: {name}"), None);
        let id = ToolId::parse(name)
            .filter(|id| self.global_policy.contains(*id))
            .ok_or_else(unknown)?;
        let definition = definition(self.mode, id).ok_or_else(unknown)?;
        debug_assert_eq!(id.name(), name);
        let structured = definition.tool.output_schema.is_some();
        let scope = self.scope(&mut context).await?;
        let bank = match self.resolve_bank(&scope.bank, &scope.ctx).await {
            Ok(value) => value,
            Err(error) => return Ok(tool_error(id, &error_message(&error.0), structured).into()),
        };
        let config = self
            .bank_config(&scope, &bank.bank)
            .await
            .map_err(|error| Self::protocol_error(&error))?;
        if !self
            .tool_allowed(&scope, &bank.bank, &config, id)
            .await
            .map_err(|error| Self::protocol_error(&error))?
        {
            return Err(unknown());
        }
        let arguments = match definition.arguments(request.arguments.unwrap_or_default()) {
            Ok(args) => args,
            Err(error) => return Ok(tool_error(id, &error, structured).into()),
        };
        // D-099: the target bank must allow the operation independently of the
        // session's tool policy. The same bank identity reuses its resolved configuration.
        let (target, config) = match arguments.bank_id.as_deref() {
            Some(target) if target != scope.bank && target != bank.bank => {
                let target = match self.resolve_bank(target, &scope.ctx).await {
                    Ok(value) => value,
                    Err(error) => {
                        return Ok(tool_error(id, &error_message(&error.0), structured).into());
                    }
                };
                let config = if target.bank != bank.bank || target.identity != bank.identity {
                    let config = self
                        .bank_config(&scope, &target.bank)
                        .await
                        .map_err(|error| Self::protocol_error(&error))?;
                    if !self
                        .tool_allowed(&scope, &target.bank, &config, id)
                        .await
                        .map_err(|error| Self::protocol_error(&error))?
                    {
                        return Err(unknown());
                    }
                    config
                } else {
                    config
                };
                (target, config)
            }
            _ => (bank, config),
        };
        if !id.is_knowledge() && id != ToolId::ListBanks && target.is_knowledge() {
            return Ok(tool_error(id, "Expected a memory bank", structured).into());
        }
        let started = std::time::Instant::now();
        let audit_bank = target.bank.clone();
        let scope = CallScope {
            bank: target,
            config,
            ctx: scope.ctx,
        };
        let audit = begin_tool_audit(&self.state, &scope, id, &arguments.body);
        // rmcp runs calls in its own tasks: a panic must still produce a tool error.
        let mut call = Box::pin(self.dispatch(id, scope, arguments.body, structured));
        let result = std::future::poll_fn(|cx| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| call.as_mut().poll(cx)))
                .unwrap_or_else(|_| {
                    let error = anyhow::anyhow!("MCP tool panicked");
                    std::task::Poll::Ready(Err(crate::ApiError(Error::Other(error))))
                })
        })
        .await;
        let status = if result.is_ok() { "ok" } else { "error" };
        finish_tool_audit(audit, &result, status);
        if let Err(error) = &result
            && error.status().is_server_error()
        {
            tracing::error!(tool=name,bank=%audit_bank,error=?error.0,"MCP tool failed");
        }
        tracing::info!(tool=name,bank=%audit_bank,status,duration_ms=started.elapsed().as_millis(),"mcp tool");
        Ok(match result {
            Ok(value) => value.into_result(false),
            Err(error) => tool_error(id, &error_message(&error.0), structured),
        }
        .into())
    }
}

fn begin_tool_audit(
    state: &AppState,
    scope: &CallScope,
    id: ToolId,
    arguments: &hs_core::types::JsonObject,
) -> Option<hs_engine::audit::Event> {
    if !id.audited() {
        return None;
    }
    let schema = state.schema(&scope.ctx).ok()?;
    let mut event = hs_engine::audit::Event::begin(
        &state.store,
        &schema,
        &scope.config,
        &scope.bank.bank,
        id.name(),
        "mcp",
        &scope.ctx,
    )?;
    if let Some((identity, _)) = &scope.bank.identity {
        event.metadata("bank_internal_id", json!(identity));
    }
    event.request_object(arguments);
    Some(event)
}

fn finish_tool_audit(
    audit: Option<hs_engine::audit::Event>,
    result: &ApiResult<ToolOutput>,
    status: &str,
) {
    if let Some(mut event) = audit {
        if event.recording()
            && let Ok(output) = result
        {
            // Preserve the bounded textual MCP response summary, scrubbing structured payloads first.
            let redacted = serde_json::from_str::<Value>(&output.text)
                .ok()
                .map(|value| hs_engine::audit::capture(&value).to_string());
            let text = redacted
                .as_deref()
                .unwrap_or(&output.text)
                .chars()
                .take(4096)
                .collect::<String>();
            event.response(&json!({"result":text}));
        }
        event.finish(status);
    }
}

fn error_message(error: &Error) -> String {
    let detail = crate::error::public_detail(error);
    detail
        .as_str()
        .map_or_else(|| detail.to_string(), str::to_owned)
}

struct ToolOutput {
    text: String,
    structured: Option<Value>,
}

impl ToolOutput {
    fn from_value(value: Value, structured: bool) -> ApiResult<Self> {
        let text = serde_json::to_string(&value).map_err(|error| Error::Other(error.into()))?;
        Ok(Self {
            text,
            structured: structured.then_some(value),
        })
    }

    fn serialize(value: &impl serde::Serialize, structured: bool) -> ApiResult<Self> {
        if structured {
            let value = serde_json::to_value(value).map_err(|error| Error::Other(error.into()))?;
            Self::from_value(value, true)
        } else {
            let text = serde_json::to_string(value).map_err(|error| Error::Other(error.into()))?;
            Ok(Self {
                text,
                structured: None,
            })
        }
    }

    fn into_result(self, failed: bool) -> CallToolResult {
        let content = vec![ContentBlock::text(self.text)];
        let mut result = if failed {
            CallToolResult::error(content)
        } else {
            CallToolResult::success(content)
        };
        result.structured_content = self.structured;
        result
    }
}
fn tool_error(id: ToolId, message: &str, structured: bool) -> CallToolResult {
    let value = match id {
        ToolId::Retain | ToolId::SyncRetain => json!({"status":"error","message":message}),
        ToolId::Recall => json!({"error":message,"results":[]}),
        ToolId::Reflect => json!({"error":message,"text":""}),
        ToolId::ListBanks => json!({"error":message,"banks":[]}),
        ToolId::ListMentalModels | ToolId::ListDirectives => json!({"error":message,"items":[]}),
        _ => json!({"error":message}),
    };
    ToolOutput {
        text: value.to_string(),
        structured: structured.then_some(value),
    }
    .into_result(true)
}

/// Run the local, single-bank MCP server over stdin and stdout.
/// # Errors
/// Propagates MCP transport startup, service and shutdown failures.
pub async fn serve_stdio(state: Arc<AppState>, bank: String) -> hs_core::Result<()> {
    use rmcp::ServiceExt;
    let cancel = state.mcp_shutdown.clone();
    let policy = ToolSet::from_names(state.config.mcp_enabled_tools.as_deref());
    let server = Server::new(state, Mode::Single, Some(bank), policy);
    // D-099: both transports honor HTTP_MAX_BODY_SIZE for incoming JSON frames.
    let (read, write) = rmcp::transport::stdio_pipes();
    let transport = rmcp::transport::async_rw::AsyncRwTransport::new_server(read, write)
        .with_max_line_length(server.state.body_limit());
    let peer = Box::pin(server.serve_with_ct(transport, cancel))
        .await
        .map_err(anyhow::Error::from)?;
    peer.waiting().await.map_err(anyhow::Error::from)?;
    Ok(())
}
