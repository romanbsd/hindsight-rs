//! Streamable HTTP and local MCP adapters for the shared Hindsight services.
mod aliases;
#[cfg(test)]
mod bench;
mod catalog;
mod catalog_index;
mod descriptions;
mod dispatch;
#[cfg(test)]
mod pass3_tree_baseline;
#[cfg(test)]
mod pass3_wire_baseline;
#[cfg(test)]
mod previous_wire;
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
    api_key: Option<String>,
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

    fn scope(&self, context: &mut McpContext<RoleServer>) -> Result<Scope, ErrorData> {
        let cancel = context.ct.child_token();
        if let Some(parts) = context.extensions.get_mut::<Parts>()
            && let Some(auth) = parts.extensions.remove::<AuthenticatedBank>()
        {
            let mut ctx = crate::http::context_with_key(
                &self.state.config,
                &parts.headers,
                auth.api_key,
                cancel,
            );
            ctx.transport = Transport::Mcp;
            ctx.mcp_authenticated = true;
            return Ok(Scope {
                bank: auth.bank,
                ctx,
            });
        }
        self.local_bank
            .as_ref()
            .map(|bank| Scope {
                bank: bank.clone(),
                ctx: RequestContext {
                    transport: Transport::Mcp,
                    mcp_authenticated: true,
                    schema: Some(self.state.config.database_schema.clone()),
                    user_initiated: true,
                    cancel,
                    ..Default::default()
                },
            })
            .ok_or_else(|| ErrorData::internal_error("MCP request scope missing", None))
    }

    async fn resolve_bank(&self, bank: &str) -> ApiResult<ResolvedBank> {
        if bank.is_empty() || bank.contains('\0') {
            return Err(Error::BadRequest("Invalid bank ID".into()).into());
        }
        ResolvedBank::resolve(&self.state, bank).await
    }
    async fn bank_config(
        &self,
        scope: &Scope,
        bank: &str,
    ) -> ApiResult<Arc<hs_core::config::HindsightConfig>> {
        Ok(self.state.resolver.resolve(bank, &scope.ctx).await?)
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
            let scope = self.scope(&mut context)?;
            let bank = self
                .resolve_bank(&scope.bank)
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
        let scope = self.scope(&mut context)?;
        let bank = self
            .resolve_bank(&scope.bank)
            .await
            .map_err(|error| Self::protocol_error(&error))?;
        let config = self
            .bank_config(&scope, &bank.bank)
            .await
            .map_err(|error| Self::protocol_error(&error))?;
        let policy = self
            .global_policy
            .intersect(ToolSet::from_names(config.mcp_enabled_tools.as_deref()));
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
        let scope = self.scope(&mut context)?;
        let bank = match self.resolve_bank(&scope.bank).await {
            Ok(value) => value,
            Err(error) => return Ok(tool_error(id, &error_message(&error.0), structured).into()),
        };
        let config = self
            .bank_config(&scope, &bank.bank)
            .await
            .map_err(|error| Self::protocol_error(&error))?;
        if !ToolSet::allows(config.mcp_enabled_tools.as_deref(), id) {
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
                let target = match self.resolve_bank(target).await {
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
                    if !ToolSet::allows(config.mcp_enabled_tools.as_deref(), id) {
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
        if id != ToolId::ListBanks && target.is_knowledge() {
            return Ok(tool_error(id, "Expected a memory bank", structured).into());
        }
        let result = Box::pin(self.dispatch(
            id,
            CallScope {
                bank: target,
                config,
                ctx: scope.ctx,
            },
            arguments.body,
            structured,
        ))
        .await;
        Ok(match result {
            Ok(value) => value.into_result(false),
            Err(error) => tool_error(id, &error_message(&error.0), structured),
        }
        .into())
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
    #[cfg(test)]
    fn value(value: Value, structured: bool) -> Self {
        Self {
            text: value.to_string(),
            structured: structured.then_some(value),
        }
    }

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
