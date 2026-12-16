# 12 — MCP server (`hs-api::mcp`)

Phase W3 (core tools), W4 (rest). One agent. Depends on the engine API (docs 05–10) only —
tools are thin wrappers, same as HTTP handlers.

Python references: `api/mcp.py` (servers, mounting, auth, bank resolution),
`mcp_tools.py` (all tool definitions, descriptions, input models, `_ALL_TOOLS` L82,
`_KNOWLEDGE_TOOLS`, `_SESSION_TOOLS`, `_RENAMED_TOOLS`, bank-level allowlist filter ~L964),
`mcp_local.py` (stdio entry), `hindsight-docs/docs/developer/mcp*.md(x)`.

## 1. Crate

`rmcp` 3.x with features `server`, `macros`, `transport-streamable-http-server`
(+ `transport-io` for the local stdio binary). Tools via `#[tool_router]` /
`#[tool(description = "...")]` on an impl; input schemas from `schemars` structs.
Mount the streamable-HTTP service into axum under the prefix (`/mcp` default,
`HINDSIGHT_API_MCP_PREFIX`). `mcp_stateless` config → stateless mode (no session id).
Streamable HTTP only (no legacy SSE), same as Python.

## 2. Endpoints & bank resolution

| URL | Mode | Tools | bank_id source |
|---|---|---|---|
| `/mcp/` | multi-bank | all (`_ALL_TOOLS` incl. knowledge tools) with optional `bank_id` argument | arg › `X-Bank-Id` header › `HINDSIGHT_MCP_BANK_ID` env › `default` |
| `/mcp/{bank_id}/` | single-bank | bank-scoped subset (`_SINGLE_BANK_TOOLS`): no bank_id arg, no bank management | URL |
| `/mcp/kb/{bank_id}/` | knowledge bank | `_KNOWLEDGE_TOOLS` subset (P2) | URL |

Implement as three `rmcp` service instances sharing one tool implementation struct
parameterised by mode (whether `bank_id` appears in schemas, which tools are listed).

Tool filtering (both `tools/list` and invocation): global `HINDSIGHT_API_MCP_ENABLED_TOOLS`
› bank config `mcp_enabled_tools`; renamed legacy names accepted
(`canonical_tool_names`) but never listed; session tools hidden unless
`enable_sessions`.

## 3. Tools

Memory: `retain` (async, returns operation id), `sync_retain`, `recall`, `reflect`.
Banks: `list_banks`, `create_bank`, `get_bank`, `get_bank_stats`, `update_bank`,
`delete_bank`, `clear_memories`. Mental models: `list_/search_/get_/create_/update_/
delete_/refresh_/clear_mental_model`. Directives: `list_/create_/delete_directive`.
Memories: `list_memories`, `get_memory`, `update_memory`, `invalidate_memory`. Documents:
`list_/get_/update_/delete_document`. Operations: `list_/get_/cancel_operation`.
`list_tags`. Pages: `get_page_tree`, `search_pages`, `get_page`, `create_page_folder`,
`create_page`, `update_page_node`, `delete_page_node`. Sessions (P2): `list_/search_/
get_session`. Knowledge (P2): `list_/create_/get_/delete_knowledge_bank`,
`search_knowledge_bank`, `ingest_knowledge_text`, `list_/get_/delete_knowledge_document`,
`list_knowledge_tags`.

Rules to keep:
- **Descriptions verbatim** from `mcp_tools.py` (some are built dynamically from config,
  e.g. retain/recall descriptions mention the bank mission — port the builder). Store as
  `prompts/mcp__<tool>.txt`.
- Tool annotations (`readOnlyHint`, `destructiveHint`, …) per `_tool_annotations`.
- Inputs are the same engine input types the HTTP handlers use (doc 11 §5, doc 18 A7);
  MCP-only differences (no `bank_id` in single-bank mode) are applied when building the
  schema. `MentalModelTriggerInput` = all trigger fields optional,
  `extra="forbid"`, merged over stored trigger with only set fields
  (`Option<Option<T>>` via `serde_with::rust::double_option` to distinguish absent from null).
- `recall`: `tags_match` forwarded only when `tags` is present.
- Errors → MCP tool error results with the same message text as HTTP `detail`.
- Output: JSON text content (Python returns dicts; `output_schema=None` for recall).

## 4. Auth

`HINDSIGHT_API_MCP_AUTH_TOKEN` (legacy bearer) else tenant extension `authenticate_mcp`
(doc 13). `RequestContext.transport = Mcp`, `mcp_authenticated = true`.

## 5. Local stdio (`hindsight-mcp-local`, P2)

`mcp_local.py`: stdio server bound to one bank against a local engine; ship as a separate
bin using `rmcp` stdio transport.

## 6. Tests

- `rmcp` client in-process: list tools per mode and per allowlist; call retain/recall/
  reflect with MockLlm; schema of every tool snapshot-tested (`insta`) and compared to the
  Python server's `tools/list` output (captured once, doc 17).
- System stories `*mcp*` (doc 17).
