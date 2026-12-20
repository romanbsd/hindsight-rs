#!/usr/bin/env python3
"""Capture tools/list from the pinned reference FastMCP registrars without starting a database.

Run with the reference FastMCP version installed (see hindsight/uv.lock).
The registrars' bodies are original; only the unused engine and context are stubs.
"""
import argparse
import ast
import asyncio
from collections.abc import Awaitable, Iterable
from datetime import datetime, timezone, tzinfo
from enum import Enum
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Callable, Literal

from fastmcp import Client, FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationInfo, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "hindsight/hindsight-api-slim/hindsight_api"


def load_nodes(namespace, source, names=(), prefixes=()):
    tree = ast.parse(source.read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        else:
            continue
        if name in names or name.startswith(prefixes):
            if name.startswith("_register_") and isinstance(node, ast.FunctionDef):
                # Knowledge registrars import engine-only helpers before defining their tools.
                # No tool is invoked in this schema-only server.
                node.body = [statement for statement in node.body if not isinstance(statement, ast.ImportFrom)]
            nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)


async def capture():
    namespace = dict(globals(), MemoryEngine=object, MCPToolsConfig=SimpleNamespace, RequestContext=object)
    load_nodes(namespace, REFERENCE / "config.py", ("DEFAULT_MCP_RETAIN_DESCRIPTION", "DEFAULT_MCP_RECALL_DESCRIPTION"))
    load_nodes(namespace, REFERENCE / "engine/search/tags.py", ("TagsMatch",))
    load_nodes(namespace, REFERENCE / "engine/response_models.py", ("Budget",))
    from pydantic import AfterValidator
    namespace["AfterValidator"] = AfterValidator
    load_nodes(namespace, REFERENCE / "pagination.py", ("MAX_PAGE_LIMIT", "trim_to", "TRIM_TO_PAGE"))
    load_nodes(namespace, REFERENCE / "mcp_tools.py", (
        "ObservationScopes", "MentalModelTriggerInput", "_Offset", "_Limit", "_PositiveLimit", "_OperationsLimit",
        "_tool_annotations", "_READ_ONLY_TOOLS", "_DESTRUCTIVE_TOOLS", "_ALL_TOOLS", "_KNOWLEDGE_TOOLS",
        "_BANK_ID_DOC", "_RENAMED_TOOLS",
    ), ("_register_", "_SESSIONS_", "_Knowledge"))
    mcp_source = ast.parse((REFERENCE / "api/mcp.py").read_text())
    single_tools = next(
        node.value for node in ast.walk(mcp_source)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        and node.target.id == "_SINGLE_BANK_TOOLS"
    )
    assert isinstance(single_tools, ast.Call) and isinstance(single_tools.func, ast.Name) and single_tools.func.id == "frozenset"
    single_tools = frozenset(ast.literal_eval(single_tools.args[0]))
    knowledge_excluded = next(
        node.value.right for node in ast.walk(mcp_source)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.BinOp)
        and isinstance(node.value.left, ast.Name) and node.value.left.id == "_KNOWLEDGE_TOOLS"
        and isinstance(node.value.op, ast.Sub)
        and any(isinstance(target, ast.Name) and target.id == "base_tools" for target in node.targets)
    )
    knowledge_tools = namespace["_KNOWLEDGE_TOOLS"] - ast.literal_eval(knowledge_excluded)
    result = {"aliases": dict(sorted(namespace["_RENAMED_TOOLS"].items()))}
    for mode in ("multi", "single", "knowledge"):
        config = SimpleNamespace(include_bank_id_param=mode == "multi", retain_description=None, recall_description=None)
        mcp = FastMCP("hindsight-mcp-server")
        names = namespace["_ALL_TOOLS"].copy()
        if mode == "single":
            names = single_tools
        elif mode == "knowledge":
            names = knowledge_tools
        for name in sorted(names):
            register = namespace.get("_register_" + name)
            if register:
                register(mcp, None, config)
        namespace["_register_session_tools"](mcp, None, config, names)
        async with Client(mcp) as client:
            tools = await client.list_tools()
        assert {tool.name for tool in tools} == names, (mode, names - {tool.name for tool in tools})
        result[mode] = [tool.model_dump(mode="json", by_alias=True, exclude_none=True) for tool in sorted(tools, key=lambda t: t.name)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = asyncio.run(capture())
    files = {ROOT / "docs/reference/mcp-tools.json": json.dumps(result, ensure_ascii=False, indent=2) + "\n"}
    # Index the reference snapshot by UTF-8 byte offsets. Runtime catalogs can
    # select the implemented definitions without decoding any other records.
    snapshot = files[ROOT / "docs/reference/mcp-tools.json"]
    single = {tool["name"]: tool["inputSchema"] for tool in result["single"]}
    index = "// @generated by scripts/golden/mcp_tools.py.\nuse super::catalog::Mode;\n"
    index += "type Entry = (&'static str, usize, usize, bool);\n"
    decoder = json.JSONDecoder()
    for mode in ("multi", "single", "knowledge"):
        marker = f'"{mode}": ['
        pos = snapshot.index(marker) + len(marker)
        index += f"#[rustfmt::skip]\nconst {mode.upper()}: &[Entry] = &[\n"
        for tool in result[mode]:
            while snapshot[pos].isspace() or snapshot[pos] == ",":
                pos += 1
            decoded, end = decoder.raw_decode(snapshot, pos)
            assert decoded == tool
            start_byte, end_byte = len(snapshot[:pos].encode()), len(snapshot[:end].encode())
            schema = tool["inputSchema"]
            properties = dict(schema["properties"])
            bank = properties.pop("bank_id", None)
            base = dict(schema, properties=properties)
            shared = (mode == "multi" and tool["name"] in single
                      and base == single[tool["name"]]
                      and bank is not None and bank.get("anyOf") == [{"type": "string"}, {"type": "null"}]
                      and bank.get("default", object()) is None
                      and "bank_id" not in schema.get("required", []))
            index += f'    ("{tool["name"]}", {start_byte:_}, {end_byte:_}, {str(shared).lower()}),\n'
            pos = end
        index += "];\n"
    index += "pub(super) fn entries(mode: Mode) -> &'static [Entry] {\n    match mode {\n        Mode::Multi => MULTI,\n        Mode::Single => SINGLE,\n        Mode::Knowledge => KNOWLEDGE,\n    }\n}\n"
    files[ROOT / "crates/hs-api/src/mcp/catalog_index.rs"] = index
    aliases = "// @generated by scripts/golden/mcp_tools.py.\n"
    aliases += "pub(super) fn canonical(name: &str) -> &str {\n    match name {\n"
    for old, new in result["aliases"].items():
        aliases += f'        {json.dumps(old)} => {json.dumps(new)},\n'
    aliases += "        _ => name,\n    }\n}\n"
    files[ROOT / "crates/hs-api/src/mcp/aliases.rs"] = aliases
    descriptions = "// @generated by scripts/golden/mcp_tools.py.\nuse super::catalog::Mode;\n"
    descriptions += "#[rustfmt::skip]\npub(super) fn description(mode: Mode, name: &str) -> Option<&'static str> {\n"
    descriptions += "    Some(match (mode, name) {\n"
    multi = {tool["name"]: tool["description"] for tool in result["multi"]}
    for mode in ("single", "knowledge"):
        for tool in result[mode]:
            name, description = tool["name"], tool["description"]
            if multi.get(name) != description:
                hashes = ""
                while '"' + hashes in description:
                    hashes += "#"
                literal = f'r{hashes}"{description}"{hashes}'
                descriptions += f'        (Mode::{mode.capitalize()}, "{name}") => {literal},\n'
    for name in multi:
        descriptions += f"""        (_, "{name}") => include_str!("../../../../prompts/mcp__{name}.txt").strip_suffix('\\n').expect("generated prompt newline"),\n"""
    descriptions += "        _ => return None,\n    })\n}\n"
    files[ROOT / "crates/hs-api/src/mcp/descriptions.rs"] = descriptions
    for tool in result["multi"]:
        files[ROOT / "prompts" / f"mcp__{tool['name']}.txt"] = tool["description"] + "\n"
    for path, content in files.items():
        if args.check:
            assert path.read_text() == content, f"Reference changed: {path.relative_to(ROOT)}"
        else:
            path.write_text(content)
    print("Captured " + ", ".join(f"{mode}: {len(tools)}" for mode, tools in result.items()))


if __name__ == "__main__":
    main()
