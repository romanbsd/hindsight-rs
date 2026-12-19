"""Render the W0 prompt assets from the pinned Python reference.

Run from any directory. The reference AST is loaded without importing model providers.
"""

import argparse
import ast
import copy
import json
import re
import subprocess
from datetime import datetime, timezone, tzinfo
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RETAIN = "retain/fact_extraction.py"
REFLECT = "reflect/prompts.py"
CONSOLIDATION = "consolidation/prompts.py"
DEDUP = "consolidation/consolidator.py"
TEMPLATE_SYNTAX = re.compile(rb"\{\{|\}\}|\{([A-Za-z_][A-Za-z_0-9]*)\}")

RETAIN_CONSTANTS = (
    "_DEFAULT_LANGUAGE_RULE",
    "_LANGUAGE_REMINDER",
    "_CUSTOM_INSTRUCTIONS_REMINDER",
    "_ENTITIES_SECTION",
    "_VERBATIM_ENTITIES_RULE",
    "_SOURCE_SECTION",
    "_BASE_FACT_EXTRACTION_PROMPT",
    "_CONCISE_GUIDELINES",
    "_CONCISE_EXAMPLES",
    "CONCISE_FACT_EXTRACTION_PROMPT",
    "CUSTOM_FACT_EXTRACTION_PROMPT",
    "_VERBATIM_GUIDELINES",
    "VERBATIM_FACT_EXTRACTION_PROMPT",
    "_VERBOSE_ENTITIES_SECTION",
    "VERBOSE_FACT_EXTRACTION_PROMPT",
    "CAUSAL_RELATIONSHIPS_SECTION",
    "OPTIONAL_DIMENSIONS_SECTION",
)

CONSOLIDATION_CONSTANTS = (
    "_DEFAULT_MISSION",
    "_DEFAULT_LANGUAGE_RULE",
    "_OBSERVATION_FIELDS",
    "_SPLIT_INPUT_SECTION",
    "_RULES",
    "_TIME_RULE",
    "_OUTPUT_SECTION",
    "_INPUT_FORMAT",
)

REFLECT_CONSTANTS = (
    "_DEFAULT_ROLE",
    "_DEFAULT_FINAL_ROLE",
    "_TOOLS_LANGUAGE_RULE",
    "_TOOLS_LANGUAGE_RULE_WITH_DIRECTIVES",
    "_CODE_IS_STATE",
    "_GROUNDING_BOUNDARY",
    "NO_IDS_IN_TEXT_RULE",
    "_SYNTHESIS_INSTRUCTIONS",
    "_FINAL_INSTRUCTIONS",
    "_DONE_INSTRUCTIONS",
    "_DOCUMENT_SHAPE_INSTRUCTIONS",
    "ROUND_SEARCH_QUERY_SYSTEM_PROMPT",
    "CLAIMS_SYSTEM_PROMPT",
    "_FINAL_SYSTEM_PROMPT_BASE",
    "_FINAL_LANGUAGE_RULE",
    "_FINAL_LANGUAGE_DIRECTIVES_PRECEDENCE",
    "_ABSTAIN_ANSWER_HEAD",
    "_ABSTAIN_ANSWER_DECIDE",
    "_ABSTAIN_ANSWER_SETTLED",
    "_ABSTAIN_ANSWER_TAIL",
)

REFRESH_CONSTANTS = (
    "STRUCTURED_DELTA_SYSTEM_PROMPT",
    "STRUCTURED_RETRACTION_SYSTEM_PROMPT",
    "DELTA_SYSTEM_PROMPT",
)


class Source:
    """Evaluate only the selected reference definitions and their local dependencies."""

    def __init__(self, engine, path, **namespace):
        self.path = path
        self.filename = engine / path
        self.namespace = namespace
        self.nodes = {}
        for node in ast.parse(self.filename.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    self.nodes[target.id] = node
            elif isinstance(node, ast.FunctionDef):
                self.nodes[node.name] = node

    def definition(self, name):
        if name not in self.namespace:
            node = self.nodes[name]
            dependencies = {
                n.id for n in ast.walk(node)
                if isinstance(n, ast.Name) and n.id in self.nodes and n.id != name
            }
            for dependency in sorted(dependencies, key=lambda key: self.nodes[key].lineno):
                self.definition(dependency)
            code = compile(ast.Module(body=[node], type_ignores=[]), str(self.filename), "exec")
            exec(code, self.namespace)
        return self.namespace[name]


def template_text(text, unescape):
    source = text.encode("utf-8")
    rendered = bytearray()
    fields = []
    end = 0
    for match in TEMPLATE_SYNTAX.finditer(source):
        rendered.extend(source[end:match.start()])
        token = match.group()
        name = match.group(1)
        if name:
            fields.append((len(rendered), name.decode("ascii")))
        elif unescape:
            token = token[:1]
        rendered.extend(token)
        end = match.end()
    rendered.extend(source[end:])
    return rendered.decode("utf-8"), fields


def rustfmt(source):
    return subprocess.run(
        ["rustfmt", "--edition", "2024", "--emit", "stdout"],
        input=source, cwd=ROOT, encoding="utf-8", capture_output=True, check=True,
    ).stdout


def render(reference):
    engine = reference / "hindsight-api-slim/hindsight_api/engine"
    files = {}
    modules = {}
    templated = set()

    def add(area, source, name, *, asset=None, text=None, unescape=False):
        asset = asset or name.lstrip("_")
        text = source.definition(name) if text is None else text
        text, fields = template_text(text, unescape)
        filename = f"{area}__{asset.lower()}.txt"
        files[Path("prompts") / filename] = text
        binding = f'pub const {asset}: &str = include_str!("../../../../prompts/{filename}");'
        if fields:
            templated.add(area)
            offsets = ", ".join(f'({offset}, "{field}")' for offset, field in fields)
            binding += (
                f"\npub const {asset}_TEMPLATE: PromptTemplate = "
                f"PromptTemplate::new({asset}, &[{offsets}]);"
            )
        modules.setdefault(area, []).append(
            f"// hindsight_api/engine/{source.path}:{source.nodes[name].lineno}\n{binding}"
        )

    retain = Source(engine, RETAIN)
    for name in RETAIN_CONSTANTS:
        add("retain", retain, name, unescape=True)

    consolidation = Source(
        engine,
        CONSOLIDATION,
        default_language_section=lambda *_: "{{language_section}}",
        output_language_directive=lambda *_: "{{output_language_directive}}",
    )
    for name in CONSOLIDATION_CONSTANTS:
        add("consolidation", consolidation, name, unescape=True)
    consolidate = consolidation.definition("build_consolidation_system_prompt")
    add("consolidation", consolidation, "build_consolidation_system_prompt",
        asset="SYSTEM_PROMPT", text=consolidate())
    add("consolidation", Source(engine, DEDUP), "_DEDUP_PROMPT", unescape=True)

    utilities = Source(engine, "prompt_utils.py", re=re)
    reflect = Source(
        engine,
        REFLECT,
        Any=Any,
        datetime=datetime,
        tzinfo=tzinfo,
        timezone=timezone,
        default_language_section=utilities.definition("default_language_section"),
        output_language_directive=utilities.definition("output_language_directive"),
        escape_for_prompt=utilities.definition("escape_for_prompt"),
        _current_datetime_section=lambda *_: "{current_datetime_section}",
    )
    think = Source(engine, "search/think_utils.py", DispositionTraits=SimpleNamespace)
    reflect.namespace.update(DispositionTraits=SimpleNamespace,
                             build_disposition_description=think.definition("build_disposition_description"))
    for name in REFLECT_CONSTANTS:
        add("reflect", reflect, name, unescape=name == "_FINAL_SYSTEM_PROMPT_BASE")
    for name, asset, args in [
        ("build_system_prompt_for_tools", "TOOLS_SYSTEM_PROMPT", ({},)),
        ("build_final_system_prompt", "FINAL_SYSTEM_PROMPT", ()),
    ]:
        add("reflect", reflect, name, asset=asset, text=reflect.definition(name)(*args))

    # Keep the dynamic reflect prompt fragments and function schemas tied to the
    # pinned reference. Factor the common reasoning and formatting text out of
    # the eight retrieval-ladder variants.
    system = reflect.definition("build_system_prompt_for_tools")
    routing = []
    for mask in range(8):
        options = dict(
            has_mental_models=bool(mask & 1),
            include_observations=bool(mask & 2),
            include_recall=bool(mask & 4),
            include_expand=False,
        )
        prompt = system({}, **options)
        ladder = prompt.split("## HIERARCHICAL RETRIEVAL STRATEGY\n", 1)[1]
        retrieval, workflow = ladder.split("## Workflow\n", 1)
        workflow = workflow.split("\n\n## Output Format:", 1)[0].splitlines()
        routing.append({"retrieval": retrieval, "steps": [line.split(". ", 1)[1] for line in workflow]})
    depth = {}
    for level in ("low", "mid", "high"):
        for next_level in (False, True):
            prompt = system({}, include_observations=False, include_recall=next_level,
                            include_expand=False, budget=level)
            # A recall-only ladder still counts as a next level in the reference.
            section = prompt.split("## RESEARCH DEPTH:", 1)[1].split("## Workflow", 1)[0]
            depth[f"{level}:{int(next_level)}"] = "## RESEARCH DEPTH:" + section
    output = {}
    for document in (False, True):
        rendered = system({}, answer_as_document=document)
        output[str(int(document))] = "## Output Format:" + rendered.split("## Output Format:", 1)[1].split("\n\n## Memory Bank:", 1)[0]
    schemas = Source(engine, "reflect/tools_schema.py", copy=copy,
                     NO_IDS_IN_TEXT_RULE=reflect.definition("NO_IDS_IN_TEXT_RULE"))
    get_tools = schemas.definition("get_reflect_tools")
    # All functions, and the variants that omit references to recall.
    tool_variants = {}
    functions = []
    function_indexes = {}
    for recall in (False, True):
        for document in (False, True):
            indexes = []
            for item in get_tools(include_recall=recall, answer_as_document=document):
                function = item["function"]
                # Preserve property order as well as the schema fields.
                fingerprint = json.dumps(function, ensure_ascii=False, separators=(",", ":"))
                if fingerprint not in function_indexes:
                    function_indexes[fingerprint] = len(functions)
                    functions.append(function)
                indexes.append(function_indexes[fingerprint])
            tool_variants[f"{int(recall)}:{int(document)}"] = indexes
    # Directive-aware done is generated with a single placeholder; the runtime
    # supplies the actual ordered rules without interpolating user text twice.
    directive_done = {
        f"{int(recall)}:{int(document)}": get_tools(
            directive_rules=["{directive_rules}"], include_recall=recall, answer_as_document=document
        )[-1]["function"]
        for recall in (False, True) for document in (False, True)
    }
    files[Path("prompts/reflect__pipeline.json")] = json.dumps(
        {"routing": routing, "depth": depth, "output": output, "functions": functions, "tools": tool_variants,
         "directive_done": directive_done}, ensure_ascii=False, indent=2
    ) + "\n"

    snapshots = []
    for mask, budget, expand, document, language, directives, mission in [
        (4, "low", False, False, None, [], None),
        (7, "mid", True, False, "French", [{"name": "Rule", "content": "Cite dated evidence."}], "Use {facts}."),
        (2, "high", False, True, None, [], "Write a page."),
        (1, "low", True, False, None, [{"name": "Rule", "content": "Be concise."}], None),
    ]:
        profile = {"name": "Bank", "disposition": {"skepticism": 4 if mission else 3, "literalism": 3, "empathy": 2 if mission else 3}}
        if mission:
            profile["mission"] = mission
        query = "What happened?"
        context = "Context {verbatim}."
        snapshots.append({
            "mask": mask, "budget": budget, "expand": expand, "document": document,
            "language": language, "directives": directives, "profile": profile,
            "query": query, "context": context,
            "system": system(profile, context, directives, bool(mask & 1), bool(mask & 2), budget,
                             document, language, include_recall=bool(mask & 4), include_expand=expand),
            "user": reflect.definition("build_agent_user_prompt")(query, language, mission),
            "done": reflect.definition("build_done_request_prompt")(query, 4096, language, as_document=document),
            "final_system": reflect.definition("build_final_system_prompt")(mission, language, directives),
            "functions": [item["function"] for item in get_tools(
                directive_rules=[f"**{rule['name']}**: {rule['content']}" for rule in directives],
                include_mental_models=bool(mask & 1), include_observations=bool(mask & 2),
                include_recall=bool(mask & 4), include_expand=expand,
                answer_as_document=document, llm_output_language=language,
            )],
        })
    files[Path("prompts/reflect__golden.json")] = json.dumps(snapshots, ensure_ascii=False, indent=2) + "\n"

    for name in REFRESH_CONSTANTS:
        add("mental_model_refresh", reflect, name)
    refresh_context = reflect.definition("build_mental_model_refresh_context")
    for mode in ("delta", "full"):
        add("mental_model_refresh", reflect, "build_mental_model_refresh_context",
            asset=f"{mode.upper()}_REFRESH_CONTEXT",
            text=refresh_context("{name}", delta=mode == "delta"))

    destination = Path("crates/hs-engine/src/prompts")
    for area, entries in modules.items():
        doc = f"//! Verbatim {area.replace('_', ' ')} prompt text."
        imports = ["use hs_core::prompt::PromptTemplate;"] if area in templated else []
        files[destination / f"{area}.rs"] = rustfmt("\n\n".join([doc, *imports, *entries]) + "\n")
    files[destination / "mod.rs"] = (
        "//! Prompt text from the reference server.\n\n"
        + "".join(f"pub mod {area};\n" for area in sorted(modules))
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "hindsight")
    parser.add_argument("--check", action="store_true", help="compare without writing")
    options = parser.parse_args()
    changed = []
    for path, text in render(options.reference).items():
        destination = ROOT / path
        content = text.encode("utf-8")
        if destination.is_file() and destination.read_bytes() == content:
            continue
        if options.check:
            changed.append(str(path))
        else:
            destination.write_bytes(content)
    if changed:
        parser.exit(1, "Prompt assets differ from the reference:\n" + "\n".join(changed) + "\n")


if __name__ == "__main__":
    main()
