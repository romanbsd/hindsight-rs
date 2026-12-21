#!/usr/bin/env python3
"""Capture reference LLM response schemas and response-schema tool names."""

import copy
from dataclasses import dataclass
from enum import StrEnum
import logging
from types import ModuleType
import sys
from typing import Annotated, Any, Callable, Literal, Union

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from common import ENGINE, ROOT, check_mode, json_text, load_named, write_outputs

GOLDEN = ROOT / "crates/hs-engine/tests/golden/response_schemas.json"


def capture_pydantic():
    module = ModuleType("hindsight_response_schema_reference")
    sys.modules[module.__name__] = module
    namespace = module.__dict__
    namespace.update(
        Annotated=Annotated, Any=Any, Callable=Callable, Literal=Literal, Union=Union,
        AliasChoices=AliasChoices, BaseModel=BaseModel, ConfigDict=ConfigDict, Field=Field, TypeAdapter=TypeAdapter,
        ValidationError=ValidationError, field_validator=field_validator,
        logger=logging.getLogger(module.__name__),
    )
    load_named(ENGINE / "consolidation/consolidator.py", [
        "_DedupDecision", "_advertise_required", "_CreateAction", "_UpdateAction",
        "_DeleteAction", "_SkipAction", "_ConsolidationBatchResponse", "_validate_items",
        "_ObservationChange", "_UnrelatedChange", "_RepeatChange", "_RewriteChange",
        "_FactDecision", "_FactBatchResponse", "_build_fact_response_model",
    ], namespace)
    load_named(ENGINE / "reflect/structured_doc.py", [
        "Block", "Section", "StructuredDocument", "CanonicalDocument",
    ], namespace)
    load_named(ENGINE / "reflect/models.py", [
        "ObservationSection", "ReflectAction", "ReflectActionBatch", "LengthRewrite",
        "AbstainAnswer", "SettledAbstainAnswer",
    ], namespace)
    load_named(ENGINE / "reflect/delta_ops.py", [
        "_OpBase", "SectionId", "BlockId", "AppendBlockOp", "InsertBlockOp",
        "ReplaceBlockOp", "RemoveBlockOp", "AddSectionOp", "RemoveSectionOp",
        "ReplaceSectionBlocksOp", "RenameSectionOp", "Operation", "DeltaOperationList",
    ], namespace)
    models = {
        "consolidation_facts": namespace["_FactBatchResponse"],
        "consolidation_facts_constrained": namespace["_build_fact_response_model"](["F1", "F2"]),
        "consolidation_facts_strict": namespace["_build_fact_response_model"](["F1", "F2"], strict_schema=True),
        "consolidation_dedup": namespace["_DedupDecision"],
        "consolidation_actions": namespace["_ConsolidationBatchResponse"],
        "structured_document": namespace["StructuredDocument"],
        "canonical_document": namespace["CanonicalDocument"],
        "reflect_action_batch": namespace["ReflectActionBatch"],
        "reflect_length_rewrite": namespace["LengthRewrite"],
        "reflect_abstain": namespace["AbstainAnswer"],
        "reflect_settled_abstain": namespace["SettledAbstainAnswer"],
        "delta_operations": namespace["DeltaOperationList"],
    }
    return {name:dict(name=model.__name__, schema=model.model_json_schema())
            for name,model in models.items()}


def reflect_tools():
    namespace = load_named(ENGINE / "reflect/prompts.py", ["NO_IDS_IN_TEXT_RULE"], {})
    namespace["copy"] = copy
    load_named(ENGINE / "reflect/tools_schema.py", [
        "TOOL_SEARCH_MENTAL_MODELS", "TOOL_SEARCH_OBSERVATIONS", "TOOL_RECALL",
        "TOOL_READ_MENTAL_MODELS", "TOOL_EXPAND", "_DONE_ANSWER_DEFAULT_LANGUAGE",
        "_DONE_SUFFICIENCY_GATE", "_DONE_ANSWER_FOUND_PROPERTY", "TOOL_DONE_ANSWER",
        "_DONE_MARKDOWN_PROPERTY", "_done_tool_for_markdown_document",
        "_done_tool_for_output_language", "_build_done_tool_with_directives",
        "_READY_SUFFICIENCY_GATE", "_TEXT_ASSUMING_RECALL", "_without_recall",
        "TOOL_ANSWER_READY", "get_reflect_tools",
    ], namespace)
    namespace.update(dataclass=dataclass, StrEnum=StrEnum, Any=Any)
    load_named(ENGINE / "llm_interface.py", ["LLMToolChoiceMode", "LLMToolChoice"],namespace)
    load_named(ENGINE / "providers/tools_via_schema.py", [
        "_function", "_closed", "_TRAILING_ARGUMENTS", "_arguments_schema", "ResponseSchema",
        "response_schema", "forced_tool",
    ], namespace)
    tools = namespace["get_reflect_tools"]()
    choices = namespace["LLMToolChoice"]
    schema = namespace["response_schema"]
    free = schema(tools, choices(mode=namespace['LLMToolChoiceMode'].REQUIRED))
    named = [schema(tools, choices.named(tool["function"]["name"])) for tool in tools]
    return {"free":{"name":free.name,"schema":free.schema},
            "named":{entry.name:{"name":entry.name,"schema":entry.schema} for entry in named}}


def main():
    check = check_mode(__doc__)
    write_outputs({GOLDEN:json_text({"models":capture_pydantic(),"reflect_tools":reflect_tools()})},check)


if __name__ == "__main__":
    main()
