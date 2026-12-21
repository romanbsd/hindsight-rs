#!/usr/bin/env python3
"""Generate the retain wire schemas and chunk fixtures from the pinned Python source.

Run with the reference project's Python environment. This loads the targeted
definitions without importing the server or opening any network connections.
"""

import ast
import dataclasses
import json
from pathlib import Path
import re
import string
import types
from typing import Any, Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from common import check_mode, write_outputs

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "hindsight/hindsight-api-slim/hindsight_api/engine"
ENGINE = ROOT / "crates/hs-engine"
REFERENCE = PYTHON / "retain/fact_extraction.py"


def load_definitions():
    source = ast.parse(REFERENCE.read_text())
    extraction_schemas = {
        "FactCausalRelation", "ExtractedFact", "ExtractedFactVerbose", "ExtractedFactNoCausal",
        "VerbatimExtractedFact", "FactExtractionResponse", "FactExtractionResponseVerbose",
        "FactExtractionResponseNoCausal", "VerbatimFactExtractionResponse", "_coerce_entity_strings",
    }
    nodes = [
        node for node in source.body
        if getattr(node, "name", None) in extraction_schemas or 575 <= node.lineno <= 1174
    ]
    namespace = dict(globals(), dataclass=dataclasses.dataclass)
    namespace["attachment_content"] = types.SimpleNamespace(
        PLACEHOLDER_RE=re.compile(r"⟦hs-att:[0-9a-f]{12}⟧"),
        contains_attachment=lambda text: bool(re.search(r"⟦hs-att:[0-9a-f]{12}⟧", text)),
    )
    wrapper = ast.parse((PYTHON / "llm_wrapper.py").read_text())
    for node in wrapper.body:
        if getattr(node, "name", None) == "sanitize_value":
            nodes.insert(0, node)
    namespace["_UNSAFE_TEXT_RE"] = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f\ud800-\udfff]")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), REFERENCE, "exec"), namespace)
    return namespace


def corpus():
    image = "⟦hs-att:123456789abc⟧"
    for limit in [1, 17, 32, 53, 76, 104, 180, 300]:
        for text in [
            "",
            "  Alpha. Beta! Gamma?  Delta, epsilon; zeta.\nNew paragraph.\n\nEnd  ",
            "界🙂漢字を含む文章です。" * 12,
            "pre\r\n\r\n" + "abcd" * 84,
            "\n".join(f"# {word}\n\n- Useful summary.\n- Details." for word in ["First", "Second", "Third"]),
            json.dumps([dict(role="user", content="Can you refresh my memory? " * 6), dict(role="assistant", content="Yes!")], ensure_ascii=False),
            json.dumps([{"text": "有用 🚀 " * 17}, {"text": "A \\\"quoted\\\" string."}], ensure_ascii=False),
            "\r\n\r\n".join(json.dumps({"text": str(i) * (i * 3 + 2), "other": "yes"}) for i in range(6)),
            json.dumps({"text": "\"\n\\ " * 25}),
            json.dumps({"list": [{"id": item, "text": "long text " * item} for item in range(5)]}),
            json.dumps({"identifier": "m" * 40, "text": "long prose " * 10}),
            image + " Here's the description before. " + image + " More text. " * 8,
            "The following images show the settings. " + image * 4,
        ]:
            yield text, limit, limit * 2, 2
    for offset in range(12):
        yield string.ascii_letters[offset:] * 9, 12 + offset, 12 + offset, 2


def main():
    check = check_mode(__doc__)
    namespace = load_definitions()
    schemas = {
        mode: namespace[name].model_json_schema()
        for mode, name in [
            ("concise", "FactExtractionResponse"),
            ("verbose", "FactExtractionResponseVerbose"),
            ("no_causal", "FactExtractionResponseNoCausal"),
            ("verbatim", "VerbatimFactExtractionResponse"),
        ]
    }
    data = [
        [text, limit, structured, images, namespace["chunk_text"](
            text, limit, structured, max_attachments_per_chunk=images
        )]
        for text, limit, structured, images in corpus()
    ]
    golden = ENGINE / "tests/golden"
    write_outputs({
        ENGINE / "src/retain/schemas.json": json.dumps(schemas, ensure_ascii=False, indent=2) + "\n",
        golden / "chunks.json": "\n".join([
            "[", ",\n".join(json.dumps(row, ensure_ascii=False) for row in data), "]", ""
        ]),
    },check)


if __name__ == "__main__":
    main()
