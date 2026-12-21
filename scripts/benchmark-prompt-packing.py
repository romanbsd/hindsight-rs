#!/usr/bin/env python3
"""Compare independent reference extraction turns with a packed same-schema variant."""

import copy
import datetime
import json
import os
from pathlib import Path
import time
import urllib.request

from hindsight_api.config import HindsightConfig
from hindsight_api.engine.retain.fact_extraction import (
    _build_extraction_prompt_and_schema,
    _build_user_message,
)
from hindsight_api.engine.token_encoding import count_tokens

MODEL = os.environ.get("HINDSIGHT_ARCH_OLLAMA_MODEL", "qwen4:35b-a3b-dflash2-nvfp4")
ITEMS = [
    ("Alice joined Acme and moved to Berlin in May 2025.", "Personal update", "2025-05-31"),
    ("Bob moved to Lisbon in June 2025 after accepting a teaching job.", "Colleague update", "2025-06-30"),
    ("Alice practices cello every Tuesday and is building a Rust command-line tool.", "Project notes", "2025-07-01"),
]


def call(system, user, schema):
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "format": schema,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1600},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat", json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=240) as reply:
        data = json.load(reply)
    return {
        "seconds": time.perf_counter() - start,
        "input_tokens": count_tokens(system + "\n" + user + "\n" + json.dumps(schema, ensure_ascii=False)),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
        "output": json.loads(data["message"]["content"]),
    }


def main():
    prompt = _build_extraction_prompt_and_schema(HindsightConfig.from_env())
    schema = prompt.response_schema.model_json_schema()
    users = [
        _build_user_message(text, 0, 1, datetime.datetime.fromisoformat(day).replace(tzinfo=datetime.timezone.utc), context)
        for text, context, day in ITEMS
    ]
    individual = []
    for i, user in enumerate(users):
        row = call(prompt.system_prompt, user, schema)
        individual.append(row)
        print("individual", i, json.dumps(row, ensure_ascii=False), flush=True)
    packed_schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array", "minItems": len(users), "maxItems": len(users),
                "items": {
                    "type": "object",
                    "properties": {
                        "item_index": {"type": "integer", "minimum": 0, "maximum": len(users) - 1},
                        "facts": copy.deepcopy(schema["properties"]["facts"]),
                    },
                    "required": ["item_index", "facts"],
                },
            },
        },
        "required": ["items"],
    }
    if "$defs" in schema:
        packed_schema["$defs"] = schema["$defs"]
    packed_system = (
        prompt.system_prompt + "\nProcess each numbered item independently. Return one item in items "
        "for each index, with that item’s facts only. Do not connect facts across items."
    )
    packed_user = "\n\n".join(f"ITEM {i}\n{user}\nEND ITEM {i}" for i, user in enumerate(users))
    packed = call(packed_system, packed_user, packed_schema)
    print("packed", json.dumps(packed, ensure_ascii=False), flush=True)
    results = {"model": MODEL, "items": ITEMS, "individual": individual, "packed": packed}
    path = Path(os.environ.get("HINDSIGHT_ARCH_PACK_OUTPUT", "/tmp/doc18-prompt-packing.json"))
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("individual_tokens", sum(row["input_tokens"] for row in individual),
          "packed_tokens", packed["input_tokens"],
          "individual_seconds", sum(row["seconds"] for row in individual),
          "packed_seconds", packed["seconds"], flush=True)


if __name__ == "__main__":
    main()
