#!/usr/bin/env python3
"""Generate scores for the shared 50-pair corpus with the pinned reference ONNX code."""

import argparse
import asyncio
import importlib.metadata
from pathlib import Path

from common import ROOT, json_text, load_named
from hindsight_api.engine.cross_encoder import OnnxCrossEncoder

MODEL_ID = "hindsight-ai/hs-rerank-1"
REVISION = "6bc7caf42bfcd5873ed76309cd0785cb1f550f51"


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "crates/hs-engine/tests/golden/architecture_rerank.json")
    args = parser.parse_args()
    corpus = load_named(Path(__file__).with_name("model_providers.py"), ("TOPICS",), {})
    texts = [f"{topic} — {detail}" for topic, details in corpus["TOPICS"] for detail in details]
    query = "Which Kyoto sites are known for temples and gardens?"
    model = OnnxCrossEncoder(model_id=MODEL_ID, model_path=str(args.model / "onnx/model.onnx"),
                              tokenizer_name_or_path=str(args.model), batch_size=32, threads=2)
    await model.initialize()
    scores = await model.predict([(query, text) for text in texts])
    value = {
        "model": MODEL_ID, "revision": REVISION,
        "onnxruntime": importlib.metadata.version("onnxruntime"),
        "transformers": importlib.metadata.version("transformers"),
        "query": query, "texts": texts, "scores": scores,
    }
    args.output.write_text(json_text(value), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
