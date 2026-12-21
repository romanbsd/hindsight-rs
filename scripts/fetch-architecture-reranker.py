#!/usr/bin/env python3
"""Fetch checksum-pinned model snapshots for architecture and real ONNX gates."""

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

REPOSITORY = "hindsight-ai/hs-rerank-1"
REVISION = "6bc7caf42bfcd5873ed76309cd0785cb1f550f51"
FILES = {
    "onnx/model.onnx": "c866580692c6bf274b11ca622db4329f4cbfd6f08f96af964badc31d748ef243",
    "tokenizer.json": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
    "config.json": "e251098b9dd6498b2086bb1c21934a755cb41459001b80ffc19b9a6d9c030747",
    "tokenizer_config.json": "57a9e0f1129870478cb711c8a0b3734f04a1b8467d54ffe71563c2a1c7cd4589",
}
MODELS = {
    "reranker": (REPOSITORY, REVISION, FILES),
    "e5": (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        {
            "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
            "onnx/model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
            "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
            "special_tokens_map.json": "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
            "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
            "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
        },
    ),
}


def valid(root, filename, expected):
    path = root / filename
    if not path.is_file():
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, default="reranker")
    args = parser.parse_args()
    output = args.output
    repository, revision, files = MODELS[args.model]
    missing = [name for name, expected in files.items() if not valid(output, name, expected)]
    if missing:
        snapshot_download(repo_id=repository, revision=revision, allow_patterns=missing, local_dir=output)
    for name, expected in files.items():
        if not valid(output, name, expected):
            raise SystemExit(f"Model checksum mismatch: {name}")
    print(output)


if __name__ == "__main__":
    main()
