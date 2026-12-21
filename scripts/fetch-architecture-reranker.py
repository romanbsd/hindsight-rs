#!/usr/bin/env python3
"""Fetch the pinned public reranker snapshot for the manual architecture gate."""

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


def valid(root, filename, expected):
    path = root / filename
    if not path.is_file():
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    missing = [name for name, expected in FILES.items() if not valid(output, name, expected)]
    if missing:
        snapshot_download(repo_id=REPOSITORY, revision=REVISION, allow_patterns=missing, local_dir=output)
    for name, expected in FILES.items():
        if not valid(output, name, expected):
            raise SystemExit(f"Reranker checksum mismatch: {name}")
    print(output)


if __name__ == "__main__":
    main()
