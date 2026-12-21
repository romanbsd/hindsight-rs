#!/usr/bin/env python3
"""Capture the deterministic lexical embedder used by the pinned system tests."""

import runpy

from common import ROOT, check_mode, json_text, write_outputs

REFERENCE = ROOT / "hindsight/hindsight-system-tests/hindsight_system_tests/lexical.py"
GOLDEN = ROOT / "crates/hs-engine/tests/golden/lexical_embeddings.json"


def main():
    check = check_mode(__doc__)
    embed = runpy.run_path(str(REFERENCE))["lexical_embedding"]
    samples = [
        "", "?! 🙂", "Alice moved to Berlin", "alice ALICE berlin",
        "Sao Paulo 2026 Café naïve", "東京の庭園 神社", "北京的图书馆",
        "서울의 시장 박물관", "δοκιμή עברית — 123", "İstanbul Aß ٣",
    ]
    write_outputs({GOLDEN: json_text([{"text": text, "embedding": embed(text)} for text in samples])},check)


if __name__ == "__main__":
    main()
