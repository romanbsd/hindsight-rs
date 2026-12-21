#!/usr/bin/env python3
"""Replay the legacy query corpus through the pinned Python text2date parser."""

import argparse
import json
from datetime import datetime, time
from importlib.metadata import version
from pathlib import Path

from text2date import Parser

from common import write_outputs

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "hindsight/hindsight-api-slim/tests/data/query_analyzer_golden.json"


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, default=ROOT / "crates/hs-models/tests/golden/date_windows.json")
    args.add_argument("--check", action="store_true")
    settings = args.parse_args()
    if version("text2date") != "0.1.3" or version("tzdata") != "2025.2":
        raise SystemExit("Install the reference text2date 0.1.3 and tzdata 2025.2")
    parser = Parser()
    pairs = {}
    for case in json.loads(CORPUS.read_text()):
        anchor, query = case.split("\x1f", 1)
        ranges = parser.parse(query, datetime.fromisoformat(anchor), min_confidence=0.5)
        first = ranges[0] if ranges else None
        pairs[case] = (
            [datetime.combine(first.start, time.min).isoformat(),
             datetime.combine(first.end, time.max).isoformat()]
            if first and first.start and first.end else None
        )
    write_outputs({settings.output:json.dumps(pairs, ensure_ascii=False, sort_keys=True)+"\n"},settings.check)
    print(f"Checked {len(pairs)} text2date windows" if settings.check else f"Wrote {len(pairs)} text2date windows")


if __name__ == "__main__":
    main()
