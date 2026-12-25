#!/usr/bin/env python3
"""Audit Rust ignored tests and produce exact live-suite skip names."""

import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
IGNORE = re.compile(r'#\[\s*ignore\s*=\s*"([^"]+)"\s*\]', re.S)
FUNCTION = re.compile(r"\bfn\s+(\w+)\s*\(")
TIMING_REASON = re.compile(r"benchmark|measurement|comparison|release", re.I)
# These tests measure latency but also verify attachment correctness against the
# old implementation; they must continue to run in live coverage.
PAIRED_CONTRACTS = {
    "bounded_file_reads_match_single_reads",
    "http_attachment_hydration_matches_scan",
}
# The date corpus runs in the release build job. The local-model tests require
# supplied assets and run via their dedicated selector.
OTHER_GATES = {
    "pinned_python_query_analyzer_golden",
    "local_models_match_python_reference",
    "grouped_passes_keep_input_order_and_stop_when_abandoned",
}


def classify():
    timing: dict[str, str] = {}
    model: dict[str, str] = {}
    live: dict[str, str] = {}
    paired = set()
    for path in sorted((ROOT / "crates").rglob("*.rs")):
        source = path.read_text(encoding="utf-8")
        attributes = list(IGNORE.finditer(source))
        if source.count("#[ignore") != len(attributes):
            raise ValueError(f"Unrecognized ignored-test attribute in {path.relative_to(ROOT)}")
        for attribute in attributes:
            declaration = FUNCTION.search(source, attribute.end())
            if declaration is None or "#[ignore" in source[attribute.end():declaration.start()]:
                raise ValueError(f"Ignored test has no function in {path.relative_to(ROOT)}")
            reason = attribute.group(1)
            name = declaration.group(1)
            location = f"{path.relative_to(ROOT)}::{name} ({reason})"
            if name in PAIRED_CONTRACTS:
                paired.add(name)
                live[name] = location
            elif name in OTHER_GATES:
                model[name] = location
            elif "benchmark" in name:
                if not TIMING_REASON.search(reason):
                    raise ValueError(f"Timing-only classification requires an explicit reason: {location}")
                timing[name] = location
            elif TIMING_REASON.search(reason):
                raise ValueError(f"Unclassified timing or release test: {location}")
            else:
                live[name] = location
    if paired != PAIRED_CONTRACTS or set(model) != OTHER_GATES:
        raise ValueError("A required parity or separate-gate test changed names")
    skipped = set(timing) | set(model)
    # libtest treats --skip as a substring. Refuse any pattern that would also
    # suppress a contract regression, even if its function has a different name.
    for name, location in live.items():
        if any(skip in name for skip in skipped):
            raise ValueError(f"Live test would be skipped by a timing filter: {location}")
    return timing, model, live


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    try:
        timing, model, live = classify()
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    if args.report:
        print(f"{len(timing)} timing-only names, {len(model)} separate-gate names, {len(live)} live names")
        for section, rows in (("Timing only", timing), ("Separate gate", model), ("Live contracts", live)):
            print(section)
            for location in sorted(rows.values()):
                print(f"  {location}")
    else:
        print(" ".join(f"--skip {name}" for name in sorted(set(timing) | set(model))))


if __name__ == "__main__":
    main()
