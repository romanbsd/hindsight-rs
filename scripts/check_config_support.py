#!/usr/bin/env python3
"""Check generated configuration support claims against native field consumers."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ROOT / "crates/hs-core/src/config/fields.rs"
DOCS = ROOT / "docs/configuration.md"
FIELD = re.compile(r'^\s+(\w+): [^\n]+? = .*?, "([A-Z0-9_]+)",', re.M)
SUPPORT = re.compile(
    r'^\| `HINDSIGHT_API_(\w+)` \| `(\w+)` \| .*? \| '
    r'(Supported|Compatibility only \(D-\d+\)|Deferred \(D-\d+\)) \|',
    re.M,
)


def main():
    fields = {name: key for name, key in FIELD.findall(FIELDS.read_text())}
    documented = {
        name: (key, support) for key, name, support in SUPPORT.findall(DOCS.read_text())
    }
    sources = "\n".join(
        file.read_text()
        for file in (ROOT / "crates").glob("*/src/**/*.rs")
        if file != FIELDS and file != FIELDS.with_name("docs.rs")
    )
    failures = []
    for name, key in sorted(fields.items()):
        row = documented.get(name)
        if row is None or row[0] != key:
            failures.append(f"{key}: missing generated support classification")
            continue
        # A lexical guard for the common typed-field consumer, supplemented by
        # config generation and behavioral tests for indirect/macro access.
        if row[1] == "Supported" and not re.search(r"\." + re.escape(name) + r"\b", sources):
            failures.append(f"{key}: no direct native consumer or documented deviation")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified support classifications for {len(fields)} configuration fields")


if __name__ == "__main__":
    main()
