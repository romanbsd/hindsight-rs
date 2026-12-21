#!/usr/bin/env python3
"""Check the deviation register and the references in specifications and Rust code."""

from collections.abc import Iterable
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/19-deviations.md"
ROW = re.compile(r"^\|[ \t]*(D-\d+)[ \t]*\|.*\|[ \t]*$", re.M)
REFERENCE = re.compile(r"\bD-\d+\b")


def registered(path: Path) -> dict[str, bool]:
    """Return each registered ID and whether its row is withdrawn."""
    rows = {}
    for match in ROW.finditer(path.read_text(encoding="utf-8")):
        identifier = match.group(1)
        if not re.fullmatch(r"D-\d{3}", identifier):
            raise ValueError(f"Invalid deviation ID: {identifier}")
        if identifier in rows:
            raise ValueError(f"Duplicate deviation ID: {identifier}")
        rows[identifier] = match.group(0).rstrip().rstrip("|").rsplit("|", 1)[-1].strip() == "withdrawn"
    if not rows:
        raise ValueError(f"No deviation rows found in {path}")
    return rows


def check_references(rows: dict[str, bool], paths: Iterable[Path]) -> None:
    seen = set()
    unknown = []
    for path in paths:
        for identifier in sorted(set(REFERENCE.findall(path.read_text(encoding="utf-8")))):
            if identifier not in rows:
                unknown.append(f"{path}: {identifier}")
            seen.add(identifier)
    if unknown:
        raise ValueError("Unknown deviation references:\n" + "\n".join(unknown))
    missing = sorted(identifier for identifier, withdrawn in rows.items() if not withdrawn and identifier not in seen)
    if missing:
        raise ValueError("Deviation IDs without a specification, code or test citation: " + ", ".join(missing))


def main():
    paths = sorted([
        *(p for p in (ROOT / "docs").glob("*.md") if p != LEDGER),
        *(ROOT / "crates").rglob("*.rs"),
        *(ROOT / "tests").glob("*.tsv"),
    ])
    try:
        rows = registered(LEDGER)
        check_references(rows, paths)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f"Verified {len(rows)} unique deviation rows and their citations")


if __name__ == "__main__":
    main()
