#!/usr/bin/env python3
"""Check the HTTP route registry against the pinned Python OpenAPI contract."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "docs/reference/openapi.json"
PENDING = ROOT / "tests/openapi-pending.txt"


def main() -> None:
    expected = json.loads(REFERENCE.read_text())
    actual = json.loads(Path(sys.argv[1]).read_text())
    pending = {
        line.split("#", 1)[0].strip()
        for line in PENDING.read_text().splitlines()
        if line.split("#", 1)[0].strip()
    }
    removed = set()
    for route, methods in list(expected["paths"].items()):
        for method, operation in list(methods.items()):
            operation_id = operation.get("operationId")
            if operation_id in pending:
                removed.add(operation_id)
                del methods[method]
        if not methods:
            del expected["paths"][route]
    if removed != pending:
        raise SystemExit(f"Invalid pending operation IDs: {sorted(pending - removed)}")
    # The registry uses canonical metadata, so require an exact structural match.
    if expected != actual:
        expected_routes = {(path, method) for path, methods in expected["paths"].items() for method in methods}
        actual_routes = {(path, method) for path, methods in actual["paths"].items() for method in methods}
        raise SystemExit(
            "OpenAPI mismatch\n"
            f"Missing: {sorted(expected_routes - actual_routes)}\n"
            f"Unexpected: {sorted(actual_routes - expected_routes)}\n"
            "Check operation metadata and schema shapes if the path sets agree."
        )
    print(f"OpenAPI matches {sum(map(len, actual['paths'].values()))} operations; {len(pending)} pending.")


if __name__ == "__main__":
    main()
