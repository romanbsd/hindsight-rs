#!/usr/bin/env python3
"""Check deterministic fixtures without loading optional large local models."""

from pathlib import Path
import subprocess
import sys

DIRECTORY = Path(__file__).resolve().parent


def main():
    failures=[]
    for generator in (
        "timestamps", "tokens", "retain", "prompts", "schemas", "mcp_tools",
        "memory_defense", "scoring", "entity_scores", "webhook_sig", "lexical", "date_windows",
    ):
        print(f"Checking {generator}", flush=True)
        if subprocess.run([sys.executable,str(DIRECTORY/f"{generator}.py"),"--check"]).returncode:
            failures.append(generator)
    if failures:
        raise SystemExit("Golden check failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
