"""Generate retain timestamp fixtures using the reference Python version."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "crates/hs-core/tests/golden/timestamps.json"
BANK_ZONE = ZoneInfo("America/New_York")
INPUTS = (
    "2026-12-16T08.5Z",
    "2026-12-16T08:30.5Z",
    "2026-12-16T0830,1234567Z",
    "2026-12-16T08:30,99",
    "2026-12-16T08:30:40+00:00:00.5",
    "2026-12-16T08:30:40-00:00:00.5",
    "2026-12-16T08:30:40+00:00:01.5",
    "2026-12-16T08:30:40+01:30.5",
    "2026-12-16T08:30:40+00:60",
    "2026-12-16T08:30:40+00:00:60",
    "2026-12-16T08:30:40+23:60",
    "2026-12-16T08:30:60",
    "2026-12-16T08:30,",
    "2026-12-16T8Z",
    "2026-12-16T8:30Z",
)


def reference_timestamp(text):
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=BANK_ZONE)
    return value.astimezone(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    version = (ROOT / "hindsight/.python-version").read_text().strip()
    if sys.version_info[:2] != tuple(map(int, version.split("."))):
        parser.error(f"Run this script with the pinned Python {version}")

    cases = [{"input": text, "utc": reference_timestamp(text)} for text in INPUTS]
    content = json.dumps(cases, indent=2) + "\n"
    if args.check:
        if FIXTURE.read_text() != content:
            parser.error(f"{FIXTURE} differs from the reference")
    else:
        FIXTURE.write_text(content)


if __name__ == "__main__":
    main()
