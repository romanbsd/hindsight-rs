#!/usr/bin/env python3
"""Run a checked partition of the pinned upstream blackbox suite."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from check_deviations import LEDGER as DEVIATIONS, registered

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "hindsight"
SELECTION = ROOT / "tests/systest-enabled.txt"
EXCLUSIONS = ROOT / "tests/systest-excluded.tsv"
PYTHON_VERSION = (REFERENCE / ".python-version").read_text().strip()


@dataclass(frozen=True)
class Exclusion:
    node: str
    category: str
    deviations: tuple[str, ...]
    reason: str


def selectors(path: Path) -> list[str]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            entries.append(entry)
    if not entries or len(entries) != len(set(entries)):
        raise ValueError(f"{path} must contain unique, nonempty selectors")
    return entries


def exclusions(path: Path, deviations: Path) -> list[Exclusion]:
    known = registered(deviations)
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t", 3)
        if len(fields) != 4:
            raise ValueError(f"Invalid exclusion row in {path}: {line!r}")
        node, category, refs, reason = fields
        references = tuple(ref.strip() for ref in refs.split(","))
        if category not in {"deviation", "optional-model"} or not reason.strip():
            raise ValueError(f"Missing or invalid exclusion category/reason for {node}")
        if not references or set(references) - known.keys():
            raise ValueError(f"Unknown deviation for {node}: {refs}")
        if any(known[reference] for reference in references):
            raise ValueError(f"Withdrawn deviation cannot exclude {node}: {refs}")
        entries.append(Exclusion(node, category, references, reason))
    if len(entries) != len({entry.node for entry in entries}):
        raise ValueError(f"Duplicate excluded node in {path}")
    return entries


def validate_partition(
    collected: list[str], enabled: list[str], excluded: list[Exclusion]
) -> dict[str, list[str]]:
    """Resolve file or function selectors against exact pytest node IDs."""
    nodes = set(collected)
    if not nodes or len(nodes) != len(collected):
        raise ValueError("Collected pytest node IDs must be unique and nonempty")
    selected: set[str] = set()
    expanded: dict[str, list[str]] = {}
    for selector in enabled:
        matches = [
            node
            for node in collected
            if node == selector
            or node.startswith(selector + "::")
            or node.startswith(selector + "[")
        ]
        if not matches:
            raise ValueError(f"Enabled selector is not collected: {selector}")
        overlap = selected.intersection(matches)
        if overlap:
            raise ValueError(f"Overlapping enabled selectors: {sorted(overlap)}")
        expanded[selector] = matches
        selected.update(matches)
    excluded_nodes = {entry.node for entry in excluded}
    if unknown := excluded_nodes - nodes:
        raise ValueError(f"Excluded nodes are not collected: {sorted(unknown)}")
    if overlap := excluded_nodes & selected:
        raise ValueError(f"Enabled and excluded nodes overlap: {sorted(overlap)}")
    if missing := nodes - selected - excluded_nodes:
        raise ValueError(f"Collected nodes without a decision: {sorted(missing)}")
    return expanded


def shard_plan(expanded: dict[str, list[str]], count: int) -> list[list[str]]:
    """Assign whole story files to stable, roughly balanced serial shards."""
    by_file: dict[str, list[str]] = defaultdict(list)
    for selector in expanded:
        by_file[selector.split("::", 1)[0]].append(selector)
    workloads = sorted(
        by_file.values(),
        key=lambda group: (-sum(len(expanded[s]) for s in group), group[0]),
    )
    plans: list[list[str]] = [[] for _ in range(count)]
    sizes = [0] * count
    for group in workloads:
        index = min(range(count), key=lambda i: (sizes[i], i))
        plans[index].extend(group)
        sizes[index] += sum(len(expanded[s]) for s in group)
    return [sorted(plan) for plan in plans]


def prepare_suite(root: Path) -> Path:
    suite = root / "hindsight-system-tests"
    shutil.copytree(
        REFERENCE / suite.name,
        suite,
        ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache"),
    )
    for name in ("hindsight-api-slim", "hindsight-clients", ".python-version"):
        (root / name).symlink_to(REFERENCE / name)
    patch = ROOT / "tests/systest.patch"
    subprocess.run(["git", "apply", "--check", str(patch)], cwd=root, check=True)
    subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
    return suite


def collect(suite: Path, env: dict[str, str]) -> list[str]:
    result = subprocess.run(
        ["uv", "run", "--frozen", "--python", PYTHON_VERSION, "pytest", "--collect-only", "-q", "-o", "addopts=", "-o", "log_cli=false"],
        cwd=suite,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
    )
    if result.returncode:
        raise RuntimeError(f"Upstream pytest collection failed ({result.returncode})\n{result.stdout}")
    return [line for line in result.stdout.splitlines() if line.startswith("tests/") and "::" in line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", type=Path, default=ROOT / "target/release")
    parser.add_argument("--inventory-only", action="store_true")
    model_selection = parser.add_mutually_exclusive_group()
    model_selection.add_argument("--include-optional-models", action="store_true")
    model_selection.add_argument("--optional-models-only", action="store_true")
    parser.add_argument("--shard", default="1/1", metavar="INDEX/COUNT")
    parser.add_argument("--report-dir", type=Path, help="preserve JUnit and server fixture logs in a new subdirectory")
    args = parser.parse_args()
    try:
        index, count = (int(part) for part in args.shard.split("/"))
        if not 1 <= index <= count:
            raise ValueError
    except ValueError:
        parser.error("--shard must be INDEX/COUNT with 1 <= INDEX <= COUNT")

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if not args.inventory_only:
        if not env.get("HINDSIGHT_SYSTEST_DATABASE_URL", "").startswith(("postgresql://", "postgres://")):
            parser.error("Set HINDSIGHT_SYSTEST_DATABASE_URL to a disposable PostgreSQL 18 database")
        binary_dir = args.binary_dir.resolve()
        for name in ("hindsight-api", "hindsight-worker", "hindsight-admin"):
            if not os.access(binary_dir / name, os.X_OK):
                parser.error(f"Missing executable {binary_dir / name}; build release binaries first")
        env["HINDSIGHT_SYSTEST_SERVER_CMD"] = str(binary_dir)
    if not args.inventory_only and (args.include_optional_models or args.optional_models_only):
        for name in ("HINDSIGHT_TEST_ONNX_MODEL_DIR", "HINDSIGHT_TEST_ONNX_RERANKER_MODEL_DIR"):
            root = env.get(name)
            if not root or not (Path(root) / "onnx/model.onnx").is_file():
                parser.error(f"{name} must name the supplied ONNX model directory")

    try:
        enabled = selectors(SELECTION)
        excluded = exclusions(EXCLUSIONS, DEVIATIONS)
        with tempfile.TemporaryDirectory(prefix="hindsight-rust-systest-") as temporary:
            suite = prepare_suite(Path(temporary))
            collected = collect(suite, env)
            expanded = validate_partition(collected, enabled, excluded)
            optional = [entry.node for entry in excluded if entry.category == "optional-model"]
            print(
                f"Collected {len(collected)}: enabled {sum(map(len, expanded.values()))}, "
                f"deviation exclusions {len(excluded) - len(optional)}, "
                f"optional real-model cases {len(optional)}",
                flush=True,
            )
            if args.optional_models_only:
                expanded = {node: [node] for node in optional}
            elif args.include_optional_models:
                expanded.update({node: [node] for node in optional})
            plans = shard_plan(expanded, count)
            plan = plans[index - 1]
            if not plan:
                raise ValueError(f"Shard {args.shard} has no selected tests")
            print(
                f"Shard {args.shard}: {sum(len(expanded[s]) for s in plan)} tests",
                flush=True,
            )
            if args.inventory_only:
                return 0
            report_args = []
            if args.report_dir:
                args.report_dir.mkdir(parents=True, exist_ok=True)
                report = Path(tempfile.mkdtemp(prefix="systest-", dir=args.report_dir.resolve()))
                # pytest removes its base temp directory at startup. Only hand it
                # a fresh child path allocated for this run.
                report_args = ["--basetemp", str(report / "server-fixtures"),
                               "--junitxml", str(report / "results.xml")]
                print(f"Reports: {report}", flush=True)
            return subprocess.run(
                ["uv", "run", "--frozen", "--python", PYTHON_VERSION, "pytest",
                 *report_args, *plan], cwd=suite, env=env
            ).returncode
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
