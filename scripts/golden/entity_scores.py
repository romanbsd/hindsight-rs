#!/usr/bin/env python3
"""Compute reference entity name similarities and weighted candidate scores."""

import ast
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import runpy

from common import ENGINE, ROOT, check_mode, json_text, write_outputs

GOLDEN = ROOT / "crates/hs-engine/tests/golden/entity_scores.json"


def scoring_block():
    source = ENGINE / "memories/pg/entity_resolver.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    matches = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "name_trigram_similarity >= _IDENTICAL_TRIGRAMS"
    ]
    if len(matches) != 1:
        raise RuntimeError("Reference entity scoring block changed")
    return compile(ast.Module(body=matches, type_ignores=[]), str(source), "exec")


def main():
    check = check_mode(__doc__)
    trigram = runpy.run_path(str(ENGINE / "trigram.py"))["trigram_similarity"]
    score = scoring_block()
    now = "2026-06-01T12:00:00+00:00"
    cases = [
        ("Acme Corporation", "Acme Corpration", [0.8, 1.0], 0.0),
        ("Alice", "Alicia", [1.0], 2.0),
        ("Wren 🎵", "Wren", [0.5], 2.0),
        ("GPT-4", "GPT 4", [], 8.0),
        ("café", "cafe", [0.4, 0.2, 0.0], 6.0),
        ("東京", "東京都", [0.6], None),
        ("Алёна", "Алена", [1.0, 0.0], 7.0),
        ("Professor Ada Lovelace", "Prof Ada Lovelace", [0.8], 0.0),
        ("Alice", "ALICE", [], None),
        ("", "", [], None),
        ("a" * 230 + "xyz", "a" * 230 + "xy", [0.2], 1.0),
    ]
    rows = []
    for left, right, common, days in cases:
        left, right = left.lower(), right.lower()
        similarity = trigram(left, right)
        ratio = SequenceMatcher(None,left,right).ratio()
        last_seen = datetime.fromisoformat(now)
        event_date = last_seen + timedelta(days=days) if days is not None else None
        weights = {str(i):value for i,value in enumerate(common)}
        namespace = dict(name_trigram_similarity=similarity, _IDENTICAL_TRIGRAMS=1.0,
                         SequenceMatcher=SequenceMatcher, entity_text_lower=left, canonical_lower=right,
                         nearby_entity_set=set(weights), cooccurrence_map={"target":set(weights)},
                         candidate_id="target", nearby_weights=weights, last_seen=last_seen,
                         entity_event_date=event_date, UTC=timezone.utc)
        exec(score,namespace)
        rows.append(dict(left=left,right=right,trigram=similarity,ratio=ratio,
                         overlap=sum(common)/len(common) if common else 0.0,
                         last_seen=now,event_date=event_date.isoformat() if event_date else None,
                         final=round(namespace["score"],6)))
    write_outputs({GOLDEN:json_text(rows)},check)


if __name__ == "__main__":
    main()
