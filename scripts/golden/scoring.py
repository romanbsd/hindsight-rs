#!/usr/bin/env python3
"""Capture Python combined scoring, RRF/interleave fusion and temporal coverage."""

import calendar
from dataclasses import fields, replace
from datetime import MAXYEAR, MINYEAR, UTC, datetime, timezone
import math
import runpy
from types import SimpleNamespace

from common import API, ENGINE, ROOT, check_mode, json_text, load_named, write_outputs

GOLDEN = ROOT / "crates/hs-engine/tests/golden/recall_scores.json"


def date(value):
    return datetime.fromisoformat(value) if value is not None else None


def combined_cases():
    config = load_named(API / "config.py", ["DEFAULT_RECENCY_ALPHA"], {})
    namespace = load_named(
        ENGINE / "search/reranking.py",
        [
            "UTC", "_RECENCY_ALPHA", "_TEMPORAL_ALPHA", "_PROOF_COUNT_ALPHA",
            "_RECENCY_DECAY_FUNCTION", "_RECENCY_DECAY_LINEAR_WINDOW_DAYS",
            "_RECENCY_DECAY_HALFLIFE_DAYS", "_CALENDAR_PERIOD_TOLERANCE_SECONDS",
            "compute_recency_decay", "_as_utc", "_spans_calendar_period",
            "_recency_for_unit", "apply_combined_scoring",
        ],
        dict(config, calendar=calendar, datetime=datetime, timezone=timezone, math=math),
    )
    compute = namespace["apply_combined_scoring"]
    now = "2026-06-15T12:00:00+00:00"
    units = [
        (None, None, None, None, None),
        ("2026-06-15T12:00:00+00:00", None, "2024-01-01T00:00:00+00:00", 1, 0.0),
        ("2027-01-01T00:00:00+00:00", None, None, 100, 1.0),
        ("2024-01-01T00:00:00+00:00", None, None, 0, 0.4),
        (None, None, "2026-03-17T12:00:00+00:00", 2, 0.6),
        (None, "2026-04-01T00:00:00+00:00", None, None, None),
        ("2026-06-01T00:00:00+00:00", "2026-06-30T23:59:59+00:00", None, 5, 0.7),
        ("2025-01-01T00:00:00+00:00", "2025-12-31T00:00:00+00:00", None, 500, 0.2),
        ("2026-06-01T00:00:00+00:00", "2026-06-05T00:00:00+00:00", None, 2, 0.75),
    ]
    rows = []
    for mode in ("linear", "exponential", "none"):
        for i, (start, end, mentioned, proof, temporal) in enumerate(units):
            base = (i+1) / 10
            unit = SimpleNamespace(occurred_start=date(start), occurred_end=date(end),
                                   mentioned_at=date(mentioned), proof_count=proof,
                                   temporal_proximity=temporal)
            result = SimpleNamespace(retrieval=unit, cross_encoder_score_normalized=base)
            compute([result], date(now), recency_alpha=0.2,
                    recency_decay_function=mode)
            rows.append(dict(now=now, mode=mode, start=start, end=end, mentioned=mentioned,
                             proof=proof, temporal=temporal, base=base,
                             recency=result.recency, combined=result.combined_score))
    return rows


def fusion_cases():
    namespace = runpy.run_path(str(ENGINE / "search/types.py"))
    namespace.update(fields=fields, replace=replace)
    load_named(ENGINE / "search/fusion.py", [
        "_merge_retrieval", "reciprocal_rank_fusion", "interleave_fusion",
    ], namespace)
    result_type = namespace["RetrievalResult"]
    pools = [
        [[], [], [], []],
        [[1, 2, 3], [2, 1], [4, 2], [5, 1, 3]],
        [[1, 2, 3], [], [4, 3, 2], [4, 1]],
        [[1], [1], [1], [1]],
        [[1, 2], [3, 4], [], []],
    ]
    rows = []
    for pool in pools:
        arms = [[result_type(id=str(identity), text=str(identity), fact_type="world")
                 for identity in arm] for arm in pool]
        for mode, function in (("rrf", "reciprocal_rank_fusion"), ("interleave", "interleave_fusion")):
            result = namespace[function](arms)
            rows.append(dict(mode=mode, arms=pool, order=[int(item.retrieval.id) for item in result],
                             scores=[item.rrf_score for item in result]))
    return rows


def coverage_cases():
    namespace = load_named(
        ENGINE / "stored_dates.py",
        ["is_placeholder_date", "finite_utc"],
        dict(datetime=datetime, UTC=UTC, MAXYEAR=MAXYEAR, MINYEAR=MINYEAR),
    )
    load_named(
        ENGINE / "memories/pg/recall.py",
        ["_coalesce_date", "_select_with_temporal_coverage"],
        namespace,
    )
    start = "2026-01-01T00:00:00+00:00"
    end = "2026-01-09T00:00:00+00:00"
    dates = [
        ("2026-01-01T00:00:00+00:00", None, None),
        ("2026-01-01T06:00:00+00:00", None, None),
        (None, "2026-01-03T00:00:00+00:00", None),
        ("2026-01-03T18:00:00+00:00", None, None),
        (None, None, "2026-01-08T00:00:00+00:00"),
        ("2026-01-09T00:00:00+00:00", None, None),
        (None, None, None),
    ]
    candidates = [dict(id=i+1, occurred_start=date(a), mentioned_at=date(b),
                       occurred_end=date(c), similarity=1-i*0.1)
                  for i,(a,b,c) in enumerate(dates)]
    rows = []
    for window_end in (end, start):
        for limit in (0, 1, 3, 6, 7, 9):
            selected = namespace["_select_with_temporal_coverage"](candidates, date(start), date(window_end), limit, 8)
            rows.append(dict(start=start, end=window_end, limit=limit, dates=dates,
                             order=[item["id"] for item in selected]))
    return rows


def main():
    check = check_mode(__doc__)
    write_outputs({GOLDEN: json_text(dict(combined=combined_cases(), fusion=fusion_cases(), coverage=coverage_cases()))},check)


if __name__ == "__main__":
    main()
