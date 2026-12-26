"""Pick production traces into the erp-regressions dataset (MLflow blueprint WP8, §19).

Lists recent traces that ran a fallback (``tags.degraded != 'none'``) or got a
thumbs-down (``user_rating`` assessment false). A human chooses: nothing is
added unless trace ids are passed with ``--add``. The source trace id is kept.

    python backend/scripts/curate_regressions.py --days 7
    python backend/scripts/curate_regressions.py --add tr-abc tr-def \
        --expected-intent kg_query --expect answer

The human also writes the label: ``--expected-intent`` and ``--expect`` apply
to every trace in one ``--add`` call (group traces by label). Without them the
WP8 scorers cannot judge the case (review 2026-11-26, F5).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

REGRESSIONS = "erp-regressions"


def _down_voted(trace: Any) -> bool:
    return any(
        a.name == "user_rating"
        and getattr(a, "feedback", None) is not None
        and a.feedback.value is False
        for a in trace.info.assessments or []
    )


def candidates(days: int) -> list[Any]:
    import mlflow

    since = int((time.time() - days * 86400) * 1000)
    traces = mlflow.search_traces(
        filter_string=f"trace.timestamp_ms > {since}", return_type="list", include_spans=False
    )
    return [
        t for t in traces if (t.info.tags or {}).get("degraded", "none") != "none" or _down_voted(t)
    ]


def record_for(trace: Any, *, expected_intent: str, expect: str) -> dict[str, Any]:
    """A dataset record the WP8 scorers can judge, labelled by a human."""
    from app.api.schemas import VALID_INTENTS
    from app.evals.reliability import EXPECTATIONS

    if expected_intent not in VALID_INTENTS:
        raise ValueError(f"unknown intent {expected_intent!r}; one of {sorted(VALID_INTENTS)}")
    if expect not in EXPECTATIONS:
        raise ValueError(f"expect must be one of {sorted(EXPECTATIONS)}")
    tags = trace.info.tags or {}
    query = trace.info.request_preview or ""
    try:
        import json

        query = json.loads(trace.info.request_preview).get("query", query)
    except Exception:  # noqa: S110 - preview is not always JSON
        pass
    return {
        "inputs": {"query": query},
        "expectations": {
            "expected_intent": expected_intent,
            "expect": expect,
            "case_id": trace.info.trace_id,
            "source_trace_id": trace.info.trace_id,
            "intent_seen": tags.get("intent"),
        },
    }


def add(trace_ids: list[str], git_sha: str, *, expected_intent: str, expect: str) -> str:
    import mlflow
    from mlflow.genai import datasets

    existing = [d for d in datasets.search_datasets() if d.name == REGRESSIONS]
    ds = (
        existing[0]
        if existing
        else datasets.create_dataset(
            name=REGRESSIONS,
            tags={"role": "eval", "source_file": "production traces", "git_sha": git_sha},
        )
    )
    ds.merge_records(
        [
            record_for(mlflow.get_trace(tid), expected_intent=expected_intent, expect=expect)
            for tid in trace_ids
        ]
    )
    return ds.dataset_id


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--add", nargs="+", default=None, metavar="TRACE_ID")
    p.add_argument("--expected-intent", default=None, help="label for every --add trace")
    p.add_argument("--expect", choices=("answer", "clarify", "help"), default=None)
    args = p.parse_args()
    if args.add and not (args.expected_intent and args.expect):
        p.error("--add needs --expected-intent and --expect (the scorers judge against them)")

    from app.observability import mlflow_setup, versioning

    if mlflow_setup._configure() is None:
        print("MLflow is not configured.")
        return 1
    if args.add:
        print(
            f"added {len(args.add)} trace(s) to {REGRESSIONS}: "
            + add(
                args.add,
                versioning.git_sha(),
                expected_intent=args.expected_intent,
                expect=args.expect,
            )
        )
        return 0
    for t in candidates(args.days):
        tags = t.info.tags or {}
        print(
            f"{t.info.trace_id}  intent={tags.get('intent')}  degraded={tags.get('degraded')}  "
            f"{(t.info.request_preview or '')[:80]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
