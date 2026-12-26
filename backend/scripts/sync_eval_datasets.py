"""Sync the eval and train sets into versioned MLflow evaluation datasets (blueprint WP8).

Idempotent, no LLM calls. The source files stay the source of truth in git; a
changed file hash creates the next ``-vN`` dataset.

    erp-reliability-vN          backend/evals/reliability_eval_set.jsonl   role=eval
    erp-intent-labelled-110-vN  tests/integration/test_agent_eval.py        role=train
                                (DSPy compiles on it, so it is never an eval set)

    MLFLOW_TRACKING_URI=http://localhost:5001 python backend/scripts/sync_eval_datasets.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def intent_records() -> tuple[list[dict], str]:
    from tests.integration.test_agent_eval import LABELLED_DATASET

    records = [
        {
            "inputs": {"query": row.query},
            "expectations": {
                "expected_intent": row.expected_intent,
                "expected_route": row.expected_route,
                "expected_ddd": row.expected_ddd,
            },
        }
        for row in LABELLED_DATASET
    ]
    digest = hashlib.sha256(repr([r["inputs"]["query"] for r in records]).encode()).hexdigest()
    return records, digest


def sync_all(git_sha: str) -> list[tuple[str, bool]]:
    from app.evals import mlflow_eval
    from app.evals.reliability import EVAL_SET_PATH, load_eval_set

    train, train_sha = intent_records()
    evals = load_eval_set()
    overlap = mlflow_eval.overlapping_queries(
        [r["inputs"]["query"] for r in train], [c.query for c in evals]
    )
    if overlap:
        raise SystemExit(f"eval/train overlap (blueprint §2): {sorted(overlap)}")
    out = []
    for prefix, records, role, source, sha in (
        (
            mlflow_eval.RELIABILITY_PREFIX,
            mlflow_eval.reliability_records(evals),
            "eval",
            EVAL_SET_PATH.name,
            mlflow_eval.file_sha256(EVAL_SET_PATH),
        ),
        (mlflow_eval.INTENT_PREFIX, train, "train", "test_agent_eval.py", train_sha),
    ):
        ds = mlflow_eval.sync_dataset(
            prefix, records, role=role, source_file=source, source_sha256=sha, git_sha=git_sha
        )
        out.append((ds.name, ds.created))
    return out


def main() -> int:
    from app.observability import mlflow_setup, versioning

    if mlflow_setup._configure() is None:
        print("MLflow is not configured (MLFLOW_TRACKING_URI empty or server down).")
        return 1
    for name, created in sync_all(versioning.git_sha()):
        print(f"{name}: {'created' if created else 'up to date'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
