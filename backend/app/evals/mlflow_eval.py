"""MLflow evaluation datasets and the evaluate-based reliability eval (blueprint WP8).

* ``sync_dataset`` turns a source file into a versioned MLflow evaluation
  dataset. The file stays the source of truth in git; a changed file hash
  creates the next ``-vN`` dataset instead of mutating the old one, so past
  runs stay reproducible. Tags: ``role`` (train/eval), ``source_file``,
  ``source_sha256``, ``git_sha``.
* ``run_trials`` runs ``mlflow.genai.evaluate`` k times under one parent run
  and rebuilds the per-case pass matrix from the ``failure_category``
  assessments, so pass^k comes from the same verdicts MLflow stores.

No LLM is called here; ``predict`` decides that.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Coroutine, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.evals.reliability import EvalCase, failure_table, pass_hat_k

logger = logging.getLogger(__name__)

#: evaluate() workers. Above 1 the SQLite store's connection pool runs dry and
#: MLflow drops traces with only a WARNING; raise within the provider's limits.
DEFAULT_EVAL_WORKERS = "1"

RELIABILITY_PREFIX = "erp-reliability"
CONTRACT_PREFIX = "erp-contract-questions"
INTENT_PREFIX = "erp-intent-labelled-110"
FAILURE_SCORER = "failure_category"
FAILURE_NONE = "none"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reliability_records(cases: Iterable[EvalCase]) -> list[dict[str, Any]]:
    return [
        {
            "inputs": {"query": c.query},
            "expectations": {
                "expected_intent": c.expected_intent,
                "expect": c.expect,
                "case_id": c.id,
                **({"expected": list(c.expected)} if c.expected else {}),
            },
        }
        for c in cases
    ]


def records_sha256(records: list[dict[str, Any]]) -> str:
    """Hash of the records themselves (canonical JSON), not of the file they came from."""
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def dataset_target(
    cases: Sequence[EvalCase], file_sha: str, *, subset: bool, prefix: str = RELIABILITY_PREFIX
) -> tuple[str, str]:
    """(dataset prefix, source key) for an eval run.

    The full set is versioned by its file hash (``erp-reliability-vN``). A subset
    (``--limit`` / ``--intent``) is keyed by the hash of its own records and lives
    under ``erp-reliability-subset-vN``: keying it by file hash and size made two
    different subsets of the same size share one dataset (review F3), and a
    subset must never take a version number of the full eval set.
    """
    if not subset:
        return prefix, file_sha
    return f"{prefix}-subset", records_sha256(reliability_records(cases))


def _version_of(name: str, prefix: str) -> int | None:
    match = re.fullmatch(re.escape(prefix) + r"-v(\d+)", name)
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class SyncedDataset:
    name: str
    dataset_id: str
    created: bool


def sync_dataset(
    prefix: str,
    records: list[dict[str, Any]],
    *,
    role: str,
    source_file: str,
    source_sha256: str,
    git_sha: str,
) -> SyncedDataset:
    """Find the dataset version built from ``source_sha256`` or create the next one."""
    from mlflow.genai import datasets

    existing = [
        (v, d) for d in datasets.search_datasets() if (v := _version_of(d.name, prefix)) is not None
    ]
    for _, ds in existing:
        if (ds.tags or {}).get("source_sha256") == source_sha256:
            return SyncedDataset(ds.name, ds.dataset_id, created=False)
    version = max((v for v, _ in existing), default=0) + 1
    ds = datasets.create_dataset(
        name=f"{prefix}-v{version}",
        tags={
            "role": role,
            "source_file": source_file,
            "source_sha256": source_sha256,
            "git_sha": git_sha,
        },
    )
    ds.merge_records(records)
    return SyncedDataset(ds.name, ds.dataset_id, created=True)


def overlapping_queries(train: Iterable[str], evals: Iterable[str]) -> set[str]:
    """Queries in both a role=train and a role=eval set (must be empty, blueprint §2)."""
    norm = lambda q: " ".join(q.lower().split())  # noqa: E731
    return {norm(q) for q in train} & {norm(q) for q in evals}


def bootstrap_ci(
    matrix: Sequence[Sequence[bool]], k: int, resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% CI of pass^k by resampling cases with replacement."""
    rng = np.random.default_rng(seed)
    n = len(matrix)
    stats = [
        pass_hat_k([matrix[i] for i in rng.integers(0, n, size=n)], k) for _ in range(resamples)
    ]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def _trial_verdict_codes(run_id: str) -> dict[str, str]:
    """case_id -> failure_category value for every trace of one evaluate run."""
    import mlflow

    codes: dict[str, str] = {}
    for trace in mlflow.search_traces(run_id=run_id, return_type="list"):
        code = case_id = None
        for a in trace.info.assessments or []:
            if a.name == FAILURE_SCORER and getattr(a, "feedback", None) is not None:
                code = a.feedback.value
            elif a.name == "case_id" and getattr(a, "expectation", None) is not None:
                case_id = a.expectation.value
        if case_id is not None and code is not None:
            codes[str(case_id)] = str(code)
    return codes


def _trial_verdicts(run_id: str) -> dict[str, bool]:
    """case_id -> passed (failure_category == "none")."""
    return {cid: code == FAILURE_NONE for cid, code in _trial_verdict_codes(run_id).items()}


def _rows_by_intent(
    case_ids: list[str], matrix: list[list[bool]], intent_of: dict[str, str]
) -> dict[str, list[list[bool]]]:
    out: dict[str, list[list[bool]]] = {}
    for cid, row in zip(case_ids, matrix):
        if cid in intent_of:
            out.setdefault(intent_of[cid], []).append(row)
    return out


def error_analysis_md(
    metrics: dict[str, float],
    k: int,
    n_cases: int,
    table: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> str:
    """The same starting sheet the legacy loop writes: counts, then examples to read."""
    lines = [
        "# Error analysis",
        "",
        f"pass^1 = {metrics['pass_hat_1']:.3f}, pass^{k} = {metrics[f'pass_hat_{k}']:.3f} "
        f"over {n_cases} cases x {k} trials.",
        "",
        "The failure categories are first-draft codes. Open each trace, write a",
        "critique per failure, and split or rename categories until no new modes appear.",
        "",
        "| Failure | Count | Share of failures |",
        "|---|---|---|",
    ]
    lines += [f"| {row['failure']} | {row['count']} | {row['share']:.0%} |" for row in table]
    for row in table:
        lines += ["", f"## {row['failure']}", ""]
        hits = [r for r in records if r["failure"] == row["failure"]][:5]
        lines += [f"- `{r['case_id']}` trial {r['trial']}" for r in hits]
    return "\n".join(lines) + "\n"


def run_trials(
    data: Any,
    case_ids: list[str],
    predict: Callable[..., Any] | None,
    scorers: list[Any],
    k: int,
    *,
    model_id: str | None,
    lineage: dict[str, str],
    run_name: str,
    intent_of: dict[str, str] | None = None,
) -> dict[str, Any]:
    """k evaluate runs (children) under one parent run; returns matrix and run ids.

    With ``intent_of`` (case id -> expected intent) the parent run also gets
    ``pass_hat_1.<intent>`` / ``pass_hat_<k>.<intent>`` metrics. It always gets
    ``failure_table.json`` and ``error_analysis.md`` artifacts, built from the
    same ``failure_category`` verdicts as pass^k (blueprint WP8 step 3).
    """
    import mlflow

    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.log_params({"k": k, "cases": len(case_ids), **lineage})
        if model_id:
            mlflow.set_tag("model_id", model_id)
        child_ids: list[str] = []
        for trial in range(1, k + 1):
            with mlflow.start_run(run_name=f"trial-{trial}", nested=True) as child:
                mlflow.set_tag("trial", str(trial))
                mlflow.genai.evaluate(
                    data=data, predict_fn=predict, scorers=scorers, model_id=model_id
                )
                child_ids.append(child.info.run_id)
        per_trial_codes = [_trial_verdict_codes(rid) for rid in child_ids]
        per_trial = [
            {cid: code == FAILURE_NONE for cid, code in v.items()} for v in per_trial_codes
        ]
        missing = sorted({cid for v in per_trial for cid in case_ids if cid not in v})
        if missing:
            # A trace that failed to export would otherwise count as a failed
            # trial and silently lower pass^k.
            raise RuntimeError(
                f"{len(missing)} case(s) have no {FAILURE_SCORER} verdict "
                f"(trace export dropped?): {missing[:5]}"
            )
        matrix = [[v[cid] for v in per_trial] for cid in case_ids]
        metrics = {"pass_hat_1": pass_hat_k(matrix, 1), f"pass_hat_{k}": pass_hat_k(matrix, k)}
        for name, kk in (("pass_hat_1", 1), (f"pass_hat_{k}", k)):
            lo, hi = bootstrap_ci(matrix, kk)
            metrics[f"{name}_ci_low"], metrics[f"{name}_ci_high"] = lo, hi
        for intent, rows in _rows_by_intent(case_ids, matrix, intent_of or {}).items():
            metrics[f"pass_hat_1.{intent}"] = pass_hat_k(rows, 1)
            metrics[f"pass_hat_{k}.{intent}"] = pass_hat_k(rows, k)
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"matrix": dict(zip(case_ids, matrix))}, "pass_matrix.json")
        trial_records = [
            {
                "case_id": cid,
                "trial": t,
                "failure": None if codes[cid] == FAILURE_NONE else codes[cid],
            }
            for t, codes in enumerate(per_trial_codes, start=1)
            for cid in case_ids
        ]
        table = [
            {"failure": f, "count": n, "share": round(share, 3)}
            for f, n, share in failure_table(trial_records)
        ]
        mlflow.log_dict({"failures": table}, "failure_table.json")
        mlflow.log_text(
            error_analysis_md(metrics, k, len(case_ids), table, trial_records), "error_analysis.md"
        )
    return {
        "parent_run_id": parent.info.run_id,
        "child_run_ids": child_ids,
        "matrix": matrix,
        "metrics": metrics,
    }


def lineage_params(dataset_name: str, dataset_id: str, prompt_versions: dict[str, int]) -> dict:
    """Run params that tie an eval to its dataset and prompt versions (A8)."""
    uris = sorted(f"prompts:/{n}/{v}" for n, v in prompt_versions.items())
    return {
        "dataset_name": dataset_name,
        "dataset_id": dataset_id,
        "prompt_uris": json.dumps(uris)[:6000],
    }


#: ``mlflow.genai.evaluate`` calls predict_fn once on row 1 to check whether it
#: produces a trace (mlflow/genai/utils/trace_utils.py, ``convert_predict_fn``).
#: ``run_orchestrator`` always opens its own ``chat_request`` root span, so the
#: probe is one extra full agent run (about 3 LLM calls) per trial, and a stray
#: HiTL record when row 1 is a high-cost case. Skip it.
SKIP_TRACE_PROBE = ("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")


@contextlib.contextmanager
def eval_env() -> Iterator[None]:
    """Evaluation defaults for MLflow, restored on exit (explicit env values win).

    Setting them with a bare ``os.environ.setdefault`` leaked into every later
    test in the same process (review 2026-11-26).
    """
    defaults = {
        "MLFLOW_GENAI_EVAL_MAX_WORKERS": DEFAULT_EVAL_WORKERS,
        SKIP_TRACE_PROBE[0]: SKIP_TRACE_PROBE[1],
    }
    added = [k for k in defaults if k not in os.environ]
    for key in added:
        os.environ[key] = defaults[key]
    try:
        yield
    finally:
        for key in added:
            os.environ.pop(key, None)


def single_loop_predict(
    fn: Callable[..., Coroutine[Any, Any, Any]],
) -> tuple[Callable[..., Any], Callable[[], None]]:
    """A synchronous predict_fn that runs ``fn`` on ONE persistent event loop.

    MLflow wraps an ``async def`` predict_fn in ``asyncio.run`` per call, so each
    call gets a new loop and the orchestrator's cached async clients (aioredis,
    the Neo4j driver, the SQLAlchemy engine) end up bound to a closed one. Here
    one daemon thread owns one loop for the whole evaluation. The caller's
    ``contextvars`` (MLflow's active span) are copied into each task, so the
    agent's spans still nest in the evaluation's trace.

    Returns ``(predict, close)``; call ``close()`` when the evaluation is done.
    """
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, name="eval-loop", daemon=True)
    thread.start()

    def predict(**kwargs: Any) -> Any:
        ctx = contextvars.copy_context()
        result: concurrent.futures.Future[Any] = concurrent.futures.Future()

        def _start() -> None:
            task = loop.create_task(fn(**kwargs), context=ctx)

            def _done(t: asyncio.Task[Any]) -> None:
                if t.cancelled():
                    result.cancel()
                elif t.exception() is not None:
                    result.set_exception(t.exception())  # type: ignore[arg-type]
                else:
                    result.set_result(t.result())

            task.add_done_callback(_done)

        loop.call_soon_threadsafe(_start)
        return result.result()

    def close() -> None:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        if not loop.is_running():
            loop.close()

    return predict, close
