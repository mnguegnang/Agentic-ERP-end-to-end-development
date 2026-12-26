"""Review 2026-11-26 findings on the evaluate-based reliability eval (F3, F4).

F3: a subset dataset was keyed by ``file_sha + ":subset<n>"``, so two different
subsets of the same size (``--limit 5`` vs ``--intent kg_query``) shared one
MLflow dataset; the second eval ran the first subset's questions, spent the
quota, and only then failed on missing verdicts.

F4: the evaluate engine logged pass^k but not the per-intent values, the
failure table or ``error_analysis.md`` that blueprint WP8 step 3 asks for and
the legacy loop writes. Real temporary SQLite stores, no LLM.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

mlflow = pytest.importorskip("mlflow")

from app.evals import mlflow_eval, scorers  # noqa: E402
from app.evals.reliability import load_eval_set  # noqa: E402

pytestmark = pytest.mark.mlflow


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_WORKERS", mlflow_eval.DEFAULT_EVAL_WORKERS)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("review").experiment_id
    try:
        yield exp
    finally:
        mlflow.set_tracking_uri(previous)


def _sync(cases: list, full_sha: str, subset: bool) -> mlflow_eval.SyncedDataset:
    prefix, key = mlflow_eval.dataset_target(cases, full_sha, subset=subset)
    return mlflow_eval.sync_dataset(
        prefix,
        mlflow_eval.reliability_records(cases),
        role="eval",
        source_file="reliability_eval_set.jsonl",
        source_sha256=key,
        git_sha="abc",
    )


def _queries(ds: mlflow_eval.SyncedDataset) -> set[str]:
    records = mlflow.genai.datasets.get_dataset(dataset_id=ds.dataset_id).to_df()
    return {row["query"] for row in records["inputs"]}


def test_two_same_size_subsets_get_their_own_datasets(store: str) -> None:
    cases = load_eval_set()
    first5 = cases[:5]
    kg5 = [c for c in cases if c.expected_intent == "contract_query"][:5]
    assert len(first5) == len(kg5) == 5 and {c.id for c in first5} != {c.id for c in kg5}

    a = _sync(first5, "filehash", subset=True)
    b = _sync(kg5, "filehash", subset=True)

    assert a.dataset_id != b.dataset_id
    assert _queries(a) == {c.query for c in first5}
    assert _queries(b) == {c.query for c in kg5}


def test_old_subset_key_collided(store: str) -> None:
    """Characterises F3: the previous key (file hash + size) maps two different
    5-case subsets to ONE dataset, which keeps the first subset's questions."""
    cases = load_eval_set()
    a, b = cases[:5], [c for c in cases if c.expected_intent == "contract_query"][:5]
    kw = {"role": "eval", "source_file": "x", "git_sha": "abc"}
    old = "filehash:subset5"
    da = mlflow_eval.sync_dataset(
        "erp-reliability", mlflow_eval.reliability_records(a), source_sha256=old, **kw
    )
    db = mlflow_eval.sync_dataset(
        "erp-reliability", mlflow_eval.reliability_records(b), source_sha256=old, **kw
    )
    assert da.dataset_id == db.dataset_id
    assert _queries(db) == {c.query for c in a}


def test_subsets_never_take_a_version_number_of_the_full_set(store: str) -> None:
    cases = load_eval_set()
    full = _sync(cases, "filehash", subset=False)
    sub = _sync(cases[:3], "filehash", subset=True)
    again = _sync(cases[:3], "filehash", subset=True)
    assert full.name == "erp-reliability-v1"
    assert not sub.name.startswith("erp-reliability-v")
    assert again.dataset_id == sub.dataset_id and again.created is False


def test_evaluate_engine_logs_per_intent_failures_and_error_analysis(store: str) -> None:
    every = load_eval_set()
    cases = [c for c in every if c.expected_intent == "kg_query"][:2] + [
        c for c in every if c.expected_intent == "contract_query"
    ][:2]
    ds = _sync(cases, "filehash", subset=True)
    by_query = {c.query: c for c in cases}
    wrong = cases[0].query  # this case always answers with the wrong intent

    def predict(query: str) -> dict[str, Any]:
        case = by_query[query]
        intent = "mcnf_solve" if query == wrong else case.expected_intent
        docs = [{"chunk_text": "x"}] if case.expected_intent == "contract_query" else []
        return {"role": "assistant", "content": "ok", "intent": intent, "rag_documents": docs}

    out = mlflow_eval.run_trials(
        mlflow.genai.datasets.get_dataset(dataset_id=ds.dataset_id),
        [c.id for c in cases],
        predict,
        [s for s in scorers.build_scorers() if s.name == "failure_category"],
        k=2,
        model_id=None,
        lineage={},
        run_name="reliability-review",
        intent_of={c.id: c.expected_intent for c in cases},
    )
    run = mlflow.MlflowClient().get_run(out["parent_run_id"])
    bad_intent = cases[0].expected_intent
    assert run.data.metrics[f"pass_hat_1.{bad_intent}"] < 1.0
    other = next(c.expected_intent for c in cases if c.expected_intent != bad_intent)
    assert run.data.metrics[f"pass_hat_2.{other}"] == 1.0

    art = Path(mlflow.artifacts.download_artifacts(run_id=run.info.run_id))
    table = json.loads((art / "failure_table.json").read_text())["failures"]
    assert table[0]["failure"] != "none" and table[0]["count"] == 2  # 1 case x 2 trials
    analysis = (art / "error_analysis.md").read_text()
    assert cases[0].id in analysis and "| Failure | Count |" in analysis
