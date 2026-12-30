"""WP8 scripts against a real temp MLflow store: sync, curation, evaluate engine."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

mlflow = pytest.importorskip("mlflow")

from app.api.schemas import WsResponse  # noqa: E402
from app.evals import mlflow_eval  # noqa: E402
from app.evals.reliability import load_eval_set  # noqa: E402
from app.observability import mlflow_setup  # noqa: E402
from scripts import curate_regressions, run_reliability_eval, sync_eval_datasets  # noqa: E402

pytestmark = pytest.mark.mlflow


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # SQLite stores default the artifact root to ./mlruns in the CWD.
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("scripts").experiment_id
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
    try:
        yield exp
    finally:
        mlflow.set_tracking_uri(previous)


def test_sync_all_creates_eval_and_train_datasets_once(store: str) -> None:
    first = dict(sync_eval_datasets.sync_all("abc"))
    second = dict(sync_eval_datasets.sync_all("abc"))
    assert first == {"erp-reliability-v1": True, "erp-intent-labelled-110-v1": True}
    assert second == {"erp-reliability-v1": False, "erp-intent-labelled-110-v1": False}
    roles = {d.name: d.tags["role"] for d in mlflow.genai.datasets.search_datasets()}
    assert roles == {"erp-reliability-v1": "eval", "erp-intent-labelled-110-v1": "train"}


def test_sync_refuses_overlapping_sets(store: str) -> None:
    case = load_eval_set()[0]
    train = [{"inputs": {"query": case.query}, "expectations": {}}]
    with patch.object(sync_eval_datasets, "intent_records", return_value=(train, "h")):
        with pytest.raises(SystemExit, match="overlap"):
            sync_eval_datasets.sync_all("abc")


def _trace(tags: dict, rating: bool | None) -> Any:
    t = MagicMock()
    t.info.tags = tags
    a = MagicMock()
    a.name = "user_rating"
    a.feedback.value = rating
    t.info.assessments = [a] if rating is not None else []
    return t


def test_curation_lists_degraded_or_down_voted_only(store: str) -> None:
    traces = [
        _trace({"degraded": "none"}, None),
        _trace({"degraded": "llm_synthesis_failed"}, None),
        _trace({"degraded": "none"}, False),
        _trace({"degraded": "none"}, True),
    ]
    with patch("mlflow.search_traces", return_value=traces):
        picked = curate_regressions.candidates(7)
    assert picked == traces[1:3]


def test_curation_adds_only_named_traces_with_source_id(store: str) -> None:
    with mlflow.start_span("chat_request") as span:
        span.set_inputs({"query": "Route 50 units"})
        trace_id = span.trace_id
    mlflow.flush_trace_async_logging()
    curate_regressions.add([trace_id], "abc", expected_intent="mcnf_solve", expect="answer")
    (ds,) = mlflow.genai.datasets.search_datasets()
    assert ds.name == "erp-regressions" and ds.tags["role"] == "eval"
    df = ds.to_df()
    assert len(df) == 1
    assert df.iloc[0]["expectations"]["source_trace_id"] == trace_id
    assert df.iloc[0]["expectations"]["expected_intent"] == "mcnf_solve"
    assert df.iloc[0]["inputs"]["query"] == "Route 50 units"


def test_evaluate_engine_end_to_end(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [c for c in load_eval_set() if c.expect == "help"][:2]
    by_query = {c.query: c for c in cases}

    async def fake_agent(query: str) -> WsResponse:
        # Same contract as run_orchestrator: a direct call opens its own
        # chat_request root span (request_context.traced_request), which is
        # why the evaluate engine skips MLflow's trace probe (review F9).
        with mlflow.start_span("chat_request", span_type="AGENT") as root:
            root.set_inputs({"query": query})
            return WsResponse(content="I can help.", intent=by_query[query].expected_intent)

    monkeypatch.setitem(mlflow_setup._state, "configured", True)
    args = argparse.Namespace(
        k=2,
        limit=2,
        sample=None,
        eval_set="reliability",
        intent=None,
        judge_model=None,
        min_pass_hat_k=0.9,
        compare_to=None,
    )
    with patch("app.agents.orchestrator.run_orchestrator", fake_agent):
        code = run_reliability_eval._main_evaluate(args, cases, False, MagicMock())
    assert code == 0
    (parent,) = mlflow.search_runs(
        filter_string="attributes.run_name = 'reliability-pass^2'", output_format="list"
    )
    assert parent.data.metrics["pass_hat_2"] == 1.0
    assert parent.data.params["dataset_name"].startswith(mlflow_eval.RELIABILITY_PREFIX)
