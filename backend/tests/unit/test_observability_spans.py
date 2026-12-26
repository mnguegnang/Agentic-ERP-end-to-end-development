"""Span helpers with tracing ON, against a real temp MLflow store (blueprint WP2)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

mlflow = pytest.importorskip("mlflow")

from app.observability import mlflow_setup, spans  # noqa: E402

pytestmark = pytest.mark.mlflow


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # SQLite stores default the artifact root to ./mlruns in the CWD.
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp_id = mlflow.set_experiment("spans").experiment_id
    monkeypatch.setitem(mlflow_setup._state, "configured", True)
    try:
        yield exp_id
    finally:
        mlflow.set_tracking_uri(previous)


def _only_trace(exp_id: str) -> Any:
    mlflow.flush_trace_async_logging()
    traces = mlflow.search_traces(locations=[exp_id], return_type="list")
    assert len(traces) == 1
    return traces[0]


def test_span_records_type_inputs_outputs(store: str) -> None:
    with spans.tool_span("solver.x", inputs={"n": 1}, attributes={"a": "b"}) as s:
        assert s.trace_id is not None
        s.set_outputs({"status": "OPTIMAL"})
    (span,) = _only_trace(store).data.spans
    assert (span.name, span.span_type) == ("solver.x", "TOOL")
    assert span.inputs == {"n": 1}
    assert span.outputs == {"status": "OPTIMAL"}
    assert span.attributes["a"] == "b"


def test_app_error_propagates_and_marks_span_error(store: str) -> None:
    with pytest.raises(ValueError, match="boom"):
        with spans.request_span("chat_request"):
            raise ValueError("boom")
    trace = _only_trace(store)
    assert trace.info.state == "ERROR"
    assert trace.data.spans[0].status.status_code == "ERROR"


def test_mlflow_setter_failure_is_swallowed(store: str) -> None:
    with spans.tool_span("t") as s:
        with patch.object(type(s.raw), "set_outputs", side_effect=RuntimeError("mlflow bug")):
            s.set_outputs({"x": 1})  # must not raise
    assert _only_trace(store).data.spans[0].name == "t"


def test_start_failure_yields_noop(store: str) -> None:
    with patch("mlflow.start_span", side_effect=RuntimeError("server gone")):
        with spans.tool_span("t") as s:
            assert s is spans.NOOP_SPAN


def test_nested_spans_share_one_trace(store: str) -> None:
    with spans.request_span("chat_request") as root:
        with spans.tool_span("child") as child:
            assert child.trace_id == root.trace_id
    names = {s.name: s for s in _only_trace(store).data.spans}
    assert names["child"].parent_id == names["chat_request"].span_id


def test_log_eval_run_nests_one_child_per_fold(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlflow_setup, "_configure", lambda: mlflow)
    run_id = mlflow_setup.log_eval_run(
        "intent-cv",
        {"folds": 2},
        {"delta_pp_mean": 8.0},
        tags={"partial": "false"},
        children=[("fold-1", {"compiled_acc": 0.9}), ("fold-2", {"compiled_acc": 1.0})],
    )
    assert run_id is not None
    children = mlflow.search_runs(
        filter_string=f"tags.mlflow.parentRunId = '{run_id}'", output_format="list"
    )
    assert sorted((r.info.run_name, r.data.metrics["compiled_acc"]) for r in children) == [
        ("fold-1", 0.9),
        ("fold-2", 1.0),
    ]
    parent = mlflow.get_run(run_id)
    assert parent.data.metrics == {"delta_pp_mean": 8.0}
