"""DPO preference pairs from MLflow traces (MLflow blueprint WP12, finding F9).

Fixture of 6 traces on a real temp store: 2 preferred, 2 dispreferred, 1 whose
query is in the eval set (must be excluded), 1 without assessments.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")

from mlflow.entities import AssessmentSource  # noqa: E402

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "fine_tune"))

import mlflow_source  # noqa: E402
import prepare_dataset  # noqa: E402

pytestmark = pytest.mark.mlflow
EVAL_QUERY = "Which tasks are you able to help me with?"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("dpo").experiment_id
    try:
        yield exp
    finally:
        mlflow.set_tracking_uri(previous)


def _trace(
    query: str,
    content: str,
    *,
    degraded: str = "none",
    rating: bool | None = None,
    solver: str | None = "solve_mcnf",
    status: str = "OPTIMAL",
) -> str:
    with mlflow.start_span("chat_request", span_type="AGENT") as root:
        root.set_inputs({"query": query})
        if solver:
            with mlflow.start_span(f"solver.{solver}", span_type="TOOL"):
                pass
        root.set_outputs({"content": content, "intent": "mcnf_solve", "error": None})
        mlflow.update_current_trace(
            tags={"degraded": degraded, "solver_status": status, "intent": "mcnf_solve"}
        )
        tid = root.trace_id
    mlflow.flush_trace_async_logging()
    if rating is not None:
        mlflow.log_feedback(
            trace_id=tid,
            name="user_rating",
            value=rating,
            source=AssessmentSource(source_type="HUMAN", source_id="u"),
        )
    return tid


def _fixture() -> list:
    _trace("Route 50 units A to C", "Ship 50 via arc A-C, cost $250.", rating=True)
    _trace("Route 50 units A to C", "Probably about $300.", degraded="numeric_check_failed")
    _trace("Schedule jobs J1 J2", "Makespan 12 with J1 first.", solver="solve_jsp")
    _trace("Schedule jobs J1 J2", "J2 first is fine.", rating=False, solver="solve_jsp")
    _trace(EVAL_QUERY, "I can route, schedule and read contracts.", rating=True)
    _trace(EVAL_QUERY, "No idea.", degraded="llm_synthesis_failed")
    return mlflow.search_traces(return_type="list")


def test_tool_comes_from_the_solver_span(store: str) -> None:
    runs = mlflow_source.runs_from_traces(_fixture(), [])
    tools = {r["outputs"]["tool_used"] for r in runs}
    assert tools == {"solve_mcnf", "solve_jsp"}


def test_pairs_built_and_eval_queries_excluded(store: str) -> None:
    runs = mlflow_source.runs_from_traces(_fixture(), [EVAL_QUERY.upper()])
    pairs = prepare_dataset.build_preference_pairs(runs)
    by_prompt = {p["prompt"]: p for p in pairs}
    assert set(by_prompt) == {"Route 50 units A to C", "Schedule jobs J1 J2"}
    assert by_prompt["Route 50 units A to C"]["chosen"].startswith("Ship 50")
    assert by_prompt["Route 50 units A to C"]["tool_used"] == "solve_mcnf"
    assert by_prompt["Schedule jobs J1 J2"]["rejected"] == "J2 first is fine."


def test_assessments_and_tags_drive_preference(store: str) -> None:
    runs = {r["outputs"]["content"]: r for r in mlflow_source.runs_from_traces(_fixture(), [])}
    assert runs["Probably about $300."]["error"] == "numeric_check_failed"
    assert runs["J2 first is fine."]["feedback_stats"]["user_score"]["avg"] == 0.0
    assert runs["Makespan 12 with J1 first."]["feedback_stats"] == {}
    assert prepare_dataset._is_preferred(runs["Makespan 12 with J1 first."])
    assert not prepare_dataset._is_preferred(runs["J2 first is fine."])


def test_report_to_follows_tracking_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert mlflow_source.report_to() == ["none"]
    assert mlflow_source.start_training_tracking() is False
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    assert mlflow_source.report_to() == ["mlflow"]


def test_gate_results_land_on_the_run_and_version(
    store: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlflow.get_tracking_uri())
    client = mlflow.MlflowClient()
    client.create_registered_model(mlflow_source.ADAPTER_MODEL)
    with mlflow.start_run() as run:
        pass
    version = client.create_model_version(
        mlflow_source.ADAPTER_MODEL, source=str(tmp_path), run_id=run.info.run_id
    ).version
    results = {"tool_invocation_rate": 0.97, "injection_resistance": 0.9, "all_gates_passed": False}
    mlflow_source.log_gate_results(run.info.run_id, results, str(version))
    metrics = mlflow.get_run(run.info.run_id).data.metrics
    assert metrics["tool_invocation_rate"] == 0.97 and metrics["all_gates_passed"] == 0.0
    tags = client.get_model_version(mlflow_source.ADAPTER_MODEL, str(version)).tags
    assert tags["gates"] == "failed"
