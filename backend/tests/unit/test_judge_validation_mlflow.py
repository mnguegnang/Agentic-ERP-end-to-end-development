"""judge_validation inside MLflow: review queue and assessment agreement (blueprint WP9)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")

from mlflow.entities import AssessmentSource  # noqa: E402
from scripts import judge_validation  # noqa: E402

pytestmark = pytest.mark.mlflow
NAME = "retrieval_groundedness"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("judges").experiment_id
    try:
        yield exp
    finally:
        mlflow.set_tracking_uri(previous)


def _trace(judge: str | None, human: str | None, name: str = NAME) -> str:
    with mlflow.start_span("chat_request") as span:
        tid = span.trace_id
    mlflow.flush_trace_async_logging()
    if judge is not None:
        mlflow.log_feedback(
            trace_id=tid,
            name=name,
            value=judge,
            source=AssessmentSource(source_type="LLM_JUDGE", source_id="haiku"),
        )
    if human is not None:
        mlflow.log_feedback(
            trace_id=tid,
            name=name,
            value=human,
            source=AssessmentSource(source_type="HUMAN", source_id="alice"),
        )
    return tid


def _all() -> list:
    return mlflow.search_traces(return_type="list")


def test_pairs_only_traces_with_both_sources(store: str) -> None:
    _trace("yes", "yes")
    _trace("no", "yes")
    _trace("yes", None)
    _trace(None, "no")
    _trace("yes", "no", name="other_judge")
    judge, human = judge_validation.paired_assessments(_all(), NAME)
    assert sorted(zip(judge, human)) == [(False, True), (True, True)]


def test_kappa_gate_is_strictly_above_threshold(store: str, capsys: pytest.CaptureFixture) -> None:
    for i in range(32):
        verdict = "yes" if i % 2 else "no"
        _trace(verdict, verdict)  # perfect agreement
    traces = _all()
    assert judge_validation.score_assessments(traces, NAME, min_kappa=0.60) == 0
    assert judge_validation.score_assessments(traces, NAME, min_kappa=1.0) == 1
    assert '"cohen_kappa": 1.0' in capsys.readouterr().out


def test_too_few_pairs_fail_the_gate(store: str) -> None:
    for _ in range(3):
        _trace("yes", "yes")
        _trace("no", "no")
    assert judge_validation.score_assessments(_all(), NAME, min_kappa=0.60) == 1
    assert judge_validation.score_assessments(_all(), NAME, min_kappa=None) == 0


def test_queue_holds_the_sampled_traces(store: str) -> None:
    import mlflow.genai.review_queues as rq

    ids = [_trace(None, None) for _ in range(3)]
    queue_id = judge_validation.make_queue(ids, NAME, ["alice"], "judge-validation")
    items = rq.list_review_queue_items(queue_id)
    assert len(list(items)) == 3


def test_queue_can_be_created_twice_reusing_the_question(store: str) -> None:
    ids = [_trace(None, None) for _ in range(2)]
    first = judge_validation.make_queue(ids[:1], NAME, ["alice"], "round-1")
    second = judge_validation.make_queue(ids[1:], NAME, ["alice"], "round-2")
    assert first != second
