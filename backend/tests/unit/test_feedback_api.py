"""End-user and manager feedback as MLflow assessments (MLflow blueprint WP9)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

mlflow = pytest.importorskip("mlflow")

from app.api import routes_feedback  # noqa: E402
from app.observability import feedback, mlflow_setup  # noqa: E402
from app.security.principal import Principal  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

pytestmark = pytest.mark.mlflow


class _Redis:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    async def incr(self, key: str) -> int:
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def expire(self, key: str, seconds: int) -> bool:
        return True


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("feedback").experiment_id
    monkeypatch.setitem(mlflow_setup._state, "configured", True)
    try:
        yield exp
    finally:
        mlflow.set_tracking_uri(previous)


@pytest.fixture
def client() -> Iterator[tuple[TestClient, _Redis]]:
    redis = _Redis()
    app = FastAPI()
    app.include_router(routes_feedback.router)
    with patch.object(routes_feedback, "_get_redis", return_value=redis):
        yield TestClient(app), redis


def _trace_id() -> str:
    with mlflow.start_span("chat_request") as span:
        span.set_inputs({"query": "q"})
        tid = span.trace_id
    mlflow.flush_trace_async_logging()
    return tid


def _assessments(trace_id: str, name: str) -> list[Any]:
    trace = mlflow.get_trace(trace_id)
    return [a for a in trace.info.assessments if a.name == name]


def test_thumbs_down_is_logged_as_human_feedback(store: str, client: Any) -> None:
    http, _ = client
    tid = _trace_id()
    r = http.post(
        "/api/feedback",
        json={
            "trace_id": tid,
            "rating": "down",
            "comment": "wrong supplier, call me at 555-123-4567",
        },
    )
    assert r.status_code == 202
    (a,) = _assessments(tid, "user_rating")
    assert a.feedback.value is False
    assert a.source.source_type == "HUMAN"
    assert a.source.source_id == "public:anonymous"
    assert "555-123-4567" not in a.rationale


def test_invalid_trace_id_and_long_comment_rejected(store: str, client: Any) -> None:
    http, _ = client
    assert (
        http.post("/api/feedback", json={"trace_id": "x; drop", "rating": "up"}).status_code == 422
    )
    long = {"trace_id": "tr-" + "a" * 32, "rating": "up", "comment": "x" * 1001}
    assert http.post("/api/feedback", json=long).status_code == 422
    assert (
        http.post("/api/feedback", json={"trace_id": "tr-" + "a" * 32, "rating": "meh"}).status_code
        == 422
    )


def test_unknown_trace_returns_202_not_500(store: str, client: Any, caplog: Any) -> None:
    http, _ = client
    r = http.post("/api/feedback", json={"trace_id": "tr-0000000000000000", "rating": "up"})
    assert r.status_code == 202
    assert any("tr-0000000000000000" in rec.getMessage() for rec in caplog.records)


def test_disabled_mlflow_returns_204(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(mlflow_setup._state, "configured", False)
    http, _ = client
    assert (
        http.post("/api/feedback", json={"trace_id": "tr-" + "a" * 32, "rating": "up"}).status_code
        == 204
    )


def test_rate_limit_per_scope(store: str, client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    http, redis = client
    monkeypatch.setattr(routes_feedback, "RATE_LIMIT_PER_HOUR", 2)
    monkeypatch.setattr(feedback, "log_user_feedback", lambda **kw: True)
    body = {"trace_id": "tr-" + "a" * 32, "rating": "up"}
    assert [http.post("/api/feedback", json=body).status_code for _ in range(3)] == [202, 202, 429]


def test_bad_token_is_refused(store: str, client: Any) -> None:
    http, _ = client
    r = http.post(
        "/api/feedback?token=not-a-jwt", json={"trace_id": "tr-" + "a" * 32, "rating": "up"}
    )
    assert r.status_code == 401


def test_manager_decision_lands_on_the_original_trace(store: str) -> None:
    tid = _trace_id()
    assert feedback.log_manager_decision(
        tid, approved=False, approved_by="m.lee", reason="too costly"
    )
    (a,) = _assessments(tid, "manager_approval")
    assert a.feedback.value is False
    assert (a.source.source_type, a.source.source_id) == ("HUMAN", "m.lee")
    assert a.rationale == "too costly"


def test_manager_decision_without_trace_is_a_noop(store: str) -> None:
    assert feedback.log_manager_decision(None, approved=True, approved_by="m", reason=None) is False


@pytest.mark.asyncio
async def test_approval_route_logs_decision_on_original_trace() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from app.api import routes_approve
    from app.api.schemas import WsResponse

    record = {
        "decision_id": "d1",
        "status": "pending",
        "query": "Route 50 units",
        "intent": "mcnf_solve",
        "total_cost": 15000.0,
        "approved_by": None,
        "reason": None,
        "solver_output": {"status": "OPTIMAL"},
        "trace_id": "tr-" + "b" * 32,
    }
    redis = MagicMock()
    redis.ttl = AsyncMock(return_value=100)
    redis.setex = AsyncMock()
    redis.set = AsyncMock(return_value=True)
    redis.get = AsyncMock(return_value=None)
    resume = AsyncMock(return_value=WsResponse(content="approved plan"))
    body = routes_approve.ApprovalRequest(
        approved=True, approved_by="m.lee", reason="ok", password="pw"
    )
    with (
        patch.object(routes_approve, "_verify_approver", new=AsyncMock()),
        patch.object(routes_approve, "_load_record", new=AsyncMock(return_value=dict(record))),
        patch.object(routes_approve, "_get_redis", return_value=redis),
        patch("app.agents.orchestrator.resume_orchestrator", new=resume),
        patch.object(
            routes_approve, "alog_manager_decision", new=AsyncMock(return_value=True)
        ) as logged,
    ):
        await routes_approve.submit_approval("d1", body, Principal("alice", "analyst"))
    logged.assert_awaited_once_with("tr-" + "b" * 32, True, "m.lee", "ok")
    assert resume.call_args.kwargs["origin"]["trace_id"] == record["trace_id"]
