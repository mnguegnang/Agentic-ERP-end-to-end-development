"""MLflow store calls must not run on the event loop (review 2026-11-26, finding F1).

``mlflow.log_feedback`` ends in ``TracingClient.log_assessment`` ->
``store.create_assessment``: a synchronous REST call (5 s timeout, 2 retries in
this project). Made directly inside an ``async def`` route it freezes every
WebSocket of the process for that long. Each test replaces ``mlflow.log_feedback``
with a 0.4 s blocking call and counts how often a concurrent coroutine runs.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

mlflow = pytest.importorskip("mlflow")

from app.api import routes_approve, routes_feedback  # noqa: E402
from app.api.schemas import WsResponse  # noqa: E402
from app.observability import mlflow_setup  # noqa: E402
from app.security.principal import Principal  # noqa: E402
from fastapi import Response  # noqa: E402

pytestmark = pytest.mark.mlflow

_BLOCK_S = 0.4
_TICK_S = 0.02
#: A free loop ticks ~20 times in 0.4 s; a blocked one ticks 0 or 1 times.
_MIN_TICKS = 8


def _blocking_log_feedback(**_: Any) -> None:
    time.sleep(_BLOCK_S)


async def _ticks_during(coro: Any) -> int:
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            await asyncio.sleep(_TICK_S)

    task = asyncio.create_task(ticker())
    await asyncio.sleep(0)  # let the ticker start
    ticks = 0
    try:
        await coro
    finally:
        done.set()
        await task
    return ticks


class _Redis:
    async def incr(self, key: str) -> int:
        return 1

    async def expire(self, key: str, seconds: int) -> bool:
        return True


@pytest.mark.asyncio
async def test_feedback_route_does_not_block_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(mlflow_setup._state, "configured", True)
    body = routes_feedback.FeedbackIn(trace_id="tr-" + "a" * 32, rating="down", comment="bad")
    with (
        patch.object(routes_feedback, "_get_redis", return_value=_Redis()),
        patch.object(mlflow, "log_feedback", side_effect=_blocking_log_feedback) as logged,
    ):
        ticks = await _ticks_during(routes_feedback.post_feedback(body, Response(), token=None))
    logged.assert_called_once()
    assert ticks >= _MIN_TICKS, f"event loop ran only {ticks} times during a {_BLOCK_S}s call"


@pytest.mark.asyncio
async def test_approval_route_does_not_block_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(mlflow_setup._state, "configured", True)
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
    body = routes_approve.ApprovalRequest(
        approved=False, approved_by="m.lee", reason="too costly", password="pw"
    )
    with (
        patch.object(routes_approve, "_verify_approver", new=AsyncMock()),
        patch.object(routes_approve, "_load_record", new=AsyncMock(return_value=dict(record))),
        patch.object(routes_approve, "_get_redis", return_value=redis),
        patch(
            "app.agents.orchestrator.resume_orchestrator",
            new=AsyncMock(return_value=WsResponse(content="rejected")),
        ),
        patch.object(mlflow, "log_feedback", side_effect=_blocking_log_feedback) as logged,
    ):
        ticks = await _ticks_during(
            routes_approve.submit_approval("d1", body, Principal("alice", "analyst"))
        )
    assert logged.call_args.kwargs["trace_id"] == record["trace_id"]
    assert ticks >= _MIN_TICKS, f"event loop ran only {ticks} times during a {_BLOCK_S}s call"
