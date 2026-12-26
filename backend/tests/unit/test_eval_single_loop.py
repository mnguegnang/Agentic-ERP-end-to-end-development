"""The evaluate engine must run every predict call on ONE event loop (review F8).

MLflow 3.18 wraps an ``async def`` predict_fn in ``asyncio.run(...)`` per call
(mlflow/genai/evaluation/base.py:294-296, utils/trace_utils.py:609-614), so
each call gets a fresh loop. The orchestrator caches loop-bound async clients
(aioredis in ``orchestrator._REDIS``, the Neo4j ``AsyncDriver``, the SQLAlchemy
async engine): from the second call on they belong to a closed loop, and the
errors become degraded answers that are scored as failed trials.

A module-level ``asyncio.Lock`` stands in for those clients: in Python 3.11 it
binds to the first loop that waits on it and raises ``RuntimeError`` on another.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

mlflow = pytest.importorskip("mlflow")

from app.evals import mlflow_eval  # noqa: E402

pytestmark = pytest.mark.mlflow


class _LoopBoundClient:
    """Fails like a cached async client (aioredis pool, asyncpg engine, Neo4j
    driver) used after the loop it was created on is gone: it keeps the first
    loop and creates its futures there."""

    def __init__(self) -> None:
        self.loops: list[int] = []
        self.errors: list[str] = []
        self._loop: asyncio.AbstractEventLoop | None = None

    async def call(self, query: str) -> dict[str, Any]:
        running = asyncio.get_running_loop()
        self.loops.append(id(running))
        if self._loop is None:
            self._loop = running
        try:
            fut = self._loop.create_future()
            self._loop.call_soon(fut.set_result, None)  # "Event loop is closed" on a dead loop
            await fut  # "attached to a different loop" on a live foreign loop
        except RuntimeError as exc:
            self.errors.append(str(exc))
            raise
        return {"content": f"answer to {query}", "intent": "kg_query"}


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment("single-loop")
    try:
        yield
    finally:
        mlflow.set_tracking_uri(previous)


def _data() -> list[dict[str, Any]]:
    return [{"inputs": {"query": f"q{i}"}} for i in range(3)]


def _scorers() -> list[Any]:
    from mlflow.genai.scorers import scorer

    @scorer(name="answered")
    def answered(outputs: dict) -> bool:
        return "answer to" in str(outputs.get("content", ""))

    return [answered]


def test_mlflow_gives_each_async_predict_call_a_new_loop(
    store: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Characterises the cause: async predict_fn calls do not share a loop, and
    the loop-bound client fails from the second call on (no output to score)."""
    monkeypatch.setenv(*mlflow_eval.SKIP_TRACE_PROBE)
    client = _LoopBoundClient()

    async def predict(query: str) -> dict[str, Any]:
        return await client.call(query)

    mlflow.genai.evaluate(data=_data(), predict_fn=predict, scorers=_scorers())
    assert len(client.loops) == 3 and len(set(client.loops)) == 3
    # Every call after the first fails. MLflow's "answered/mean" still reads 1.0:
    # it averages only the scorer calls that succeeded.
    assert len(client.errors) == 2


def test_trace_probe_costs_one_extra_agent_run(
    store: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F9: without the skip switch MLflow runs predict_fn once more on row 1."""
    monkeypatch.delenv(mlflow_eval.SKIP_TRACE_PROBE[0], raising=False)
    client = _LoopBoundClient()
    predict, close = mlflow_eval.single_loop_predict(client.call)
    try:
        mlflow.genai.evaluate(data=_data(), predict_fn=predict, scorers=_scorers())
    finally:
        close()
    assert len(client.loops) == 4


def test_single_loop_predict_keeps_loop_bound_clients_working(
    store: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production shape: the agent opens its own root span (run_orchestrator),
    so the probe is skipped; every row still gets a linked, scored trace."""
    monkeypatch.setenv(*mlflow_eval.SKIP_TRACE_PROBE)
    client = _LoopBoundClient()

    async def agent(query: str) -> dict[str, Any]:
        with mlflow.start_span("chat_request", span_type="AGENT") as root:
            root.set_inputs({"query": query})
            out = await client.call(query)
            root.set_outputs(out)
            return out

    predict, close = mlflow_eval.single_loop_predict(agent)
    try:
        result = mlflow.genai.evaluate(data=_data(), predict_fn=predict, scorers=_scorers())
    finally:
        close()
    assert len(client.loops) == 3  # no probe call
    assert len(set(client.loops)) == 1
    assert client.errors == []
    assert result.metrics["answered/mean"] == 1.0
    traces = mlflow.search_traces(run_id=result.run_id, return_type="list")
    assert len(traces) == 3
    for trace in traces:
        assert any(a.name == "answered" for a in trace.info.assessments or [])
