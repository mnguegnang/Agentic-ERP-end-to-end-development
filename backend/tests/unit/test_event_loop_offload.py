"""CPU-bound work must not run on the event loop (review 2026-11-12, item 4).

Python's asyncio guide ("Running Blocking Code"): blocking CPU-bound code
should not be called directly; run it in an executor. Each test runs a
deliberately blocking stand-in (time.sleep) while a ticker coroutine counts
how often the loop gets control. A blocked loop gives 0-1 ticks.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

_BLOCK_S = 0.5
_TICK_S = 0.02


async def _ticks_while(coro: Awaitable[Any]) -> tuple[Any, int]:
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            await asyncio.sleep(_TICK_S)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        result = await coro
    finally:
        done.set()
        await task
    return result, ticks


def _blocking(result: Any) -> Any:
    def fn(*_a: Any, **_k: Any) -> Any:
        time.sleep(_BLOCK_S)
        return result

    return fn


_MIN_TICKS = 10  # 0.5 s / 0.02 s = 25 when the loop is free


@pytest.mark.asyncio
async def test_solver_runs_off_the_event_loop() -> None:
    from app.agents.orchestrator import Extraction, solver_dispatch_node
    from app.api.schemas import SolveVrpInput

    params = SolveVrpInput(
        locations=[
            {"id": "D", "x": 0, "y": 0, "demand": 0},
            {"id": "A", "x": 1, "y": 1, "demand": 2},
        ],
        num_vehicles=1,
        vehicle_capacity=10,
        depot_index=0,
    )
    settings = MagicMock()
    settings.human_approval_cost_threshold = 10_000.0
    state = {
        "messages": [{"role": "user", "content": "route trucks"}],
        "intent": "vrp_route",
        "human_approval_required": False,
        "error": None,
    }
    with (
        patch(
            "app.agents.orchestrator._extract_solver_params",
            new=AsyncMock(return_value=Extraction(value=params)),
        ),
        patch("app.agents.orchestrator.get_settings", return_value=settings),
        patch(
            "app.agents.orchestrator.solve_vrp",
            side_effect=_blocking({"status": "OPTIMAL", "total_distance": 3.0}),
        ),
    ):
        out, ticks = await _ticks_while(solver_dispatch_node(state))
    assert out["solver_output"]["status"] == "OPTIMAL"
    assert ticks >= _MIN_TICKS


@pytest.mark.asyncio
async def test_query_embedding_and_rerank_run_off_the_event_loop() -> None:
    from app.rag import retriever

    embedder = MagicMock()
    embedder.encode = _blocking(MagicMock(tolist=lambda: [0.1, 0.2]))
    settings = MagicMock()
    settings.rag_config = {}
    docs = [{"chunk_id": 1, "chunk_text": "x"}]
    with (
        patch.object(retriever, "_get_embedder", return_value=embedder),
        patch.object(retriever, "get_settings", return_value=settings),
        patch.object(retriever, "_pgvector_search", new=AsyncMock(return_value=docs)),
        patch.object(retriever, "_load_bm25_corpus", new=AsyncMock(return_value=([], None))),
        patch.object(retriever, "rerank", side_effect=_blocking(docs)),
    ):
        out, ticks = await _ticks_while(retriever._hybrid_retrieve("q", None, 5))
    assert out == docs
    # Two blocking stages of 0.5 s each: a free loop ticks ~50 times.
    assert ticks >= 2 * _MIN_TICKS


def test_dead_celery_worker_image_is_gone() -> None:
    from pathlib import Path

    docker = Path(__file__).resolve().parents[3] / "docker"
    assert not (docker / "Dockerfile.worker").exists()
