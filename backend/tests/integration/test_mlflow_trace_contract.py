"""MLflow trace-shape contract (MLflow blueprint WP0, kill criterion K1).

LangChain autologging runs here on ``langchain 0.3.13``, below the range
MLflow 3.18 tests it against (F1). These tests pin the trace shape every later
work package reads: one trace per graph invocation, one span per graph node,
at least one LLM span where an LLM is called, and ``synthesis_context`` as the
only RETRIEVER span, nested under ``synthesize``.

A real local MLflow store (temp SQLite) is used; LLMs, Neo4j, CRAG and Redis
are faked. The synthesis LLM is a real ``FakeListChatModel`` so autologging
has a LangChain chat model to see (a bare ``MagicMock`` yields no LLM span and
the test would pass on node spans alone).

Each invocation runs in its own ``asyncio`` task: with ``run_tracer_inline``
sequential invocations in one coroutine can merge into a single trace.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

mlflow = pytest.importorskip("mlflow")

from app import mlflow_tracking  # noqa: E402
from app.agents.orchestrator import resume_orchestrator, run_orchestrator  # noqa: E402
from langchain_core.language_models.fake_chat_models import (  # noqa: E402
    FakeListChatModel,
)
from mlflow.entities import SpanType  # noqa: E402

from tests.integration.test_e2e_smoke import (  # noqa: E402
    _make_orchestrator_llm,
    _mcnf_params,
    _mock_settings,
    _patch_all,
)

pytestmark = pytest.mark.mlflow

_LLM_TYPES = {SpanType.CHAT_MODEL, SpanType.LLM}


def _llm(intent: str, mcnf_cost: float = 5.0) -> MagicMock:
    """Orchestrator LLM stub whose synthesis call is a real LangChain chat model."""
    llm = _make_orchestrator_llm(intent=intent, mcnf_params=_mcnf_params(mcnf_cost))
    # 2 responses: the answer, plus one spare should numeric grounding regenerate.
    fake = FakeListChatModel(responses=["Here is the answer.", "Here is the answer."])
    llm.ainvoke = fake.ainvoke
    return llm


@contextlib.contextmanager
def _patched(llm: MagicMock, **settings_kwargs: Any) -> Iterator[None]:
    settings = _mock_settings(**settings_kwargs)
    redis = MagicMock()
    redis.setex = AsyncMock(return_value=True)
    with contextlib.ExitStack() as stack:
        for p in _patch_all(orchestrator_llm=llm, settings=settings):
            stack.enter_context(p)
        stack.enter_context(patch("app.agents.orchestrator._get_redis", return_value=redis))
        stack.enter_context(patch("app.agents.llm_fallback.make_fallback_llm", return_value=None))
        # The compiled DSPy classifier would otherwise make a real network call
        # (litellm) whenever dspy and the artifact are present.
        stack.enter_context(
            patch("app.agents.dspy_classifier.classify", new=AsyncMock(return_value=None))
        )
        yield


async def _in_own_task(factory: Callable[[], Awaitable[Any]]) -> Any:
    return await asyncio.create_task(factory())  # type: ignore[arg-type]


def _traces(experiment_id: str) -> list[Any]:
    mlflow.flush_trace_async_logging()
    traces = mlflow.search_traces(
        locations=[experiment_id],
        return_type="list",
        include_spans=True,
        order_by=["timestamp_ms ASC"],
    )
    return list(traces)


def _names(trace: Any) -> list[str]:
    return [s.name for s in trace.data.spans]


def _by_name(trace: Any, name: str) -> Any:
    matches = [s for s in trace.data.spans if s.name == name]
    assert len(matches) == 1, f"expected 1 span {name!r}, got {_names(trace)}"
    return matches[0]


def _is_descendant(trace: Any, child: Any, ancestor: Any) -> bool:
    by_id = {s.span_id: s for s in trace.data.spans}
    parent_id = child.parent_id
    while parent_id is not None:
        if parent_id == ancestor.span_id:
            return True
        parent_id = by_id[parent_id].parent_id if parent_id in by_id else None
    return False


def _assert_synthesis_shape(trace: Any) -> None:
    synth = _by_name(trace, "synthesize")
    ctx = _by_name(trace, "synthesis_context")
    assert _is_descendant(trace, ctx, synth), "synthesis_context must nest under synthesize"
    retrievers = [s for s in trace.data.spans if s.span_type == SpanType.RETRIEVER]
    assert [s.name for s in retrievers] == ["synthesis_context"]
    llm_spans = [s for s in trace.data.spans if s.span_type in _LLM_TYPES]
    assert llm_spans, f"no LLM span in trace: {_names(trace)}"
    assert any(_is_descendant(trace, s, synth) for s in llm_spans)


@pytest.mark.asyncio
async def test_kg_query_is_one_complete_trace(tracing: str) -> None:
    with _patched(_llm("kg_query")):
        result = await _in_own_task(lambda: run_orchestrator("Which suppliers provide gears?"))
    assert result.error is None, result.error

    traces = _traces(tracing)
    assert len(traces) == 1, [_names(t) for t in traces]
    names = _names(traces[0])
    for node in ("classify", "kg_agent", "solver_dispatch", "synthesize"):
        assert node in names, f"{node} missing from {names}"
    _assert_synthesis_shape(traces[0])


@pytest.mark.asyncio
async def test_contract_query_is_one_complete_trace(tracing: str) -> None:
    with _patched(_llm("contract_query")):
        result = await _in_own_task(lambda: run_orchestrator("Find delivery penalty clauses."))
    assert result.error is None, result.error

    traces = _traces(tracing)
    assert len(traces) == 1, [_names(t) for t in traces]
    names = _names(traces[0])
    for node in ("classify", "contract_agent", "synthesize"):
        assert node in names, f"{node} missing from {names}"
    _assert_synthesis_shape(traces[0])


@pytest.mark.asyncio
async def test_low_cost_mcnf_is_one_complete_trace(tracing: str) -> None:
    with _patched(_llm("mcnf_solve", mcnf_cost=5.0)):
        result = await _in_own_task(
            lambda: run_orchestrator("Route 50 units at unit cost 5 and least cost.")
        )
    assert result.error is None, result.error
    assert result.human_approval_required is False

    traces = _traces(tracing)
    assert len(traces) == 1, [_names(t) for t in traces]
    names = _names(traces[0])
    for node in ("classify", "solver_dispatch", "synthesize"):
        assert node in names, f"{node} missing from {names}"
    _assert_synthesis_shape(traces[0])


@pytest.mark.asyncio
async def test_hitl_pause_and_resume_are_two_traces(tracing: str) -> None:
    llm = _llm("mcnf_solve", mcnf_cost=300.0)
    with _patched(llm, human_approval_cost_threshold=1_000.0):
        paused = await _in_own_task(
            lambda: run_orchestrator("Route 50 units at unit cost 300, cost no object.")
        )
        assert paused.human_approval_required is True
        assert paused.decision_id
        decision_id = paused.decision_id
        resumed = await _in_own_task(
            lambda: resume_orchestrator(decision_id, approved=True, approved_by="mgr")
        )
    assert resumed is not None and resumed.error is None

    traces = _traces(tracing)
    assert len(traces) == 2, [_names(t) for t in traces]
    pause_names = _names(traces[0])
    assert "solver_dispatch" in pause_names
    assert "synthesize" not in pause_names, "a paused run must synthesise nothing"
    assert "synthesize" in _names(traces[1])
    _assert_synthesis_shape(traces[1])
