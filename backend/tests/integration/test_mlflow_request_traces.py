"""Request-level traces, sessions and HiTL linkage (MLflow blueprint WP3, criterion A1).

Real temp MLflow store; LLMs, Neo4j, CRAG, Redis and the cache faked. Every
chat request must produce exactly 1 trace rooted at ``chat_request`` (cache
hits and timeouts included) whose id is the one sent to the client, and an
approval must produce 1 ``hitl_resume`` trace linked to the paused request.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

mlflow = pytest.importorskip("mlflow")

from app.agents.orchestrator import resume_orchestrator, run_orchestrator  # noqa: E402
from app.api import routes_chat  # noqa: E402
from app.api.schemas import WsMessage  # noqa: E402
from app.cache.semantic_cache import CacheScope  # noqa: E402
from app.security.principal import Principal  # noqa: E402
from mlflow.tracing.constant import TraceMetadataKey  # noqa: E402

from tests.integration.test_mlflow_trace_contract import (  # noqa: E402
    _in_own_task,
    _llm,
    _patched,
    _traces,
)

pytestmark = pytest.mark.mlflow

_SCOPE = CacheScope(tenant="acme", role="manager")
_CALLER = Principal("mgr", "manager", "acme")


class _Socket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)


def _cache(hit: dict | None = None) -> MagicMock:
    cache = MagicMock()
    cache.get = AsyncMock(return_value=hit)
    cache.set = AsyncMock()
    return cache


async def _ask(
    content: str,
    request_id: str,
    conversation_id: str | None = "conv-1",
    cache: MagicMock | None = None,
) -> dict:
    socket = _Socket()
    msg = WsMessage(content=content, request_id=request_id, conversation_id=conversation_id)
    with patch("app.api.routes_chat.get_semantic_cache", return_value=cache or _cache()):
        await _in_own_task(
            lambda: routes_chat._answer(socket, msg, asyncio.Lock(), _SCOPE, None, _CALLER)  # type: ignore[arg-type]
        )
    (payload,) = socket.sent
    return payload


def _root(trace: Any) -> Any:
    (root,) = [s for s in trace.data.spans if s.parent_id is None]
    return root


def _meta(trace: Any, key: str) -> str | None:
    return trace.info.request_metadata.get(key)


@pytest.mark.asyncio
async def test_chat_request_is_one_rooted_trace(tracing: str) -> None:
    with _patched(_llm("kg_query")):
        payload = await _ask("Which suppliers provide gears?", "req-1")

    (trace,) = _traces(tracing)
    root = _root(trace)
    assert (root.name, root.span_type) == ("chat_request", "AGENT")
    assert root.inputs == {"query": "Which suppliers provide gears?"}
    assert set(root.outputs) == {"content", "intent", "error"}
    assert any(s.name == "classify" for s in trace.data.spans)
    assert trace.info.client_request_id == "req-1"
    assert _meta(trace, TraceMetadataKey.TRACE_SESSION) == "conv-1"
    assert _meta(trace, TraceMetadataKey.TRACE_USER) == "acme:manager"
    tags = trace.info.tags
    assert tags["intent"] == "kg_query"
    assert tags["route"] == "kg_query"
    assert tags["cached"] == "false"
    assert tags["hitl"] == "none"
    assert tags["degraded"] == "none"
    assert payload["trace_id"] == trace.info.trace_id


@pytest.mark.asyncio
async def test_timeout_is_traced_as_error(tracing: str) -> None:
    async def _slow(query: str) -> None:
        await asyncio.sleep(2)

    settings = MagicMock(chat_request_timeout_s=0.1)
    with (
        patch("app.api.routes_chat.run_orchestrator", new=_slow),
        patch("app.api.routes_chat.get_settings", return_value=settings),
    ):
        payload = await _ask("slow question", "req-t")

    (trace,) = _traces(tracing)
    assert payload["error"] == "request_timeout"
    assert payload["trace_id"] == trace.info.trace_id
    assert trace.info.state == "ERROR"
    assert _root(trace).status.status_code == "ERROR"
    assert trace.info.tags["degraded"] == "request_timeout"


@pytest.mark.asyncio
async def test_parallel_requests_get_their_own_trace_ids(tracing: str) -> None:
    with _patched(_llm("kg_query")):
        first, second = await asyncio.gather(
            _ask("Which suppliers provide gears?", "req-a", "conv-a"),
            _ask("Which suppliers provide bolts?", "req-b", "conv-b"),
        )

    traces = _traces(tracing)
    assert len(traces) == 2
    by_request = {t.info.client_request_id: t.info.trace_id for t in traces}
    assert first["trace_id"] == by_request["req-a"]
    assert second["trace_id"] == by_request["req-b"]
    assert first["trace_id"] != second["trace_id"]


@pytest.mark.asyncio
async def test_cache_hit_is_traced_with_a_fresh_trace_id(tracing: str) -> None:
    cached = {"role": "assistant", "content": "cached answer", "trace_id": "tr-old"}
    payload = await _ask("Which suppliers provide gears?", "req-c", cache=_cache(hit=cached))

    (trace,) = _traces(tracing)
    assert payload["content"] == "cached answer"
    assert payload["trace_id"] == trace.info.trace_id != "tr-old"
    assert trace.info.tags["cached"] == "true"
    assert _root(trace).name == "chat_request"


@pytest.mark.asyncio
async def test_direct_call_opens_its_own_root(tracing: str) -> None:
    with _patched(_llm("kg_query")):
        response = await _in_own_task(lambda: run_orchestrator("Which suppliers provide gears?"))

    (trace,) = _traces(tracing)
    assert _root(trace).name == "chat_request"
    assert response.trace_id == trace.info.trace_id
    assert _meta(trace, TraceMetadataKey.TRACE_SESSION)
    assert trace.info.tags["intent"] == "kg_query"


@pytest.mark.asyncio
async def test_hitl_resume_is_linked_to_the_paused_request(tracing: str) -> None:
    llm = _llm("mcnf_solve", mcnf_cost=300.0)
    with _patched(llm, human_approval_cost_threshold=1_000.0):
        paused = await _ask("Route 50 units at unit cost 300, cost no object.", "req-h", "conv-h")
        decision_id = paused["decision_id"]
        assert paused["human_approval_required"] is True

        from app.agents import orchestrator

        setex = orchestrator._get_redis().setex
        record = json.loads(setex.call_args.args[2])
        resumed = await _in_own_task(
            lambda: resume_orchestrator(
                decision_id, approved=True, approved_by="mgr", origin=record
            )
        )
    assert resumed is not None and resumed.error is None

    first, second = _traces(tracing)
    assert record["trace_id"] == first.info.trace_id == paused["trace_id"]
    assert record["root_span_id"] == _root(first).span_id
    assert record["session_id"] == "conv-h"
    assert record["user"] == "acme:manager"

    root = _root(second)
    assert root.name == "hitl_resume"
    assert resumed.trace_id == second.info.trace_id
    assert _meta(second, TraceMetadataKey.TRACE_SESSION) == "conv-h"
    assert _meta(second, TraceMetadataKey.TRACE_USER) == "acme:manager"
    assert _meta(second, "hitl.original_trace_id") == first.info.trace_id
    assert _meta(first, "hitl.decision_id") == decision_id
    assert _meta(second, "hitl.decision_id") == decision_id
    assert first.info.tags["hitl"] == "pending"
    assert second.info.tags["hitl"] == "approved"
    links = [(lk.trace_id, lk.span_id) for lk in root.links]
    assert links == [(first.info.trace_id, _root(first).span_id)]


@pytest.mark.asyncio
async def test_classifier_fallback_is_marked_degraded(tracing: str) -> None:
    down = AsyncMock(side_effect=RuntimeError("LLM endpoint retired"))
    with _patched(_llm("kg_query")), patch("app.agents.orchestrator.llm_classify_intent", new=down):
        await _ask("Which suppliers provide gears?", "req-d")

    (trace,) = _traces(tracing)
    (classify,) = [s for s in trace.data.spans if s.name == "classify"]
    assert classify.attributes.get("degraded") == "intent_keyword_fallback"
    assert trace.info.tags["degraded"] != "none"
