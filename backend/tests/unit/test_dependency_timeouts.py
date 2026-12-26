"""Bounded waits on every dependency (review 2026-11-12, "chatbot takes minutes").

Observed in the API log: with the Docker network down, one chat request waited
~3 min on a Redis connect (redis-py 5.2.1 has no connect timeout by default),
then 2 x 30 s on Neo4j (driver default connection_timeout=30 s). These tests
pin explicit, short timeouts and a per-request deadline.
"""

from __future__ import annotations

import ast
import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from app.api import routes_chat
from app.api.schemas import WsResponse
from app.config import get_settings
from fastapi import FastAPI
from starlette.testclient import TestClient

_APP = Path(__file__).resolve().parents[2] / "app"


def test_settings_expose_bounded_timeouts() -> None:
    s = get_settings()
    assert 0 < s.redis_connect_timeout_s <= 5
    assert 0 < s.redis_socket_timeout_s <= 10
    assert 0 < s.neo4j_connection_timeout_s <= 10
    assert 0 < s.neo4j_acquisition_timeout_s <= 20
    assert 0 < s.llm_timeout_s <= 120
    assert 0 <= s.llm_max_retries <= 2
    assert 0 < s.chat_request_timeout_s <= 300
    assert s.llm_request_kwargs == {"timeout": s.llm_timeout_s, "max_retries": s.llm_max_retries}


def test_semantic_cache_redis_client_has_timeouts() -> None:
    from app.cache import semantic_cache

    with patch.object(semantic_cache, "_CACHE", None):
        cache = semantic_cache.get_semantic_cache()
        kwargs = cache.redis.connection_pool.connection_kwargs
    s = get_settings()
    assert kwargs["socket_connect_timeout"] == s.redis_connect_timeout_s
    assert kwargs["socket_timeout"] == s.redis_socket_timeout_s


@pytest.mark.parametrize("module", ["app.agents.orchestrator", "app.api.routes_approve"])
def test_other_redis_clients_have_timeouts(module: str) -> None:
    import importlib

    mod = importlib.import_module(module)
    with patch.object(mod, "_REDIS", None):
        client = mod._get_redis()
    kwargs = client.connection_pool.connection_kwargs
    assert kwargs["socket_connect_timeout"] == get_settings().redis_connect_timeout_s


@pytest.mark.asyncio
async def test_neo4j_driver_has_short_connection_timeouts() -> None:
    from app.kg import client

    fake = MagicMock()
    with (
        patch.object(client, "_driver", None),
        patch.object(client.AsyncGraphDatabase, "driver", return_value=fake) as factory,
    ):
        await client.get_driver()
    kwargs = factory.call_args.kwargs
    s = get_settings()
    assert kwargs["connection_timeout"] == s.neo4j_connection_timeout_s
    assert kwargs["connection_acquisition_timeout"] == s.neo4j_acquisition_timeout_s


def _chat_openai_calls() -> list[tuple[str, ast.Call]]:
    calls = []
    for path in _APP.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                # Both client classes the app builds (decision D0: Haiku primary).
                and node.func.id in ("ChatOpenAI", "ChatAnthropic")
            ):
                calls.append((str(path.relative_to(_APP)), node))
    return calls


def test_every_chat_openai_client_is_bounded() -> None:
    calls = _chat_openai_calls()
    # llm_factory (gateway, Anthropic, OpenAI-compatible) + llm_fallback (Haiku).
    assert len(calls) >= 4
    unbounded = [
        f"{path}:{call.lineno}"
        for path, call in calls
        if not any(
            kw.arg is None and "llm_request_kwargs" in ast.unparse(kw.value) for kw in call.keywords
        )
    ]
    assert unbounded == []


def test_orchestrator_llm_carries_the_timeout() -> None:
    from app.agents.orchestrator import _make_llm

    llm = _make_llm()
    s = get_settings()
    # ChatAnthropic calls it default_request_timeout, ChatOpenAI request_timeout.
    timeout = getattr(llm, "default_request_timeout", None) or getattr(llm, "request_timeout")
    assert timeout == s.llm_timeout_s
    assert llm.max_retries == s.llm_max_retries


# ── per-request deadline on the chat socket ────────────────────────────────


class _NoCache:
    async def get(self, query: str, scope: Any = None) -> None:
        return None

    async def set(self, query: str, payload: dict, scope: Any = None) -> None:
        return None


def test_chat_request_past_deadline_gets_a_clear_reply(
    monkeypatch: pytest.MonkeyPatch, analyst_chat: str
) -> None:
    async def hung_orchestrator(query: str) -> WsResponse:
        await asyncio.sleep(30)
        return WsResponse(content="late", intent="kg_query")

    settings = MagicMock()
    settings.chat_request_timeout_s = 0.3
    monkeypatch.setattr(routes_chat, "run_orchestrator", hung_orchestrator)
    monkeypatch.setattr(routes_chat, "get_semantic_cache", lambda: _NoCache())
    monkeypatch.setattr(routes_chat, "get_settings", lambda: settings)
    app = FastAPI()
    app.include_router(routes_chat.router)
    with TestClient(app).websocket_connect(analyst_chat) as ws:
        t0 = time.monotonic()
        ws.send_json({"role": "user", "content": "anything", "request_id": "r1"})
        reply = ws.receive_json()
        elapsed = time.monotonic() - t0
    assert elapsed < 5
    assert reply["request_id"] == "r1"
    assert reply["error"] == "request_timeout"
    assert "did not finish" in reply["content"]
