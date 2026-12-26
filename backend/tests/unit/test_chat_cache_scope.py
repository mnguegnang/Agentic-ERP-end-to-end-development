"""The chat socket passes a (tenant, role) cache scope taken from a verified JWT."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from app.api import routes_chat
from app.api.schemas import WsResponse
from app.cache.semantic_cache import PUBLIC_SCOPE, CacheScope
from app.security.jwt_auth import create_access_token
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


class _RecordingCache:
    def __init__(self) -> None:
        self.get_scopes: list[CacheScope] = []
        self.set_scopes: list[CacheScope] = []

    async def get(self, query: str, scope: CacheScope = PUBLIC_SCOPE) -> None:
        self.get_scopes.append(scope)
        return None

    async def set(self, query: str, payload: dict, scope: CacheScope = PUBLIC_SCOPE) -> None:
        self.set_scopes.append(scope)


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, _RecordingCache]:
    cache = _RecordingCache()

    async def orchestrator(query: str) -> WsResponse:
        return WsResponse(content="ok", intent="kg_query")

    monkeypatch.setattr(routes_chat, "run_orchestrator", orchestrator)
    monkeypatch.setattr(routes_chat, "get_semantic_cache", lambda: cache)
    app = FastAPI()
    app.include_router(routes_chat.router)
    return TestClient(app), cache


def _ask(tc: TestClient, path: str) -> dict[str, Any]:
    with tc.websocket_connect(path) as ws:
        ws.send_json({"role": "user", "content": "show suppliers"})
        return ws.receive_json()


def test_anonymous_connection_is_refused_by_default(client: tuple) -> None:
    tc, cache = client
    with pytest.raises(WebSocketDisconnect) as info:
        _ask(tc, "/ws/chat")
    assert info.value.code == 4401
    assert cache.get_scopes == []


def test_anonymous_connection_uses_public_scope_when_login_is_off(
    client: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    tc, cache = client
    settings = MagicMock(require_login=False, chat_request_timeout_s=5)
    monkeypatch.setattr(routes_chat, "get_settings", lambda: settings)
    _ask(tc, "/ws/chat")
    assert cache.get_scopes == [PUBLIC_SCOPE]
    assert cache.set_scopes == [PUBLIC_SCOPE]


def test_token_role_becomes_the_cache_scope(client: tuple) -> None:
    tc, cache = client
    token = create_access_token("alice", "analyst")
    _ask(tc, f"/ws/chat?token={token}")
    assert cache.get_scopes == [CacheScope("default", "analyst")]


def test_invalid_token_is_refused_not_downgraded(client: tuple) -> None:
    tc, cache = client
    with pytest.raises(WebSocketDisconnect) as info:
        _ask(tc, "/ws/chat?token=not-a-jwt")
    assert info.value.code == 4401
    assert cache.get_scopes == []
