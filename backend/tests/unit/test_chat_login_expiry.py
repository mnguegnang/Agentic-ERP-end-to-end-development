"""An open chat ends when its login expires (review 2026-12-26)."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from app.api import routes_chat
from app.api.schemas import WsResponse
from app.config import get_settings
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


def _token(seconds: float) -> str:
    claims = {"sub": "ana", "role": "analyst", "tenant": "acme", "exp": int(time.time() + seconds)}
    return jwt.encode(claims, get_settings().jwt_secret_key, algorithm="HS256")


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(routes_chat.router)
    return TestClient(app)


def _cache() -> MagicMock:
    return MagicMock(get=AsyncMock(return_value=None), set=AsyncMock())


def test_idle_chat_is_closed_when_the_login_expires(client: TestClient) -> None:
    started = time.monotonic()
    with client.websocket_connect(f"/ws/chat?token={_token(2)}") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4401
    assert time.monotonic() - started < 5


def test_running_answer_is_delivered_before_the_chat_closes(client: TestClient) -> None:
    async def _slow(query: str) -> WsResponse:
        await asyncio.sleep(3)
        return WsResponse(role="assistant", content="done")

    with (
        patch.object(routes_chat, "run_orchestrator", new=_slow),
        patch.object(routes_chat, "get_semantic_cache", return_value=_cache()),
        client.websocket_connect(f"/ws/chat?token={_token(2)}") as ws,
    ):
        ws.send_json({"role": "user", "content": "q"})
        assert ws.receive_json()["content"] == "done"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4401


def test_valid_login_keeps_answering(client: TestClient) -> None:
    async def _fast(query: str) -> Any:
        return WsResponse(role="assistant", content=f"re: {query}")

    with (
        patch.object(routes_chat, "run_orchestrator", new=_fast),
        patch.object(routes_chat, "get_semantic_cache", return_value=_cache()),
        client.websocket_connect(f"/ws/chat?token={_token(600)}") as ws,
    ):
        for text in ("a", "b"):
            ws.send_json({"role": "user", "content": text})
            assert ws.receive_json()["content"] == f"re: {text}"
