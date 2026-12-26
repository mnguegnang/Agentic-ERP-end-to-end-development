"""WebSocket stop / request-id protocol for /ws/chat (orchestrator and cache stubbed)."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest
from app.api import routes_chat
from app.api.schemas import WsResponse
from fastapi import FastAPI
from starlette.testclient import TestClient


class _NoCache:
    def __init__(self) -> None:
        self.stored: list[str] = []

    async def get(self, query: str, scope: Any = None) -> None:
        return None

    async def set(self, query: str, payload: dict[str, Any], scope: Any = None) -> None:
        self.stored.append(query)


@pytest.fixture()
def chat(monkeypatch: pytest.MonkeyPatch, analyst_chat: str) -> dict[str, Any]:
    """App with only the chat router; 'slow' queries block until cancelled."""
    state: dict[str, Any] = {"started": [], "cancelled": [], "finished": []}
    running = threading.Event()  # set once a slow request is inside the orchestrator
    state["running"] = running
    cache = _NoCache()

    async def fake_orchestrator(query: str) -> WsResponse:
        state["started"].append(query)
        try:
            if query.startswith("slow"):
                running.set()
                await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"].append(query)
            raise
        state["finished"].append(query)
        return WsResponse(content=f"answer to {query}", intent="kg_query")

    monkeypatch.setattr(routes_chat, "run_orchestrator", fake_orchestrator)
    monkeypatch.setattr(routes_chat, "get_semantic_cache", lambda: cache)
    app = FastAPI()
    app.include_router(routes_chat.router)
    state["client"] = TestClient(app)
    state["cache"] = cache
    state["path"] = analyst_chat
    return state


def test_reply_echoes_request_id(chat: dict[str, Any]) -> None:
    with chat["client"].websocket_connect(chat["path"]) as ws:
        ws.send_json({"role": "user", "content": "hello", "request_id": "r1"})
        reply = ws.receive_json()
    assert reply["content"] == "answer to hello"
    assert reply["request_id"] == "r1"


def test_reply_without_request_id_is_unchanged(chat: dict[str, Any]) -> None:
    with chat["client"].websocket_connect(chat["path"]) as ws:
        ws.send_json({"role": "user", "content": "hello"})
        reply = ws.receive_json()
    assert "request_id" not in reply


def test_stop_cancels_running_request(chat: dict[str, Any]) -> None:
    with chat["client"].websocket_connect(chat["path"]) as ws:
        ws.send_json({"role": "user", "content": "slow one", "request_id": "r1"})
        assert chat["running"].wait(5)
        ws.send_json({"type": "stop", "request_id": "r1"})
        assert ws.receive_json() == {"type": "stopped", "request_id": "r1"}

        # The connection stays usable and the stopped request never answers.
        ws.send_json({"role": "user", "content": "next", "request_id": "r2"})
        reply = ws.receive_json()
    assert reply["request_id"] == "r2"
    assert chat["cancelled"] == ["slow one"]
    assert chat["finished"] == ["next"]
    assert chat["cache"].stored == ["next"]  # a stopped request is never cached


def test_stop_with_other_id_leaves_request_running(chat: dict[str, Any]) -> None:
    with chat["client"].websocket_connect(chat["path"]) as ws:
        ws.send_json({"role": "user", "content": "slow one", "request_id": "r1"})
        assert chat["running"].wait(5)
        ws.send_json({"type": "stop", "request_id": "something-else"})
        assert ws.receive_json()["type"] == "stopped"
        assert chat["cancelled"] == []
        ws.send_json({"type": "stop"})  # no id: stop everything
        assert ws.receive_json() == {"type": "stopped", "request_id": None}
    assert chat["cancelled"] == ["slow one"]


def test_disconnect_cancels_running_request(chat: dict[str, Any]) -> None:
    with chat["client"].websocket_connect(chat["path"]) as ws:
        ws.send_json({"role": "user", "content": "slow one", "request_id": "r1"})
        assert chat["running"].wait(5)
    assert chat["cancelled"] == ["slow one"]


def test_pipelined_messages_answer_in_order(chat: dict[str, Any]) -> None:
    with chat["client"].websocket_connect(chat["path"]) as ws:
        for i in range(3):
            ws.send_json({"role": "user", "content": f"q{i}", "request_id": f"r{i}"})
        ids = [ws.receive_json()["request_id"] for _ in range(3)]
    assert ids == ["r0", "r1", "r2"]
