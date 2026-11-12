"""WebSocket chat endpoint — wired to the Stage 4 LangGraph orchestrator (Blueprint §4.1)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.agents.orchestrator import run_orchestrator
from app.api.schemas import WsMessage, WsResponse
from app.cache.semantic_cache import PUBLIC_SCOPE, CacheScope, get_semantic_cache
from app.config import get_settings
from app.security.jwt_auth import decode_access_token

logger = logging.getLogger(__name__)

router = APIRouter()


def _is_cacheable(response: WsResponse) -> bool:
    """Only cache deterministic, low-stakes answers.

    Never cached:
      * approval-gated decisions (carry a live decision_id),
      * degraded/error responses (``error`` set — e.g. LLM outage fallbacks;
        caching those would replay stale template answers for the full TTL),
      * "unclear" classifications (clarification prompts, usually a symptom
        of the keyword fallback running during an LLM outage).
    """
    return (
        not response.human_approval_required
        and response.decision_id is None
        and response.error is None
        and response.intent != "unclear"
        and bool(response.content)
    )


def _stop_request(raw: str) -> tuple[bool, str | None]:
    """Return ``(is_stop, request_id)`` for a ``{"type": "stop"}`` control frame."""
    try:
        data = json.loads(raw)
    except ValueError:
        return False, None
    if not isinstance(data, dict) or data.get("type") != "stop":
        return False, None
    request_id = data.get("request_id")
    return True, request_id if isinstance(request_id, str) else None


def _with_request_id(payload: dict, request_id: str | None) -> dict:
    """Echo the client's request id so it can discard replies it no longer wants."""
    return payload if request_id is None else {**payload, "request_id": request_id}


def _timeout_reply(seconds: float) -> dict:
    return {
        "role": "assistant",
        "content": (
            f"The request did not finish within {seconds:g} seconds and was stopped. "
            "A backend service (language model, database or cache) is probably "
            "unreachable; please try again shortly."
        ),
        "error": "request_timeout",
    }


async def _answer(
    websocket: WebSocket,
    msg: WsMessage,
    turn_lock: asyncio.Lock,
    scope: CacheScope = PUBLIC_SCOPE,
) -> None:
    """Answer one user message. Runs as a task so a stop frame can cancel it.

    ``turn_lock`` keeps replies in arrival order when a client pipelines
    several messages on one connection.
    """
    async with turn_lock:
        try:
            cache = get_semantic_cache()
            cached = await cache.get(msg.content, scope=scope)
            if cached is not None:
                await websocket.send_json(_with_request_id(cached, msg.request_id))
                return

            deadline = get_settings().chat_request_timeout_s
            try:
                async with asyncio.timeout(deadline):
                    response = await run_orchestrator(msg.content)
            except TimeoutError:
                logger.warning("Chat request exceeded %ss: %r", deadline, msg.content)
                await websocket.send_json(
                    _with_request_id(_timeout_reply(deadline), msg.request_id)
                )
                return
            # Coerce any non-JSON-native values (UUID, datetime, Decimal…)
            # to strings so a single stray field can't crash the whole
            # response with "Object of type X is not JSON serializable".
            payload = json.loads(json.dumps(response.model_dump(), default=str))
            await websocket.send_json(_with_request_id(payload, msg.request_id))
            if _is_cacheable(response):
                await cache.set(msg.content, payload, scope=scope)
        except Exception as exc:
            logger.exception("Orchestrator error for query: %r", msg.content)
            await websocket.send_json(
                _with_request_id(
                    {"role": "assistant", "content": f"Internal error: {exc}"},
                    msg.request_id,
                )
            )


async def _cancel(tasks: list[asyncio.Task[None]]) -> None:
    """Cancel tasks and wait until they have actually unwound."""
    for task in tasks:
        task.cancel()
    for task in tasks:
        with contextlib.suppress(asyncio.CancelledError):
            await task


def _scope_from_token(token: str | None) -> CacheScope | None:
    """Cache scope for this connection: public without a token, else the
    verified token's (tenant, role). None means the token was rejected."""
    if not token:
        return PUBLIC_SCOPE
    try:
        return CacheScope.from_claims(decode_access_token(token))
    except Exception:
        return None


@router.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket) -> None:
    """Accept a WebSocket connection and route each user message through the
    Stage 4 LangGraph orchestrator (classify → kg/contract/solver → synthesize).

    Client → server:
        {"role": "user", "content": "...", "request_id": "<optional id>"}
        {"type": "stop", "request_id": "<optional id>"}   cancel that request
                                                            (no id: cancel all)
    Server → client:
        WsResponse JSON (role, content, intent, solver_result, rag_documents, ...)
        plus the echoed ``request_id`` when one was sent
        {"type": "stopped", "request_id": ...}             acknowledges a stop

    Stopping cancels the request at its next ``await``: no further LLM calls or
    graph nodes run and nothing is cached. A step already executing finishes
    in the background and its result is discarded.
    """
    await websocket.accept()
    scope = _scope_from_token(websocket.query_params.get("token"))
    if scope is None:
        # A bad token is refused, never downgraded to the anonymous scope.
        await websocket.close(code=4401, reason="invalid token")
        return
    turn_lock = asyncio.Lock()
    running: dict[asyncio.Task[None], str | None] = {}
    try:
        while True:
            raw = await websocket.receive_text()

            is_stop, stop_id = _stop_request(raw)
            if is_stop:
                await _cancel(
                    [t for t, rid in running.items() if stop_id is None or rid == stop_id]
                )
                await websocket.send_json({"type": "stopped", "request_id": stop_id})
                continue

            try:
                msg = WsMessage.model_validate_json(raw)
            except Exception:
                await websocket.send_json(
                    {
                        "role": "assistant",
                        "content": (
                            "Invalid message format. "
                            'Expected JSON {"role": "user", "content": "..."}.'
                        ),
                    }
                )
                continue

            task = asyncio.create_task(_answer(websocket, msg, turn_lock, scope))
            running[task] = msg.request_id
            task.add_done_callback(lambda t: running.pop(t, None))

    except WebSocketDisconnect:
        logger.debug("Client disconnected from /ws/chat")
    finally:
        # Nobody is left to read the answers — stop spending LLM quota on them.
        await _cancel(list(running))
