"""WebSocket chat endpoint — wired to the Stage 4 LangGraph orchestrator (Blueprint §4.1)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.agents.approval import plan_cost
from app.agents.orchestrator import run_orchestrator
from app.api.schemas import WsMessage, WsResponse
from app.cache.semantic_cache import PUBLIC_SCOPE, CacheScope, get_semantic_cache
from app.config import get_settings
from app.observability import request_context as rc
from app.observability.spans import tool_span
from app.security.jwt_auth import decode_access_token
from app.security.principal import ANONYMOUS, Principal, acting_as

logger = logging.getLogger(__name__)

router = APIRouter()


def _is_cacheable(response: WsResponse) -> bool:
    """Only cache deterministic, low-stakes answers.

    Never cached:
      * approval-gated decisions (carry a live decision_id),
      * plans that cost money: a cache hit skips the solver step that adds the
        plan to the caller's running total, so it would bypass the approval limit,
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
        and not plan_cost(response.solver_result or {})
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
    session_id: str | None = None,
    principal: Principal = ANONYMOUS,
) -> None:
    """Answer one user message. Runs as a task so a stop frame can cancel it.

    ``turn_lock`` keeps replies in arrival order when a client pipelines
    several messages on one connection. Every answer, including cache hits,
    timeouts and errors, is one MLflow trace rooted at ``chat_request`` (when
    MLflow is enabled); its id is sent as ``trace_id``.
    """
    async with turn_lock:
        with rc.traced_request(
            "chat_request",
            inputs={"query": msg.content},
            session_id=msg.conversation_id or session_id or str(uuid.uuid4()),
            user=rc.scope_user(scope.tenant, scope.role),
            client_request_id=msg.request_id,
            tags=rc.DEFAULT_TAGS,
        ) as (root, _ctx):
            with acting_as(principal):
                await _respond(websocket, msg, scope, root)


async def _respond(websocket: WebSocket, msg: WsMessage, scope: CacheScope, root: Any) -> None:
    async def send(payload: dict) -> None:
        payload = {**payload, "trace_id": root.trace_id}
        root.set_outputs(rc.root_outputs(payload))
        await websocket.send_json(_with_request_id(payload, msg.request_id))

    try:
        cache = get_semantic_cache()
        with tool_span(
            "semantic_cache.lookup", inputs={"scope": rc.scope_user(scope.tenant, scope.role)}
        ) as lookup:
            cached = await cache.get(msg.content, scope=scope)
            lookup.set_outputs({"hit": cached is not None})
            if cached is None:
                lookup.set_attribute("cache.level", "miss")
                rc.update_trace(metadata={"cache.level": "miss"})
        if cached is not None:
            # A cached payload carries the trace id of the request that
            # computed it; send() replaces it with this request's id.
            rc.set_tags(cached="true", intent=str(cached.get("intent") or "none"))
            await send(cached)
            return

        deadline = get_settings().chat_request_timeout_s
        try:
            async with asyncio.timeout(deadline):
                response = await run_orchestrator(msg.content)
        except TimeoutError:
            logger.warning("Chat request exceeded %ss: %r", deadline, msg.content)
            root.set_status("ERROR")
            rc.set_tags(degraded="request_timeout")
            await send(_timeout_reply(deadline))
            return
        # Coerce any non-JSON-native values (UUID, datetime, Decimal…)
        # to strings so a single stray field can't crash the whole
        # response with "Object of type X is not JSON serializable".
        payload = json.loads(json.dumps(response.model_dump(), default=str))
        await send(payload)
        if _is_cacheable(response):
            await cache.set(msg.content, payload, scope=scope)
    except Exception as exc:
        logger.exception("Orchestrator error for query: %r", msg.content)
        root.set_status("ERROR")
        rc.set_tags(degraded="internal_error")
        await send({"role": "assistant", "content": f"Internal error: {exc}"})


async def _cancel(tasks: list[asyncio.Task[None]]) -> None:
    """Cancel tasks and wait until they have actually unwound."""
    for task in tasks:
        task.cancel()
    for task in tasks:
        with contextlib.suppress(asyncio.CancelledError):
            await task


def _identify(token: str | None) -> tuple[Principal, CacheScope, float | None] | None:
    """Caller, cache scope and login expiry (Unix time) of this connection.

    None means "refuse it".

    Without a token the connection is refused, unless ``auth.require_login`` is
    off; then it gets the viewer role and the public cache scope.
    """
    if not token:
        return None if get_settings().require_login else (ANONYMOUS, PUBLIC_SCOPE, None)
    try:
        claims = decode_access_token(token)
        expires = float(claims["exp"]) if "exp" in claims else None
        return Principal.from_claims(claims), CacheScope.from_claims(claims), expires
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

    When the login token expires the server takes no new message, finishes the
    running answers and closes with code 4401.
    """
    await websocket.accept()
    identity = _identify(websocket.query_params.get("token"))
    if identity is None:
        # A bad token is refused, never downgraded to the anonymous scope.
        await websocket.close(code=4401, reason="login required")
        return
    principal, scope, expires = identity
    turn_lock = asyncio.Lock()
    # MLflow session when the client sends no conversation_id.
    connection_session = str(uuid.uuid4())
    running: dict[asyncio.Task[None], str | None] = {}
    try:
        while True:
            try:
                # Wall clock, read again for each message, so a suspended host
                # cannot stretch the login.
                left = None if expires is None else expires - time.time()
                raw = await asyncio.wait_for(websocket.receive_text(), left)
            except TimeoutError:
                # Questions asked in time are still answered: a plan may already
                # count towards the approval limit or wait for a decision.
                if running:
                    await asyncio.wait(list(running), timeout=get_settings().chat_request_timeout_s)
                await websocket.close(code=4401, reason="login expired")
                return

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

            task = asyncio.create_task(
                _answer(websocket, msg, turn_lock, scope, connection_session, principal)
            )
            running[task] = msg.request_id
            task.add_done_callback(lambda t: running.pop(t, None))

    except WebSocketDisconnect:
        logger.debug("Client disconnected from /ws/chat")
    finally:
        # Nobody is left to read the answers — stop spending LLM quota on them.
        await _cancel(list(running))
