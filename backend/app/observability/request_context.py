"""Request-level traces: one root span per chat request or HiTL resume (blueprint WP3).

``traced_request`` opens the root span, tags the trace with its session, user
and client request id, and publishes a ``RequestContext`` in a ContextVar so
code deeper in the call (the orchestrator, the HiTL record writer) can read
the session, user and root span without touching MLflow internals. The trace
id must come from the request's own root span: ``mlflow.get_last_active_trace_id``
is process-wide and wrong under concurrent WebSocket requests.

All helpers are no-ops when MLflow is disabled, and never raise.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from app.observability import spans, versioning

logger = logging.getLogger(__name__)

ANONYMOUS_USER = "public:anonymous"


@dataclass(frozen=True)
class RequestContext:
    session_id: str
    user: str
    client_request_id: str | None = None
    trace_id: str | None = None
    root_span_id: str | None = None


_CURRENT: ContextVar[RequestContext | None] = ContextVar("erp_request_context", default=None)


def current() -> RequestContext | None:
    """The context of the request being served, or None outside a request."""
    return _CURRENT.get()


def update_trace(**kwargs: Any) -> None:
    """``mlflow.update_current_trace`` when tracing is on; otherwise nothing."""
    if not spans.enabled():
        return
    try:
        import mlflow

        mlflow.update_current_trace(**{k: v for k, v in kwargs.items() if v is not None})
    except Exception as exc:
        logger.debug("update_current_trace failed: %s", exc)


def set_tags(**tags: str) -> None:
    """Set string tags on the current trace (no-op when disabled)."""
    update_trace(tags={k: str(v) for k, v in tags.items()})


def mark_degraded(marker: str) -> None:
    """Record that a fallback ran: ``degraded`` on the current span and the trace.

    A successful fallback is not evidence that every child step succeeded, so
    it is written down deliberately. Never changes application behaviour.
    """
    if not spans.enabled():
        return
    try:
        import mlflow

        active = mlflow.get_current_active_span()
        if active is not None:
            active.set_attribute("degraded", marker)
    except Exception as exc:
        logger.debug("could not mark span degraded: %s", exc)
    set_tags(degraded=marker)


def make_link(trace_id: str | None, span_id: str | None) -> Any | None:
    """An MLflow span ``Link`` to another trace's span, or None."""
    if not (spans.enabled() and trace_id and span_id):
        return None
    try:
        from mlflow.entities import Link

        # mypy: MLflow types Link via an abstract base (from_proto); it instantiates fine.
        return Link(trace_id=trace_id, span_id=span_id)  # type: ignore[abstract]
    except Exception as exc:
        logger.debug("could not build span link: %s", exc)
        return None


@contextmanager
def traced_request(
    name: str,
    *,
    inputs: dict[str, Any],
    session_id: str,
    user: str = ANONYMOUS_USER,
    client_request_id: str | None = None,
    metadata: dict[str, str] | None = None,
    tags: dict[str, str] | None = None,
    links: list[Any] | None = None,
) -> Iterator[tuple[Any, RequestContext]]:
    """Open the root span of one request and publish its ``RequestContext``."""
    with spans.request_span(name, inputs=inputs, links=[x for x in links or [] if x]) as root:
        ctx = RequestContext(
            session_id=session_id,
            user=user,
            client_request_id=client_request_id,
            trace_id=root.trace_id,
            root_span_id=root.span_id,
        )
        token = _CURRENT.set(ctx)
        try:
            update_trace(
                session_id=session_id,
                user=user,
                client_request_id=client_request_id,
                metadata={
                    **versioning.trace_metadata(),
                    **_prompt_metadata(),
                    **(metadata or {}),
                },
                tags=tags,
            )
            yield root, ctx
        finally:
            _CURRENT.reset(token)


def _prompt_metadata() -> dict[str, str]:
    """``app.prompt_versions``: registry versions serving this request (review F6).

    The LoggedModel is resolved once per process; this records what each trace
    actually used, which differs after an ``@production`` alias move.
    """
    try:
        from app import prompts

        versions = prompts.resolved_versions()
    except Exception:
        return {}
    return {"app.prompt_versions": json.dumps(versions, sort_keys=True)} if versions else {}


#: Tags every request trace starts with; the outcome overwrites them.
DEFAULT_TAGS: dict[str, str] = {
    "intent": "none",
    "route": "none",
    "solver_status": "none",
    "hitl": "none",
    "degraded": "none",
    "cached": "false",
}


def scope_user(tenant: str, role: str) -> str:
    """MLflow ``user`` for a verified scope: never a raw token, never an email."""
    return f"{tenant}:{role}"


def root_outputs(payload: dict[str, Any]) -> dict[str, Any]:
    """What the root span records as outputs; child spans hold the details."""
    return {
        "content": payload.get("content"),
        "intent": payload.get("intent"),
        "error": payload.get("error"),
    }


def error_marker(error: str | None) -> str:
    """Short, groupable form of a response ``error`` for the ``degraded`` tag."""
    if not error:
        return "none"
    return error.split(":", 1)[0].strip()[:64] or "error"
