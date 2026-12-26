"""Span helpers that cost nothing when MLflow is off and never fail a request.

Each helper is a context manager. With tracing disabled it yields ``NOOP_SPAN``
and never imports ``mlflow``. With tracing enabled it opens an MLflow span and
yields a ``SafeSpan``: the same methods, but an MLflow error inside them is
logged and swallowed. Exceptions raised by the application inside the block
are recorded on the span by MLflow and then propagate unchanged.

Use these only for work LangChain autologging cannot see (blueprint WP4) and
for the request boundary (WP3); never wrap an autologged LLM call again.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from app.observability import mlflow_setup

logger = logging.getLogger(__name__)


def enabled() -> bool:
    """True once ``init_mlflow_tracing``/``_configure`` connected to a server."""
    return bool(mlflow_setup._state["configured"])


class _NoOpSpan:
    """Stand-in for ``mlflow.entities.LiveSpan`` when tracing is off."""

    trace_id: str | None = None
    span_id: str | None = None
    raw: Any = None

    def set_inputs(self, inputs: Any) -> None:
        return None

    def set_outputs(self, outputs: Any) -> None:
        return None

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        return None

    def set_status(self, status: Any) -> None:
        return None


NOOP_SPAN = _NoOpSpan()


class SafeSpan:
    """Wraps a LiveSpan; MLflow errors in setters are logged, not raised."""

    __slots__ = ("raw",)

    def __init__(self, raw: Any) -> None:
        self.raw = raw

    @property
    def trace_id(self) -> str | None:
        return getattr(self.raw, "trace_id", None)

    @property
    def span_id(self) -> str | None:
        return getattr(self.raw, "span_id", None)

    def _call(self, method: str, *args: Any) -> None:
        try:
            getattr(self.raw, method)(*args)
        except Exception as exc:
            logger.debug("span.%s failed: %s", method, exc)

    def set_inputs(self, inputs: Any) -> None:
        self._call("set_inputs", inputs)

    def set_outputs(self, outputs: Any) -> None:
        self._call("set_outputs", outputs)

    def set_attribute(self, key: str, value: Any) -> None:
        self._call("set_attribute", key, value)

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        self._call("set_attributes", attributes)

    def set_status(self, status: Any) -> None:
        self._call("set_status", status)


@contextmanager
def span(
    name: str,
    span_type: str,
    *,
    inputs: Any = None,
    attributes: dict[str, Any] | None = None,
    links: list[Any] | None = None,
) -> Iterator[SafeSpan | _NoOpSpan]:
    """Open an MLflow span of ``span_type`` (a ``SpanType`` value, e.g. "TOOL")."""
    if not enabled():
        yield NOOP_SPAN
        return
    try:
        import mlflow

        kwargs: dict[str, Any] = {"name": name, "span_type": span_type}
        if attributes:
            kwargs["attributes"] = attributes
        if links:
            kwargs["links"] = links
        manager = mlflow.start_span(**kwargs)
        live = manager.__enter__()
    except Exception as exc:
        logger.debug("could not open span %r: %s", name, exc)
        yield NOOP_SPAN
        return

    safe = SafeSpan(live)
    if inputs is not None:
        safe.set_inputs(inputs)
    try:
        yield safe
    except BaseException as exc:
        _close(manager, name, type(exc), exc, exc.__traceback__)
        raise
    _close(manager, name, None, None, None)


def _close(manager: Any, name: str, *exc_info: Any) -> None:
    try:
        manager.__exit__(*exc_info)
    except Exception as exc:
        logger.debug("could not close span %r: %s", name, exc)


def request_span(name: str, **kwargs: Any) -> Any:
    """Root span of one chat request or HiTL resume (type AGENT)."""
    return span(name, "AGENT", **kwargs)


def tool_span(name: str, **kwargs: Any) -> Any:
    """Deterministic work autologging cannot see: solvers, KG, cache (type TOOL)."""
    return span(name, "TOOL", **kwargs)


def retriever_span(name: str, **kwargs: Any) -> Any:
    """RETRIEVER span. RAG judges score each one: keep 1 per trace (WP4)."""
    return span(name, "RETRIEVER", **kwargs)


_CAP = 20


def cap_lists(value: Any, limit: int = _CAP) -> Any:
    """Copy of ``value`` with every list longer than ``limit`` cut to ``limit``.

    A dict key whose list was cut gains ``<key>_omitted`` with the dropped
    count, so span payloads stay small (solver outputs can hold one point per
    period per echelon) without hiding that data was left out.
    """
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(item, list | tuple) and len(item) > limit:
                out[key] = [cap_lists(x, limit) for x in item[:limit]]
                out[f"{key}_omitted"] = len(item) - limit
            else:
                out[key] = cap_lists(item, limit)
        return out
    if isinstance(value, list | tuple):
        return [cap_lists(x, limit) for x in value[:limit]]
    return value


def set_current_attribute(key: str, value: Any) -> None:
    """Set an attribute on the active MLflow span, if tracing is on."""
    if not enabled():
        return
    try:
        import mlflow

        active = mlflow.get_current_active_span()
        if active is not None:
            active.set_attribute(key, value)
    except Exception as exc:
        logger.debug("could not set %s on active span: %s", key, exc)
