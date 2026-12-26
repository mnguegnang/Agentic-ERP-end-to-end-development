"""Opt-in MLflow setup: tracking-server connection, tracing, eval-run logging.

Everything here is a no-op unless ``MLFLOW_TRACKING_URI`` is set (``.env`` or
environment) *and* the ``mlflow`` package is importable. An unreachable or
misconfigured tracking server is logged and never takes the API down.

    Tracing      ``init_mlflow_tracing()`` turns on LangChain autologging: one
                 trace per orchestrator run with graph nodes and LLM calls.
    Evaluation   ``log_eval_run()`` stores an eval script's parameters and
                 metrics as an MLflow run.

``app.mlflow_tracking`` is an alias of this module, kept for old imports.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

_state = {"configured": False}

_HTTP_STATUS = re.compile(r"error code (\d{3})")


def _export_credentials(settings: Any) -> None:
    """Hand basic-auth credentials from .env to the MLflow client.

    The client reads ``MLFLOW_TRACKING_USERNAME``/``PASSWORD`` from
    ``os.environ`` only, and pydantic-settings does not export ``.env`` values,
    so a host-run process would otherwise trace into a 401. An explicit
    environment value wins.
    """
    for var, value in (
        ("MLFLOW_TRACKING_USERNAME", settings.mlflow_tracking_username),
        ("MLFLOW_TRACKING_PASSWORD", settings.mlflow_tracking_password),
    ):
        if isinstance(value, str) and value:
            os.environ.setdefault(var, value)


def _apply_client_env(settings: Any) -> None:
    """Production client defaults from config.yaml; explicit env values win (WP5)."""
    env = getattr(settings, "mlflow_client_env", None)
    if not isinstance(env, dict):
        return
    for var, value in env.items():
        os.environ.setdefault(str(var), str(value))


async def flush_traces(timeout_s: float = 5.0) -> None:
    """Flush queued async trace exports at shutdown, waiting at most ``timeout_s``.

    The flush runs in a daemon thread: a default-executor thread would be
    joined by the event loop's shutdown and make the bound meaningless.
    """
    if not _state["configured"]:
        return
    import asyncio
    import threading

    done = threading.Event()

    def _flush() -> None:
        try:
            import mlflow

            mlflow.flush_trace_async_logging()
        except Exception as exc:
            logger.warning("MLflow trace flush failed: %s", exc)
        finally:
            done.set()

    threading.Thread(target=_flush, name="mlflow-trace-flush", daemon=True).start()
    if not await asyncio.to_thread(done.wait, timeout_s):
        logger.warning(
            "MLflow trace flush did not finish within %ss; traces may be lost", timeout_s
        )


def _http_status(exc: BaseException) -> int | None:
    match = _HTTP_STATUS.search(str(exc))
    return int(match.group(1)) if match else None


def _warn_unavailable(uri: str, exc: BaseException) -> None:
    status = _http_status(exc)
    if status in (401, 403):
        logger.warning(
            "MLflow server at %s refused the client with HTTP %d — check "
            "MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD. MLflow disabled.",
            uri,
            status,
        )
    elif status is not None:
        logger.warning(
            "MLflow server at %s answered HTTP %d (%s) — MLflow disabled.", uri, status, exc
        )
    else:
        logger.warning("MLflow server at %s is not reachable (%s) — MLflow disabled.", uri, exc)


def _configure() -> Any | None:
    """Point MLflow at the configured server; return the module, or None if disabled."""
    settings = get_settings()
    uri = settings.mlflow_tracking_uri.strip()
    if not uri:
        return None
    _apply_client_env(settings)
    try:
        import mlflow
    except ImportError:
        logger.warning("MLFLOW_TRACKING_URI is set but mlflow is not installed — MLflow disabled.")
        return None
    if not _state["configured"]:
        _export_credentials(settings)
        mlflow.set_tracking_uri(uri)
        try:
            mlflow.set_experiment(settings.mlflow_experiment_name)
        except Exception as exc:  # server down, wrong credentials — keep serving
            _warn_unavailable(uri, exc)
            return None
        _state["configured"] = True
    return mlflow


def init_mlflow_tracing() -> bool:
    """Enable tracing of every LangGraph/LangChain call. Returns True when active.

    Blocking (it contacts the tracking server) — call it from a worker thread
    at startup, not on the event loop.
    """
    mlflow = _configure()
    if mlflow is None:
        return False
    from mlflow.langchain import autolog

    # LangGraph is traced through the LangChain integration. Running the tracer
    # inline keeps the active span in context inside async nodes, so manual
    # spans nest in the request trace instead of starting their own trace
    # (pinned by tests/integration/test_mlflow_trace_contract.py).
    autolog(run_tracer_inline=True)
    from app.observability import redaction

    # Redact secrets and PII before any span is exported (blueprint WP4, A4).
    redaction.install(get_settings())
    _activate_version()
    logger.info("MLflow tracing enabled → %s", get_settings().mlflow_tracking_uri)
    return True


def _activate_version() -> None:
    """Link traces to this code + config version (LoggedModel, blueprint WP6)."""
    from app.observability import versioning

    try:
        raw = get_settings().raw_config
    except Exception as exc:  # settings stubs in tests, unreadable config
        logger.debug("no config for version tracking: %s", exc)
        return
    if isinstance(raw, dict):
        from app import prompts

        # Resolve registry prompts first: their versions are part of the
        # config hash, and this is the one blocking load (worker thread).
        versioning.activate_app_version(raw, prompts.refresh_all())


def log_eval_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    children: list[tuple[str, dict[str, float]]] | None = None,
) -> str | None:
    """Record one evaluation run. Returns the MLflow run id, or None when disabled.

    ``children`` (name, metrics) become nested runs, e.g. one per CV fold.
    """
    mlflow = _configure()
    if mlflow is None:
        return None
    try:
        with mlflow.start_run(run_name=run_name, tags=tags) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            for child_name, child_metrics in children or []:
                with mlflow.start_run(run_name=child_name, nested=True):
                    mlflow.log_metrics(child_metrics)
            return str(run.info.run_id)
    except Exception as exc:
        logger.warning("Could not log eval run %r to MLflow: %s", run_name, exc)
        return None


def record_synthesis_context(query: str, documents: list[tuple[str, str]]) -> None:
    """Record exactly what the synthesis LLM was given as a RETRIEVER span.

    MLflow's RAG judges (RetrievalGroundedness and friends) score every
    top-level RETRIEVER span in a trace separately, so this must stay the only
    RETRIEVER span: the CRAG and KG spans are TOOL spans. It holds the solver
    output, KG records and contract excerpt the answer was actually written
    from, which is narrower than the retrieved set.
    No-op unless MLflow tracing is configured; never raises.
    """
    if not _state["configured"]:
        return
    try:
        import mlflow
        from mlflow.entities import SpanType

        with mlflow.start_span(name="synthesis_context", span_type=SpanType.RETRIEVER) as span:
            span.set_inputs({"query": query})
            span.set_outputs(
                [
                    {"page_content": text, "metadata": {"doc_uri": source}}
                    for source, text in documents
                ]
            )
    except Exception as exc:
        logger.debug("could not record synthesis context span: %s", exc)
