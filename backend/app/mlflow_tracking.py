"""Opt-in MLflow integration: request tracing and evaluation-run logging.

Everything here is a no-op unless ``MLFLOW_TRACKING_URI`` is set (``.env`` or
environment) *and* the ``mlflow`` package is importable — the same strict
opt-in contract as the DSPy classifier. An unreachable tracking server is
logged and never takes the API down.

    Tracing      ``mlflow.langchain.autolog()`` records one trace per
                 orchestrator run: graph nodes, LLM calls, retrievers, tools.
    Evaluation   ``log_eval_run()`` stores an eval script's parameters and
                 metrics as an MLflow run, so results are comparable over time.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

_state = {"configured": False}


def _configure() -> Any | None:
    """Point MLflow at the configured server; return the module, or None if disabled."""
    settings = get_settings()
    uri = settings.mlflow_tracking_uri.strip()
    if not uri:
        return None
    try:
        import mlflow
    except ImportError:
        logger.warning("MLFLOW_TRACKING_URI is set but mlflow is not installed — MLflow disabled.")
        return None
    if not _state["configured"]:
        mlflow.set_tracking_uri(uri)
        try:
            mlflow.set_experiment(settings.mlflow_experiment_name)
        except Exception as exc:  # server down / unreachable — keep serving
            logger.warning("MLflow server at %s is not reachable (%s) — MLflow disabled.", uri, exc)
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
    # inline keeps the active span in context inside async nodes, so the manual
    # synthesis_context span nests in the request trace instead of starting its
    # own trace (verified against MLflow 3.18 with LangGraph ainvoke).
    autolog(run_tracer_inline=True)
    logger.info("MLflow tracing enabled → %s", get_settings().mlflow_tracking_uri)
    return True


def log_eval_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
) -> str | None:
    """Record one evaluation run. Returns the MLflow run id, or None when disabled."""
    mlflow = _configure()
    if mlflow is None:
        return None
    try:
        with mlflow.start_run(run_name=run_name, tags=tags) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            return str(run.info.run_id)
    except Exception as exc:
        logger.warning("Could not log eval run %r to MLflow: %s", run_name, exc)
        return None


def record_synthesis_context(query: str, documents: list[tuple[str, str]]) -> None:
    """Record exactly what the synthesis LLM was given as a RETRIEVER span.

    MLflow's RetrievalGroundedness judge reads the last RETRIEVER span in a
    trace. The CRAG retriever is custom code that autologging does not see,
    and it returns more chunks than synthesis receives, so the span is
    emitted here: groundedness is then judged against the solver output, KG
    records and contract excerpt the answer was actually written from.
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
