"""MLflow observability: setup, span helpers (and, per the MLflow blueprint,
redaction, versioning and feedback). Every entry point is a no-op unless
``MLFLOW_TRACKING_URI`` is set and ``mlflow`` imports."""

from app.observability.mlflow_setup import (
    init_mlflow_tracing,
    log_eval_run,
    record_synthesis_context,
)
from app.observability.spans import enabled, request_span, retriever_span, span, tool_span

__all__ = [
    "enabled",
    "init_mlflow_tracing",
    "log_eval_run",
    "record_synthesis_context",
    "request_span",
    "retriever_span",
    "span",
    "tool_span",
]
