"""MLflow as the source and sink of the DPO pipeline (MLflow blueprint WP12).

Preference data from MLflow traces instead of LangSmith runs. Each trace
becomes the run dict ``prepare_dataset._is_preferred`` already understands:

* prompt       = the root span's ``query`` input
* tool_used    = the ``solver.<fn>`` span the request ran (finding F9: the
                 orchestrator never sets ``WsResponse.tool_used``, so the
                 LangSmith builder found 0 pairs on real traffic)
* error        = the root ``degraded`` tag when not ``none``
* feedback     = ``user_rating`` and ``manager_approval`` HUMAN assessments,
                 averaged as ``feedback_stats.user_score.avg`` (True = 1.0)

Traces whose query appears in an eval set are dropped (blueprint §2).
Training-side helpers (``report_to``, adapter registration, gate metrics) are
no-ops unless ``MLFLOW_TRACKING_URI`` is set.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger(__name__)

ADAPTER_MODEL = "erp-tool-caller-dpo"
_FEEDBACK = ("user_rating", "manager_approval")


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def trace_to_run(trace: Any) -> dict[str, Any] | None:
    """Run dict for ``_is_preferred``, or None for a trace with no query."""
    spans = list(trace.data.spans)
    roots = [s for s in spans if s.parent_id is None]
    if not roots:
        return None
    root = roots[0]
    query = (root.inputs or {}).get("query") if isinstance(root.inputs, dict) else None
    if not query:
        return None
    outputs = root.outputs if isinstance(root.outputs, dict) else {}
    tags = trace.info.tags or {}
    solvers = [s.name.removeprefix("solver.") for s in spans if s.name.startswith("solver.")]
    scores = [
        1.0 if a.feedback.value else 0.0
        for a in trace.info.assessments or []
        if a.name in _FEEDBACK and getattr(a, "feedback", None) is not None
    ]
    degraded = tags.get("degraded", "none")
    return {
        "trace_id": trace.info.trace_id,
        "inputs": {"query": query},
        "outputs": {
            "content": outputs.get("content") or "",
            "intent": tags.get("intent") or outputs.get("intent"),
            "solver_result": (
                {"status": tags.get("solver_status", "")}
                if tags.get("solver_status") not in (None, "none")
                else {}
            ),
            "tool_used": solvers[0] if solvers else None,
        },
        "error": None if degraded == "none" else degraded,
        "feedback_stats": {"user_score": {"avg": sum(scores) / len(scores)}} if scores else {},
    }


def runs_from_traces(traces: Iterable[Any], eval_queries: Iterable[str]) -> list[dict[str, Any]]:
    """Convert traces, dropping any whose query is in an eval set."""
    banned = {_norm(q) for q in eval_queries}
    runs: list[dict[str, Any]] = []
    dropped = 0
    for trace in traces:
        run = trace_to_run(trace)
        if run is None:
            continue
        if _norm(run["inputs"]["query"]) in banned:
            dropped += 1
            continue
        runs.append(run)
    logger.info("%d trace(s) usable; %d dropped as eval-set queries", len(runs), dropped)
    return runs


def eval_queries_from_mlflow() -> list[str]:
    """Queries of every dataset tagged ``role=eval`` on the tracking server."""
    from mlflow.genai import datasets

    queries: list[str] = []
    for ds in datasets.search_datasets():
        if (ds.tags or {}).get("role") == "eval":
            df = ds.to_df()
            queries += [str((row or {}).get("query", "")) for row in df["inputs"]]
    return queries


def fetch_mlflow_runs(max_traces: int = 20000) -> list[dict[str, Any]]:
    import mlflow

    traces = mlflow.search_traces(
        filter_string="tags.solver_status != 'none'", return_type="list", max_results=max_traces
    )
    return runs_from_traces(traces, eval_queries_from_mlflow())


# --- training side ------------------------------------------------------------


def report_to() -> list[str]:
    """Hugging Face ``report_to``: MLflow when a tracking URI is configured."""
    return ["mlflow"] if os.environ.get("MLFLOW_TRACKING_URI") else ["none"]


def start_training_tracking() -> bool:
    """System metrics + experiment default; True when MLflow is on."""
    if report_to() == ["none"]:
        return False
    import mlflow

    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "agentic-erp-dpo")
    mlflow.enable_system_metrics_logging()
    return True


def log_adapter(output_dir: str, base_model: str, train_dataset: Any) -> str | None:
    """Log the dataset as run input and register the LoRA adapter (no alias)."""
    if report_to() == ["none"]:
        return None
    import mlflow

    try:
        mlflow.log_input(mlflow.data.from_huggingface(train_dataset, name="dpo-train"))
        info = mlflow.transformers.log_model(
            transformers_model=output_dir,
            name="adapter",
            task="text-generation",
            registered_model_name=ADAPTER_MODEL,
            metadata={"base_model": base_model},
        )
        return str(info.registered_model_version)
    except Exception as exc:
        logger.warning("could not log the adapter to MLflow: %s", exc)
        return None


def log_gate_results(run_id: str | None, results: dict[str, Any], version: str | None) -> None:
    """Gate metrics on the training run; tag the registered version passed/failed."""
    if not run_id or report_to() == ["none"]:
        return
    import mlflow

    client = mlflow.MlflowClient()
    for key, value in results.items():
        if isinstance(value, bool):
            client.log_metric(run_id, key, float(value))
        elif isinstance(value, int | float):
            client.log_metric(run_id, key, float(value))
    if version:
        status = "passed" if results.get("all_gates_passed") else "failed"
        client.set_model_version_tag(ADAPTER_MODEL, version, "gates", status)
