"""Regression suite run with the MLflow pytest plugin (MLflow blueprint WP8).

    pytest -p mlflow.pytest.plugin backend/tests/regression

The plugin opens one MLflow run per session at session start, so the tracking
URI is set here at import time: a temp SQLite store unless the caller sets one
(CI uploads it on failure). Never writes ./mlruns into the repository.
"""

from __future__ import annotations

import os
import tempfile

if not os.environ.get("MLFLOW_TRACKING_URI"):
    _DIR = tempfile.mkdtemp(prefix="erp-regression-")
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{_DIR}/regression.db"
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def pytest_configure(config: object) -> None:
    """Pin the tracking URI before the plugin opens its session run."""
    import mlflow

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
