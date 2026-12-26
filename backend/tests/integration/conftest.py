"""Shared fixtures for integration tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def tracing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Enable tracing into a temp SQLite store; restore everything afterwards.

    Yields the experiment id. Skips when mlflow is not installed.
    """
    # SQLite stores default the artifact root to ./mlruns in the CWD.
    monkeypatch.chdir(tmp_path)
    mlflow = pytest.importorskip("mlflow")
    from app import mlflow_tracking

    previous_uri = mlflow.get_tracking_uri()
    # set_experiment() keeps its choice in a module global and in the environment;
    # left in place, the next MLflow test looks for this experiment in its own store.
    fluent = mlflow.tracking.fluent
    monkeypatch.setattr(fluent, "_active_experiment_id", fluent._active_experiment_id)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "")
    monkeypatch.delenv("MLFLOW_EXPERIMENT_ID")
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    settings = MagicMock()
    settings.mlflow_tracking_uri = uri
    settings.mlflow_experiment_name = "trace-contract"
    mlflow_tracking._state["configured"] = False
    with patch("app.mlflow_tracking.get_settings", return_value=settings):
        assert mlflow_tracking.init_mlflow_tracing() is True
        try:
            yield mlflow.get_experiment_by_name("trace-contract").experiment_id
        finally:
            mlflow.langchain.autolog(disable=True)
            mlflow.tracing.configure(span_processors=[])
            mlflow_tracking._state["configured"] = False
            mlflow.set_tracking_uri(previous_uri)
