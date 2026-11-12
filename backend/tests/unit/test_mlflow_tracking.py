"""MLflow integration is strict opt-in and must never break the app (mlflow faked)."""

from __future__ import annotations

import sys
import types
from typing import Any
from unittest.mock import MagicMock

import pytest
from app import mlflow_tracking


def _settings(uri: str) -> MagicMock:
    s = MagicMock()
    s.mlflow_tracking_uri = uri
    s.mlflow_experiment_name = "test-exp"
    return s


@pytest.fixture()
def fake_mlflow(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fake = MagicMock(name="mlflow")
    fake.__spec__ = None
    langchain = types.ModuleType("mlflow.langchain")
    langchain.autolog = MagicMock()  # type: ignore[attr-defined]
    fake.langchain = langchain
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setitem(sys.modules, "mlflow.langchain", langchain)
    monkeypatch.setitem(mlflow_tracking._state, "configured", False)
    return fake


def _use(monkeypatch: pytest.MonkeyPatch, uri: str) -> None:
    monkeypatch.setattr(mlflow_tracking, "get_settings", lambda: _settings(uri))


def test_disabled_when_uri_unset(monkeypatch: pytest.MonkeyPatch, fake_mlflow: MagicMock) -> None:
    _use(monkeypatch, "")
    assert mlflow_tracking.init_mlflow_tracing() is False
    assert mlflow_tracking.log_eval_run("r", {"a": 1}, {"m": 1.0}) is None
    fake_mlflow.set_tracking_uri.assert_not_called()
    fake_mlflow.langchain.autolog.assert_not_called()


def test_disabled_when_mlflow_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    _use(monkeypatch, "http://mlflow:5000")
    monkeypatch.setitem(sys.modules, "mlflow", None)  # makes `import mlflow` raise ImportError
    assert mlflow_tracking.init_mlflow_tracing() is False
    assert mlflow_tracking.log_eval_run("r", {}, {}) is None


def test_tracing_enabled_when_configured(
    monkeypatch: pytest.MonkeyPatch, fake_mlflow: MagicMock
) -> None:
    _use(monkeypatch, "http://mlflow:5000")
    assert mlflow_tracking.init_mlflow_tracing() is True
    fake_mlflow.set_tracking_uri.assert_called_once_with("http://mlflow:5000")
    fake_mlflow.set_experiment.assert_called_once_with("test-exp")
    # Inline tracer: manual spans inside async LangGraph nodes nest in the trace.
    fake_mlflow.langchain.autolog.assert_called_once_with(run_tracer_inline=True)


def test_unreachable_server_disables_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, fake_mlflow: MagicMock
) -> None:
    _use(monkeypatch, "http://mlflow:5000")
    fake_mlflow.set_experiment.side_effect = ConnectionError("refused")
    assert mlflow_tracking.init_mlflow_tracing() is False
    fake_mlflow.langchain.autolog.assert_not_called()


def test_log_eval_run_records_params_metrics_and_tags(
    monkeypatch: pytest.MonkeyPatch, fake_mlflow: MagicMock
) -> None:
    _use(monkeypatch, "http://mlflow:5000")
    run: Any = fake_mlflow.start_run.return_value.__enter__.return_value
    run.info.run_id = "abc123"
    run_id = mlflow_tracking.log_eval_run(
        "cv", {"folds": 5}, {"acc": 0.99}, tags={"partial": "false"}
    )
    assert run_id == "abc123"
    fake_mlflow.start_run.assert_called_once_with(run_name="cv", tags={"partial": "false"})
    fake_mlflow.log_params.assert_called_once_with({"folds": 5})
    fake_mlflow.log_metrics.assert_called_once_with({"acc": 0.99})


def test_log_eval_run_swallows_logging_failure(
    monkeypatch: pytest.MonkeyPatch, fake_mlflow: MagicMock
) -> None:
    _use(monkeypatch, "http://mlflow:5000")
    fake_mlflow.log_metrics.side_effect = RuntimeError("boom")
    assert mlflow_tracking.log_eval_run("cv", {}, {"acc": 1.0}) is None
