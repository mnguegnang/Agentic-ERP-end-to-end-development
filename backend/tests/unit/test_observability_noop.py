"""Observability package: disabled paths are true no-ops (MLflow blueprint WP1, WP2).

With MLflow disabled every span helper yields a no-op object with the LiveSpan
methods the app calls, and importing the package never imports ``mlflow``.
Also covers WP1's two silent-failure guards in ``_configure``: credentials in
``.env`` reach the MLflow client for host-run processes, and an auth failure
logs one WARNING naming the HTTP status.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from app import mlflow_tracking
from app.observability import mlflow_setup, spans

_BACKEND = Path(__file__).resolve().parents[2]


def test_legacy_module_is_the_setup_module() -> None:
    # Patches on app.mlflow_tracking must reach the code that runs.
    assert mlflow_tracking is mlflow_setup


@pytest.mark.parametrize("helper", [spans.request_span, spans.tool_span, spans.retriever_span])
def test_helpers_yield_noop_when_disabled(monkeypatch: pytest.MonkeyPatch, helper: Any) -> None:
    monkeypatch.setitem(mlflow_setup._state, "configured", False)
    assert spans.enabled() is False
    with helper("x", inputs={"q": 1}) as span:
        span.set_inputs({"a": 1})
        span.set_outputs({"b": 2})
        span.set_attribute("k", "v")
        span.set_attributes({"k": "v"})
        span.set_status("ERROR")
        assert span.trace_id is None
        assert span.span_id is None


def test_noop_span_does_not_swallow_app_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(mlflow_setup._state, "configured", False)
    with pytest.raises(ValueError):
        with spans.tool_span("x"):
            raise ValueError("app error must propagate")


def test_disabled_package_never_imports_mlflow() -> None:
    code = textwrap.dedent("""
        import sys
        from app.observability import spans, mlflow_setup
        import app.mlflow_tracking
        assert mlflow_setup.init_mlflow_tracing() is False
        with spans.request_span("chat_request", inputs={"query": "q"}) as s:
            s.set_outputs({"content": "a"})
        with spans.tool_span("t") as s:
            pass
        assert "mlflow" not in sys.modules, "mlflow imported while disabled"
        print("OK")
        """)
    env = {**os.environ, "MLFLOW_TRACKING_URI": "", "PYTHONPATH": str(_BACKEND)}
    proc = subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-c", code],
        cwd=_BACKEND.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().endswith("OK")


# --- WP1 guards in _configure ------------------------------------------------


def _settings(**kw: Any) -> MagicMock:
    s = MagicMock()
    s.mlflow_tracking_uri = kw.get("uri", "http://mlflow:5000")
    s.mlflow_experiment_name = "exp"
    s.mlflow_tracking_username = kw.get("user", "")
    s.mlflow_tracking_password = kw.get("password", "")
    return s


@pytest.fixture()
def fake_mlflow(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fake = MagicMock(name="mlflow")
    fake.__spec__ = None
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setitem(mlflow_setup._state, "configured", False)
    return fake


def test_dotenv_credentials_reach_the_client(
    monkeypatch: pytest.MonkeyPatch, fake_mlflow: MagicMock
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)
    monkeypatch.setattr(
        mlflow_setup, "get_settings", lambda: _settings(user="api", password="pw-from-dotenv")
    )
    assert mlflow_setup._configure() is fake_mlflow
    assert os.environ["MLFLOW_TRACKING_USERNAME"] == "api"
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "pw-from-dotenv"  # noqa: S105


def test_explicit_environment_credentials_win(
    monkeypatch: pytest.MonkeyPatch, fake_mlflow: MagicMock
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "from-env")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "env-pw")
    monkeypatch.setattr(
        mlflow_setup, "get_settings", lambda: _settings(user="api", password="other")
    )
    mlflow_setup._configure()
    assert os.environ["MLFLOW_TRACKING_USERNAME"] == "from-env"
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "env-pw"  # noqa: S105


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_logs_one_warning_with_status(
    monkeypatch: pytest.MonkeyPatch,
    fake_mlflow: MagicMock,
    caplog: pytest.LogCaptureFixture,
    status: int,
) -> None:
    monkeypatch.setattr(mlflow_setup, "get_settings", lambda: _settings())
    fake_mlflow.set_experiment.side_effect = Exception(
        "API request to endpoint /api/2.0/mlflow/experiments/get-by-name failed with "
        f"error code {status} != 200. Response body: 'You are not authenticated.'"
    )
    with caplog.at_level(logging.WARNING, logger=mlflow_setup.logger.name):
        assert mlflow_setup.init_mlflow_tracing() is False
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert f"HTTP {status}" in msg
    assert "MLFLOW_TRACKING_USERNAME" in msg


def test_unreachable_server_warning_has_no_status(
    monkeypatch: pytest.MonkeyPatch,
    fake_mlflow: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(mlflow_setup, "get_settings", lambda: _settings())
    fake_mlflow.set_experiment.side_effect = ConnectionError("Connection refused")
    with caplog.at_level(logging.WARNING, logger=mlflow_setup.logger.name):
        assert mlflow_setup.init_mlflow_tracing() is False
    (record,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "not reachable" in record.getMessage()
    assert "HTTP" not in record.getMessage()


# --- WP5: production client settings ----------------------------------------


def test_client_env_defaults_applied_and_explicit_env_wins(
    monkeypatch: pytest.MonkeyPatch, fake_mlflow: MagicMock
) -> None:
    s = _settings()
    s.mlflow_client_env = {
        "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "true",
        "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2",
    }
    monkeypatch.delenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", raising=False)
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "5")
    monkeypatch.setattr(mlflow_setup, "get_settings", lambda: s)
    mlflow_setup._configure()
    assert os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] == "true"
    assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "5"


def test_config_yaml_defines_bounded_client_settings() -> None:
    from app.config import get_settings

    env = get_settings().mlflow_client_env
    assert env["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] == "true"
    assert int(env["MLFLOW_HTTP_REQUEST_MAX_RETRIES"]) <= 2
    assert int(env["MLFLOW_HTTP_REQUEST_TIMEOUT"]) <= 5
    assert float(env["MLFLOW_TRACE_SAMPLING_RATIO"]) == 1.0


def test_flush_on_shutdown_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import time

    monkeypatch.setitem(mlflow_setup._state, "configured", True)
    fake = MagicMock()
    fake.flush_trace_async_logging.side_effect = lambda: time.sleep(5)
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    start = time.perf_counter()
    asyncio.run(mlflow_setup.flush_traces(timeout_s=0.2))  # must not raise
    assert time.perf_counter() - start < 2.0
    fake.flush_trace_async_logging.assert_called_once()
