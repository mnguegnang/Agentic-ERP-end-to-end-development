"""Traces record the prompt versions that served them (review 2026-11-26, F6).

The app's LoggedModel is chosen once at start-up, and its config hash names the
prompt versions resolved then. The prompt cache refreshes every 300 s, so after
an ``@production`` alias move the API serves the new prompt while its traces
still link to a model naming the old one. Each trace now carries
``app.prompt_versions`` itself, and a version change is logged.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

mlflow = pytest.importorskip("mlflow")

from app import prompts  # noqa: E402
from app.observability import mlflow_setup  # noqa: E402
from app.observability import request_context as rc  # noqa: E402

pytestmark = pytest.mark.mlflow


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment("lineage")
    monkeypatch.setitem(mlflow_setup._state, "configured", True)
    prompts.reset()
    try:
        yield
    finally:
        prompts.reset()
        mlflow.set_tracking_uri(previous)


def _seed(name: str, version: int) -> None:
    with prompts._lock:
        prompts._cache[name] = prompts._Entry("t", version, time.monotonic())


def test_trace_metadata_names_the_prompt_versions_in_use(store: None) -> None:
    _seed("erp.synthesis.system", 3)
    with rc.traced_request("chat_request", inputs={"query": "q"}, session_id="s") as (root, _):
        trace_id = root.trace_id
    mlflow.flush_trace_async_logging()
    meta = mlflow.get_trace(trace_id).info.trace_metadata
    assert json.loads(meta["app.prompt_versions"]) == {"erp.synthesis.system": 3}


def test_alias_move_is_logged(store: None, monkeypatch: pytest.MonkeyPatch, caplog: Any) -> None:
    _seed("erp.synthesis.system", 1)
    monkeypatch.setattr(prompts, "_use_registry", lambda: True)
    monkeypatch.setattr(
        prompts,
        "_fetch",
        lambda spec: prompts._Entry(
            "t", 2 if spec.name == "erp.synthesis.system" else None, time.monotonic()
        ),
    )
    with caplog.at_level(logging.WARNING):
        prompts.refresh_all()
    assert "erp.synthesis.system" in caplog.text and "1 -> 2" in caplog.text
