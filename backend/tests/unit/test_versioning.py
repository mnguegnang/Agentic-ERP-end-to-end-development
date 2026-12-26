"""Application version tracking as an MLflow LoggedModel (MLflow blueprint WP6).

Real temp MLflow store for everything that is MLflow's own behaviour.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

mlflow = pytest.importorskip("mlflow")

from app.observability import versioning  # noqa: E402
from app.rag.topk import effective_top_k  # noqa: E402

pytestmark = pytest.mark.mlflow


class _Settings:
    def __init__(self, **rag: Any) -> None:
        self.yaml = {
            "llm": {"model": "gpt-4o-mini", "temperature": 0.0},
            "agent": {"intent_confidence_threshold": 0.7},
            "rag": {"top_k": 5, **rag},
            "solvers": {"timeout_s": 30},
            "cache": {"ttl_seconds": 3600, "similarity_threshold": 0.95},
            "app": {"name": "ignored"},
        }


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # SQLite stores default the artifact root to ./mlruns in the CWD.
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("versioning").experiment_id
    monkeypatch.setenv("APP_GIT_SHA", "abc1234")
    monkeypatch.delenv("MLFLOW_GIT_VERSIONING", raising=False)
    versioning.reset()
    try:
        yield exp
    finally:
        mlflow.clear_active_model()
        versioning.reset()
        mlflow.set_tracking_uri(previous)


def test_effective_top_k_reads_the_keys_the_retriever_reads() -> None:
    # F10: config.yaml names dense_top_k/bm25_top_k; the retriever reads
    # top_k_dense/top_k_sparse and falls back to 2 * top_k.
    assert effective_top_k({"dense_top_k": 20, "bm25_top_k": 20}, top_k=5) == (10, 10)
    assert effective_top_k({"top_k_dense": 7, "top_k_sparse": 3}, top_k=5) == (7, 3)


def test_effective_settings_select_sections_and_record_effective_top_k() -> None:
    eff = versioning.effective_settings(_Settings(dense_top_k=20).yaml)
    assert set(eff) == {"llm", "agent", "rag", "solvers", "cache"}
    assert eff["cache"] == {"ttl_seconds": 3600}
    assert eff["rag"]["effective_dense_top_k"] == 10
    assert eff["rag"]["effective_sparse_top_k"] == 10


def test_config_hash_is_stable_and_sensitive() -> None:
    a = versioning.config_hash(versioning.effective_settings(_Settings().yaml))
    b = versioning.config_hash(versioning.effective_settings(_Settings().yaml))
    c = versioning.config_hash(versioning.effective_settings(_Settings(top_k_dense=3).yaml))
    assert a == b and a != c
    assert len(a) == 12 and int(a, 16) >= 0


def test_git_sha_prefers_build_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_GIT_SHA", "deadbee")
    assert versioning.git_sha() == "deadbee"
    monkeypatch.delenv("APP_GIT_SHA")
    monkeypatch.setattr(versioning, "_git", lambda *args: None)
    assert versioning.git_sha() == "unknown"
    outputs = {("rev-parse", "--short", "HEAD"): "1a2b3c4", ("status", "--porcelain"): " M x"}
    monkeypatch.setattr(versioning, "_git", lambda *args: outputs.get(args))
    assert versioning.git_sha() == "1a2b3c4-dirty"


def test_activate_creates_once_then_reuses(store: str) -> None:
    yaml = _Settings().yaml
    first = versioning.activate_app_version(yaml)
    versioning.reset()
    second = versioning.activate_app_version(yaml)
    assert first is not None and first == second
    assert mlflow.get_active_model_id() == first
    (model,) = mlflow.search_logged_models(output_format="list")
    assert model.tags["git_sha"] == "abc1234"
    assert model.params["rag.effective_dense_top_k"] == "10"


def test_concurrent_duplicates_resolve_to_the_oldest(store: str) -> None:
    yaml = _Settings().yaml
    tags = {
        "git_sha": "abc1234",
        "config_hash": versioning.config_hash(versioning.effective_settings(yaml)),
    }
    older = mlflow.create_external_model(name=versioning.MODEL_NAME, tags=tags).model_id
    time.sleep(0.01)
    mlflow.create_external_model(name=versioning.MODEL_NAME, tags=tags)
    assert versioning.activate_app_version(yaml) == older


def test_trace_metadata_and_trace_link(store: str) -> None:
    assert versioning.trace_metadata() == {}
    model_id = versioning.activate_app_version(_Settings().yaml)
    meta = versioning.trace_metadata()
    assert meta["app.git_sha"] == "abc1234"
    assert len(meta["app.config_hash"]) == 12

    with mlflow.start_span("probe"):
        pass
    mlflow.flush_trace_async_logging()
    (trace,) = mlflow.search_traces(locations=[store], return_type="list")
    assert trace.info.request_metadata.get("mlflow.modelId") == model_id


def test_activation_failure_is_swallowed(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlflow, "create_external_model", _raise)
    assert versioning.activate_app_version(_Settings().yaml) is None
    assert versioning.trace_metadata() == {}


def _raise(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("server rejected the model")


def test_request_traces_carry_the_app_version(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.observability import mlflow_setup, request_context

    monkeypatch.setitem(mlflow_setup._state, "configured", True)
    versioning.activate_app_version(_Settings().yaml)
    with request_context.traced_request("chat_request", inputs={"query": "q"}, session_id="s"):
        pass
    mlflow.flush_trace_async_logging()
    (trace,) = mlflow.search_traces(locations=[store], return_type="list")
    assert trace.info.request_metadata["app.git_sha"] == "abc1234"
    assert len(trace.info.request_metadata["app.config_hash"]) == 12
