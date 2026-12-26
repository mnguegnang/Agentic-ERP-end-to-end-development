"""DSPy intent-classifier lifecycle in the MLflow registry (blueprint WP11)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

mlflow = pytest.importorskip("mlflow")
pytest.importorskip("dspy")

from app.agents import dspy_classifier, dspy_registry  # noqa: E402
from app.api.schemas import VALID_INTENTS  # noqa: E402
from app.observability import mlflow_setup  # noqa: E402

pytestmark = pytest.mark.mlflow


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("dspy").experiment_id
    monkeypatch.setitem(mlflow_setup._state, "configured", True)
    monkeypatch.setattr(dspy_classifier, "_LOADED", None)
    mlflow.clear_active_model()  # an active model id from another store breaks log_metrics
    try:
        yield exp
    finally:
        dspy_classifier._LOADED = None
        mlflow.clear_active_model()
        mlflow.set_tracking_uri(previous)


def _register() -> str:
    version = dspy_registry.log_compiled(dspy_classifier.build_program(), llm="haiku")
    assert version is not None
    return version


def test_log_compiled_tags_the_version(store: str) -> None:
    version = _register()
    mv = mlflow.MlflowClient().get_model_version(dspy_registry.MODEL_NAME, version)
    assert mv.tags["llm"] == "haiku"
    assert set(json.loads(mv.tags["labels"])) == set(VALID_INTENTS)
    assert mv.tags["label_set_sha"] == dspy_registry.label_set_sha(VALID_INTENTS)
    assert not mlflow.MlflowClient().get_registered_model(dspy_registry.MODEL_NAME).aliases


def test_promote_refuses_a_stale_label_set(store: str) -> None:
    version = _register()
    stale = sorted(set(VALID_INTENTS) - {"out_of_scope_or_help"})
    mlflow.MlflowClient().set_model_version_tag(
        dspy_registry.MODEL_NAME, version, "labels", json.dumps(stale)
    )
    assert dspy_registry.promote(version) == 1
    assert not mlflow.MlflowClient().get_registered_model(dspy_registry.MODEL_NAME).aliases


def test_promote_then_load_champion(store: str) -> None:
    version = _register()
    assert dspy_registry.promote(version) == 0
    program = dspy_registry.load_champion()
    assert program is not None and hasattr(program, "forward")


def test_load_champion_without_alias_is_none(store: str) -> None:
    _register()
    assert dspy_registry.load_champion() is None


def test_runtime_prefers_registry_then_falls_back(store: str, tmp_path: Path) -> None:
    lm = MagicMock()
    with (
        patch.object(dspy_classifier, "_classifier_source", return_value="registry"),
        patch.object(dspy_classifier, "make_lm", return_value=lm),
        patch.object(dspy_classifier, "ARTIFACT_PATH", tmp_path / "missing.json"),
    ):
        assert dspy_classifier._load_compiled() is None  # no champion, no file → zero-shot
        dspy_classifier._LOADED = None
        dspy_registry.promote(_register())
        loaded = dspy_classifier._load_compiled()
    assert loaded is not None and loaded[1] is lm


def test_file_source_never_touches_registry(store: str, tmp_path: Path) -> None:
    with (
        patch.object(dspy_classifier, "_classifier_source", return_value="file"),
        patch.object(dspy_registry, "load_champion") as champion,
        patch.object(dspy_classifier, "ARTIFACT_PATH", tmp_path / "missing.json"),
    ):
        assert dspy_classifier._load_compiled() is None
    champion.assert_not_called()


def test_compile_run_records_params_metrics_and_status(
    store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pin configuration: _configure() otherwise reads the ambient settings/.env.
    monkeypatch.setattr(mlflow_setup, "_configure", lambda: mlflow)
    assert dspy_registry.start_compile_run({"llm": "gpt", "auto": "light", "train_size": 80})
    dspy_registry.log_compile_metrics(91.0, 99.0)
    run_id = mlflow.active_run().info.run_id
    dspy_registry.end_compile_run("FINISHED")
    run = mlflow.get_run(run_id)
    assert run.info.run_name == "intent-compile-gpt-light"
    assert run.data.params["train_size"] == "80"
    assert run.data.metrics["dev_accuracy_compiled"] == 99.0
    assert run.info.status == "FINISHED"
    mlflow.dspy.autolog(disable=True)


def test_compile_run_is_skipped_when_mlflow_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlflow_setup, "_configure", lambda: None)
    assert dspy_registry.start_compile_run({"llm": "gpt"}) is False
