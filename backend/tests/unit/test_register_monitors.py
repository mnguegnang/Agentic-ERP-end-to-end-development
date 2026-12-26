"""Automatic evaluation registration (MLflow blueprint WP10, decision D5)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

mlflow = pytest.importorskip("mlflow")

from scripts import register_monitors  # noqa: E402

pytestmark = pytest.mark.mlflow

CFG = {
    "judge_endpoint": "gateway:/erp-judge",
    "sample_rate": 0.1,
    "filter_string": "tags.intent = 'contract_query'",
    "min_kappa": 0.60,
}


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("monitors").experiment_id
    try:
        yield exp
    finally:
        mlflow.set_tracking_uri(previous)


def test_config_carries_decision_d5() -> None:
    cfg = register_monitors.monitor_config()
    assert cfg == CFG


def test_unvalidated_judge_is_never_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = MagicMock()
    fake.search_traces.return_value = []
    monkeypatch.setattr("app.observability.mlflow_setup._configure", lambda: fake)
    monkeypatch.setattr("sys.argv", ["register_monitors.py"])
    with patch.object(register_monitors, "start") as start:
        assert register_monitors.main() == 1
    start.assert_not_called()


def test_validated_judge_is_started_with_d5_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = MagicMock()
    monkeypatch.setattr("app.observability.mlflow_setup._configure", lambda: fake)
    monkeypatch.setattr("sys.argv", ["register_monitors.py"])
    with (
        patch.object(register_monitors, "judge_validated", return_value=True) as gate,
        patch.object(register_monitors, "start") as start,
    ):
        assert register_monitors.main() == 0
    assert gate.call_args.args[1] == 0.60
    assert start.call_args.args[0]["sample_rate"] == 0.1


def test_start_registers_then_updates(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import setup_gateway

    # The judge's endpoint must exist first: setup_gateway.py runs before this script.
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "test-passphrase-only-0123456789")
    setup_gateway.ensure_gateway(
        setup_gateway._store(), "fake-anthropic-key-for-tests", "claude-haiku-4-5-20251001", 5.0
    )
    first = register_monitors.start(CFG)
    assert first.sample_rate == 0.1
    assert first.filter_string == CFG["filter_string"]
    second = register_monitors.start({**CFG, "sample_rate": 0.5})
    assert second.sample_rate == 0.5
    register_monitors.stop()
    from mlflow.genai.scorers import get_scorer

    assert get_scorer(name=register_monitors.JUDGE_NAME).sample_rate == 0.0
