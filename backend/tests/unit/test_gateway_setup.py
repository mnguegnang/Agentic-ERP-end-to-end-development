"""AI Gateway setup against a real temp MLflow store (blueprint WP10, WP13)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

mlflow = pytest.importorskip("mlflow")

from scripts import setup_gateway  # noqa: E402

pytestmark = pytest.mark.mlflow
_KEY = "fake-anthropic-key-for-gateway-test"  # synthetic


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "test-passphrase-only-0123456789")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    try:
        yield setup_gateway._store()
    finally:
        mlflow.set_tracking_uri(previous)


def test_creates_endpoints_and_judge_budget_once(store: Any) -> None:
    first = setup_gateway.ensure_gateway(store, _KEY, "claude-haiku-4-5-20251001", 5.0)
    assert set(first["endpoints"]) == {"erp-judge", "erp-chat"}
    assert len(first["created"]) == 5
    again = setup_gateway.ensure_gateway(store, _KEY, "claude-haiku-4-5-20251001", 5.0)
    assert again["created"] == []
    assert again["endpoints"] == first["endpoints"]

    (policy,) = list(store.list_budget_policies())
    assert policy.budget_amount == 5.0
    assert str(policy.budget_action).endswith("REJECT")
    assert str(policy.target_scope).endswith("ENDPOINT")
    assert policy.target_value == first["endpoints"]["erp-judge"]


def test_endpoints_serve_the_configured_model(store: Any) -> None:
    out = setup_gateway.ensure_gateway(store, _KEY, "claude-haiku-4-5-20251001", 5.0)
    endpoint = store.get_gateway_endpoint(endpoint_id=out["endpoints"]["erp-chat"])
    (mapping,) = endpoint.model_mappings
    model_def = store.get_gateway_model_definition(mapping.model_definition_id)
    assert (model_def.provider, model_def.model_name) == ("anthropic", "claude-haiku-4-5-20251001")


def test_secret_value_is_not_stored_in_clear(store: Any, tmp_path: Path) -> None:
    setup_gateway.ensure_gateway(store, _KEY, "claude-haiku-4-5-20251001", 5.0)
    assert _KEY.encode() not in (tmp_path / "mlflow.db").read_bytes()
