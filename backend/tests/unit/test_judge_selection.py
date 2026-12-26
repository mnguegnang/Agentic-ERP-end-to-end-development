"""The groundedness judge must not be the generator model (review 2026-11-26, F2).

Before: generator ``llm.model`` = claude-haiku-4-5-20251001, default judge
``anthropic:/<llm.fallback_model>`` = the same model, and the gateway endpoint
``erp-judge`` was built from ``llm.model`` too. A judge scoring its own model's
outputs rates them higher than human annotators do (Panickssery, Bowman and
Feng, "LLM Evaluators Recognize and Favor Their Own Generations", NeurIPS 2024).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

mlflow = pytest.importorskip("mlflow")

from app.config import get_settings  # noqa: E402
from app.evals import judges  # noqa: E402
from scripts import setup_gateway  # noqa: E402

pytestmark = pytest.mark.mlflow
_KEY = "fake-anthropic-key-for-gateway-test"  # synthetic
_HAIKU = "claude-haiku-4-5-20251001"
_SONNET = "claude-sonnet-5-5"


def test_default_judge_is_configured_and_differs_from_the_generator() -> None:
    uri = judges.judge_model_uri()
    assert uri == f"anthropic:/{_SONNET}"
    assert judges.model_name(uri) != get_settings().llm_model


def test_explicit_judge_wins() -> None:
    assert judges.judge_model_uri("anthropic:/x") == "anthropic:/x"


def test_self_judging_is_flagged_and_warned(caplog: Any) -> None:
    with caplog.at_level(logging.WARNING):
        lineage = judges.judge_lineage(f"anthropic:/{_HAIKU}", _HAIKU)
    assert lineage == {
        "judge_model": f"anthropic:/{_HAIKU}",
        "generator_model": _HAIKU,
        "judge_same_model": "true",
    }
    assert "same model" in caplog.text


def test_distinct_judge_is_not_flagged() -> None:
    assert judges.judge_lineage(f"anthropic:/{_SONNET}", _HAIKU)["judge_same_model"] == "false"


def test_gateway_uri_resolves_to_its_endpoint_name() -> None:
    assert judges.model_name("gateway:/erp-judge") == "erp-judge"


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


def _served_model(store: Any, endpoint_id: str) -> str:
    endpoint = store.get_gateway_endpoint(endpoint_id=endpoint_id)
    (mapping,) = endpoint.model_mappings
    return store.get_gateway_model_definition(mapping.model_definition_id).model_name


def test_gateway_judge_endpoint_serves_the_judge_model(store: Any) -> None:
    out = setup_gateway.ensure_gateway(store, _KEY, _HAIKU, 5.0, judge_model=_SONNET)
    assert _served_model(store, out["endpoints"]["erp-judge"]) == _SONNET
    assert _served_model(store, out["endpoints"]["erp-chat"]) == _HAIKU
    again = setup_gateway.ensure_gateway(store, _KEY, _HAIKU, 5.0, judge_model=_SONNET)
    assert again["created"] == []
