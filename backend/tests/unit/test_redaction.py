"""Redaction span processor (MLflow blueprint WP4, criterion A4)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from app.observability import redaction

# Synthetic runtime secret: deliberately not shaped like any provider key.
SECRET = "fake-runtime-secret-0123456789"  # noqa: S105


@pytest.fixture(autouse=True)
def _secrets() -> Iterator[None]:
    redaction.set_secrets([SECRET, "short"])  # "short" is below the 8-char floor
    yield
    redaction.set_secrets([])


class _Span:
    """Minimal LiveSpan stand-in: inputs/outputs plus their setters."""

    def __init__(self, inputs: Any, outputs: Any = None) -> None:
        self.inputs = inputs
        self.outputs = outputs

    def set_inputs(self, value: Any) -> None:
        self.inputs = value

    def set_outputs(self, value: Any) -> None:
        self.outputs = value


def test_sensitive_keys_are_redacted_case_insensitively() -> None:
    value = {
        "API_KEY": "abc",
        "Authorization": "Bearer xyz",
        "nested": {"password": "p", "jwt": "j", "max_tokens": 5, "keep": "ok"},
    }
    out = redaction.redact_value(value)
    assert out["API_KEY"] == out["Authorization"] == redaction.REDACTED
    assert out["nested"]["password"] == out["nested"]["jwt"] == redaction.REDACTED
    assert out["nested"]["max_tokens"] == 5
    assert out["nested"]["keep"] == "ok"


def test_pii_in_nested_strings_and_message_lists() -> None:
    messages = [
        {"type": "system", "content": "You are a planner."},
        {"type": "human", "content": "Email buyer@acme.com or call 555-123-4567, SSN 123-45-6789"},
    ]
    out = redaction.redact_value({"messages": [messages]})
    text = str(out)
    assert "buyer@acme.com" not in text
    assert "555-123-4567" not in text
    assert "123-45-6789" not in text
    assert out["messages"][0][0]["content"] == "You are a planner."


def test_runtime_secret_values_are_replaced_anywhere() -> None:
    out = redaction.redact_value({"prompt": f"key={SECRET}; short stays", "n": [SECRET]})
    assert SECRET not in str(out)
    assert "short stays" in out["prompt"]
    assert out["n"] == [redaction.REDACTED]


def test_numbers_and_none_pass_through() -> None:
    value = {"cost": 15000.0, "n": 3, "ok": True, "x": None}
    assert redaction.redact_value(value) == value


def test_unknown_objects_are_stringified_and_scrubbed() -> None:
    class Opaque:
        def __str__(self) -> str:
            return f"contact ops@acme.com token {SECRET}"

    out = redaction.redact_value({"obj": Opaque()})
    assert "ops@acme.com" not in out["obj"]
    assert SECRET not in out["obj"]


def test_processor_rewrites_inputs_and_outputs() -> None:
    span = _Span({"query": "mail a@b.co"}, {"api_key": SECRET})
    redaction.redact_span(span)
    assert "a@b.co" not in str(span.inputs)
    assert span.outputs == {"api_key": redaction.REDACTED}


def test_processor_fails_closed() -> None:
    class Hostile:
        def __str__(self) -> str:
            raise RuntimeError("cannot render")

    span = _Span({"raw": Hostile(), "email": "x@y.com"}, outputs=None)
    redaction.redact_span(span)  # must not raise
    assert span.inputs == {"redaction_error": "RuntimeError"}


def test_secrets_from_settings_skips_empty_and_short() -> None:
    class S:
        github_token = "fake-github-token-for-test-0001"  # noqa: S105
        anthropic_api_key = ""
        manager_approval_password = "1234"  # noqa: S105
        jwt_secret_key = "j" * 64
        mlflow_tracking_password = "mlflow-pass-123"  # noqa: S105

    values = redaction.secrets_from_settings(S())
    assert "fake-github-token-for-test-0001" in values
    assert "j" * 64 in values
    assert "mlflow-pass-123" in values
    assert "" not in values and "1234" not in values
