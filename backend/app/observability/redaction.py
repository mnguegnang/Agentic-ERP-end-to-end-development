"""Span processor that removes secrets and PII before a span is exported (WP4, A4).

Registered by ``init_mlflow_tracing`` through
``mlflow.tracing.configure(span_processors=[redact_span])``. It rewrites each
span's inputs and outputs:

* values under sensitive keys (``api_key``, ``authorization``, ``password``,
  ``token``, ``secret``, ``jwt``...; case-insensitive) become ``[REDACTED]``;
* every string goes through ``security.sanitizer.scrub_pii`` (email, phone, SSN);
* the runtime values of the app's own secrets are replaced wherever they occur.

It fails closed. MLflow only logs a warning when a processor raises and then
exports the span as it was, so any error here replaces the payload with
``{"redaction_error": "<type>"}`` instead of letting raw data through.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from app.security.sanitizer import scrub_pii

logger = logging.getLogger(__name__)

REDACTED = "[REDACTED]"

SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "openai_api_key",
        "anthropic_api_key",
        "authorization",
        "password",
        "token",
        "secret",
        "jwt",
    }
)

#: Settings fields whose runtime values must never appear in a trace.
SECRET_SETTINGS = (
    "github_token",
    "anthropic_api_key",
    "manager_approval_password",
    "jwt_secret_key",
    "mlflow_tracking_password",
)

_MIN_SECRET_LEN = 8
_MAX_DEPTH = 64
_secrets: tuple[str, ...] = ()


def set_secrets(values: Iterable[str]) -> None:
    """Replace the runtime secrets to scrub; values under 8 characters are skipped."""
    global _secrets
    usable = {v for v in values if isinstance(v, str) and len(v) >= _MIN_SECRET_LEN}
    # Longest first, so a secret containing another is replaced whole.
    _secrets = tuple(sorted(usable, key=len, reverse=True))


def secrets_from_settings(settings: Any) -> list[str]:
    values = [getattr(settings, name, "") for name in SECRET_SETTINGS]
    return [v for v in values if isinstance(v, str) and len(v) >= _MIN_SECRET_LEN]


def _redact_text(text: str) -> str:
    for secret in _secrets:
        if secret in text:
            text = text.replace(secret, REDACTED)
    return scrub_pii(text)


def redact_value(value: Any, _depth: int = 0) -> Any:
    """Return a redacted copy of ``value`` (dicts, lists, strings, objects)."""
    if _depth > _MAX_DEPTH:
        return REDACTED
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, dict):
        return {
            key: (
                REDACTED
                if isinstance(key, str) and key.lower() in SENSITIVE_KEYS
                else redact_value(item, _depth + 1)
            )
            for key, item in value.items()
        }
    if isinstance(value, list | tuple | set):
        return [redact_value(item, _depth + 1) for item in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return redact_value(dump(), _depth + 1)
    return _redact_text(str(value))


def redact_span(span: Any) -> None:
    """MLflow span processor: redact inputs and outputs in place; never raises."""
    for getter, setter in (("inputs", "set_inputs"), ("outputs", "set_outputs")):
        try:
            value = getattr(span, getter)
            if value is None:
                continue
            getattr(span, setter)(redact_value(value))
        except Exception as exc:
            logger.warning("redaction failed on span %s: %s", getattr(span, "name", "?"), exc)
            try:
                getattr(span, setter)({"redaction_error": type(exc).__name__})
            except Exception:
                logger.exception("could not blank span %s after redaction failure", getter)


def install(settings: Any) -> None:
    """Load runtime secrets and register the processor. Call after autolog."""
    import mlflow

    set_secrets(secrets_from_settings(settings))
    mlflow.tracing.configure(span_processors=[redact_span])
