"""LLM provider selection (decision D0: Claude Haiku primary) and gateway routing (WP13)."""

from __future__ import annotations

import base64
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from app.agents import llm_factory, llm_fallback
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

_KEY = "fake-anthropic-key-for-tests-0001"  # synthetic


def _settings(**kw: Any) -> MagicMock:
    s = MagicMock()
    s.llm_provider = kw.get("provider", "anthropic")
    s.llm_model = kw.get("model", "claude-haiku-4-5-20251001")
    s.llm_base_url = "https://example.invalid/v1"
    s.github_token = kw.get("github_token", "")
    s.anthropic_api_key = kw.get("anthropic_api_key", _KEY)
    s.llm_via_gateway = kw.get("via_gateway", False)
    s.llm_gateway_endpoint = "erp-chat"
    s.mlflow_tracking_uri = kw.get("uri", "http://mlflow:5000")
    s.mlflow_tracking_username = kw.get("user", "api")
    s.mlflow_tracking_password = kw.get("password", "pw-123456789")
    s.llm_request_kwargs = {"timeout": 30.0, "max_retries": 1}
    s.llm_structured_output_method = kw.get("method", "json_schema")
    s.fallback_llm_model = "claude-haiku-4-5-20251001"  # a buildable fallback
    return s


def test_anthropic_primary_builds_haiku() -> None:
    with patch.object(llm_factory, "get_settings", return_value=_settings()):
        llm = llm_factory.make_chat_model(512)
    assert isinstance(llm, ChatAnthropic)
    assert llm.model == "claude-haiku-4-5-20251001"
    assert llm.max_tokens == 512
    assert llm.temperature == 0.0


def test_openai_compatible_provider_still_supported() -> None:
    s = _settings(provider="openai_compatible", model="gpt-4o-mini", github_token="t" * 20)
    with patch.object(llm_factory, "get_settings", return_value=s):
        llm = llm_factory.make_chat_model(256)
    assert isinstance(llm, ChatOpenAI)
    assert llm.openai_api_base == "https://example.invalid/v1"


def test_gateway_routes_to_mlflow_endpoint_with_basic_auth() -> None:
    s = _settings(via_gateway=True)
    with patch.object(llm_factory, "get_settings", return_value=s):
        llm = llm_factory.make_chat_model(1024)
    assert isinstance(llm, ChatOpenAI)
    assert llm.openai_api_base == "http://mlflow:5000/gateway/mlflow/v1"
    assert llm.model_name == "erp-chat"
    pair = f"{s.mlflow_tracking_username}:{s.mlflow_tracking_password}".encode()
    assert llm.default_headers["Authorization"] == "Basic " + base64.b64encode(pair).decode()


def test_gateway_requires_tracking_uri() -> None:
    s = _settings(via_gateway=True, uri="")
    with patch.object(llm_factory, "get_settings", return_value=s):
        with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI"):
            llm_factory.make_chat_model(256)


def test_structured_kwargs_only_for_openai_compatible() -> None:
    with patch.object(llm_factory, "get_settings", return_value=_settings()):
        assert llm_factory.structured_output_kwargs() == {}
    s = _settings(provider="openai_compatible")
    with patch.object(llm_factory, "get_settings", return_value=s):
        assert llm_factory.structured_output_kwargs() == {"method": "json_schema", "strict": True}


class _Answer(BaseModel):
    value: str


@pytest.mark.parametrize("kw", [{"provider": "openai_compatible"}, {"via_gateway": True}])
def test_structured_output_defaults_to_tool_calling(kw: dict) -> None:
    """The library default is a strict JSON schema; the project's is tool calling."""
    s = _settings(github_token="t" * 20, **kw)
    with patch.object(llm_factory, "get_settings", return_value=s):
        llm = llm_factory.make_chat_model(256)
    default = llm.with_structured_output(_Answer).first.kwargs  # type: ignore[attr-defined]
    assert "tools" in default and "response_format" not in default
    strict = llm.with_structured_output(_Answer, method="json_schema", strict=True)
    assert "response_format" in strict.first.kwargs  # type: ignore[attr-defined]


@pytest.mark.parametrize("kw", [{"provider": "anthropic"}, {"via_gateway": True}])
def test_quota_fallback_is_noop_when_primary_is_haiku_or_gateway(kw: dict) -> None:
    primary = ChatAnthropic(model="claude-haiku-4-5-20251001", api_key=_KEY)  # type: ignore[call-arg]
    with patch.object(llm_fallback, "get_settings", return_value=_settings(**kw)):
        assert llm_fallback.with_quota_fallback(primary, max_tokens=100) is primary


def test_missing_key_is_reported_by_name() -> None:
    s = _settings(anthropic_api_key="")
    with patch.object(llm_factory, "get_settings", return_value=s):
        assert llm_factory.missing_credentials() == ["ANTHROPIC_API_KEY"]
    s = _settings(via_gateway=True, anthropic_api_key="")
    with patch.object(llm_factory, "get_settings", return_value=s):
        assert llm_factory.missing_credentials() == []
