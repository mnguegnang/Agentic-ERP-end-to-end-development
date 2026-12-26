"""One place that builds the application's chat model (decision D0, MLflow blueprint WP13).

``llm.provider`` in config.yaml:

* ``anthropic`` (default since GitHub Models was retired on 2026-07-30):
  Claude Haiku via ``ChatAnthropic`` and ``ANTHROPIC_API_KEY``.
* ``openai_compatible``: any OpenAI-style endpoint at ``llm.base_url`` with
  ``GITHUB_TOKEN`` as the key (the old GitHub Models path).

With ``llm.via_gateway: true`` every call goes to the MLflow AI Gateway
endpoint ``llm.gateway_endpoint`` instead (OpenAI-compatible route
``<tracking uri>/gateway/mlflow/v1``, MLflow basic-auth credentials). The
provider, its key, fallbacks and the spend ceiling then live in the gateway.
"""

from __future__ import annotations

import base64
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI as _ChatOpenAI
from pydantic import SecretStr

from app.config import get_settings

ANTHROPIC = "anthropic"
OPENAI_COMPATIBLE = "openai_compatible"


class ChatOpenAI(_ChatOpenAI):
    """The library client whose structured output uses tool calling unless told otherwise.

    langchain-openai 0.3 changed that default to strict JSON schemas, which the
    gateway and other OpenAI-style endpoints may not support. Strict schemas stay
    opt-in through ``llm.structured_output_method``.
    """

    def with_structured_output(self, schema: Any = None, **kwargs: Any) -> Any:
        kwargs.setdefault("method", "function_calling")
        return super().with_structured_output(schema, **kwargs)


def provider() -> str:
    s = get_settings()
    return "gateway" if s.llm_via_gateway else str(s.llm_provider)


def _gateway_model(max_tokens: int) -> ChatOpenAI:
    s = get_settings()
    uri = (s.mlflow_tracking_uri or "").strip().rstrip("/")
    if not uri:
        raise RuntimeError("llm.via_gateway needs MLFLOW_TRACKING_URI (the gateway's server)")
    headers: dict[str, str] = {}
    if s.mlflow_tracking_username:
        raw = f"{s.mlflow_tracking_username}:{s.mlflow_tracking_password}".encode()
        headers["Authorization"] = "Basic " + base64.b64encode(raw).decode()
    return ChatOpenAI(
        model=s.llm_gateway_endpoint,
        base_url=f"{uri}/gateway/mlflow/v1",
        api_key="mlflow-gateway",  # type: ignore[arg-type]  # placeholder; auth is the header
        default_headers=headers,
        temperature=0.0,
        max_tokens=max_tokens,  # type: ignore[call-arg]
        **s.llm_request_kwargs,
    )


def make_chat_model(max_tokens: int = 1024) -> BaseChatModel:
    """The configured chat model with the project's timeouts and retries."""
    s = get_settings()
    if s.llm_via_gateway:
        return _gateway_model(max_tokens)
    if s.llm_provider == ANTHROPIC:
        return ChatAnthropic(  # type: ignore[call-arg]
            model=s.llm_model,
            api_key=SecretStr(s.anthropic_api_key),
            temperature=0.0,
            max_tokens=max_tokens,
            **s.llm_request_kwargs,
        )
    return ChatOpenAI(
        model=s.llm_model,
        base_url=s.llm_base_url,
        api_key=s.github_token,  # type: ignore[arg-type]
        temperature=0.0,
        max_tokens=max_tokens,  # type: ignore[call-arg]
        **s.llm_request_kwargs,
    )


def structured_output_kwargs() -> dict:
    """OpenAI strict Structured Outputs when enabled; Anthropic uses tool calling."""
    s = get_settings()
    if s.llm_via_gateway or s.llm_provider != OPENAI_COMPATIBLE:
        return {}
    method = getattr(s, "llm_structured_output_method", "function_calling")
    return {"method": "json_schema", "strict": True} if method == "json_schema" else {}


def missing_credentials() -> list[str]:
    """Environment variables the configured provider needs but does not have."""
    s = get_settings()
    if s.llm_via_gateway:
        return [] if s.mlflow_tracking_uri else ["MLFLOW_TRACKING_URI"]
    if s.llm_provider == ANTHROPIC:
        return [] if s.anthropic_api_key else ["ANTHROPIC_API_KEY"]
    return [] if s.github_token else ["GITHUB_TOKEN"]
