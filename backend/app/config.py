"""
backend/app/config.py
======================
Central configuration module.

Non-secret values are read from config.yaml (committed to git).
Secrets (API keys, passwords) are read from .env (gitignored).

Usage
-----
    from app.config import get_settings

    settings = get_settings()
    print(settings.llm_model)       # "gpt-4o"
    print(settings.github_token)    # from .env
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import yaml  # type: ignore[import-untyped]
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


def _find_config_yaml() -> Path:
    """Search upward from this file for config.yaml.

    Works in both local dev (backend/app/config.py → 3 levels up to repo root)
    and Docker (WORKDIR=/app, file at /app/app/config.py → 2 levels up to /app).
    """
    here = Path(__file__).parent
    for directory in [here, here.parent, here.parent.parent, here.parent.parent.parent]:
        candidate = directory / "config.yaml"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"config.yaml not found searching upward from {here}")


_REPO_ROOT = _find_config_yaml().parent


def _load_yaml() -> dict:
    """Load config.yaml. Called once per process."""
    with (_REPO_ROOT / "config.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Shell-export footgun detection
#
# pydantic-settings gives an actual process environment variable priority
# over the same key in .env — silently.  If a shell still has an old
# GITHUB_TOKEN (or another secret) exported from an earlier debugging
# session, it shadows a freshly rotated .env value with zero indication why
# auth keeps failing (surfaces as a bare 401, hours later, in an unrelated
# test).  This check doesn't change precedence — a deliberate shell/CI
# override is legitimate — it just makes an *accidental* mismatch loud
# instead of silent.
# ---------------------------------------------------------------------------
_SECRET_ENV_VARS = (
    "GITHUB_TOKEN",
    "PG_PASSWORD",
    "NEO4J_PASSWORD",
    "MANAGER_APPROVAL_PASSWORD",
    "JWT_SECRET_KEY",
    "APP_USERS",
    "LANGSMITH_API_KEY",
    "MLFLOW_TRACKING_PASSWORD",
    "MLFLOW_AUTH_ADMIN_PASSWORD",
    "MLFLOW_CRYPTO_KEK_PASSPHRASE",
)


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal KEY=VALUE reader for comparison only — pydantic-settings does
    the real parsing that actually configures the app."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def _warn_if_shell_overrides_dotenv() -> None:
    dotenv_values = _parse_dotenv(_REPO_ROOT / ".env")
    for var in _SECRET_ENV_VARS:
        shell_value = os.environ.get(var)
        dotenv_value = dotenv_values.get(var)
        if shell_value is not None and dotenv_value is not None and shell_value != dotenv_value:
            logger.warning(
                "%s is exported in the shell environment and does NOT match "
                "the value in .env — the shell export silently wins (this is "
                "pydantic-settings' normal precedence, not a bug). If you "
                "rotated this secret in .env, run `unset %s` in every open "
                "terminal before restarting the app or tests, or the old "
                "value keeps being used and failures look unrelated (e.g. a "
                "bare 401/403 with no obvious cause).",
                var,
                var,
            )


# ---------------------------------------------------------------------------
# Settings — Pydantic V2 BaseSettings
# Fields declared here are loaded from .env / environment variables.
# Non-secret values (model names, thresholds) are read via @property from YAML.
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- OpenAI-compatible provider key (llm.provider: openai_compatible) ---
    # GitHub Models was retired on 2026-07-30; optional since Claude Haiku is
    # the primary provider.
    github_token: str = Field(default="", description="Key for an OpenAI-compatible provider")

    # -- Anthropic (quota-exhaustion fallback LLM only — see llm_fallback.py)
    anthropic_api_key: str = Field(
        default="",
        description=(
            "Claude API key. Only used as a fallback when GitHub Models "
            "returns 429 (quota/rate-limit exhausted). Empty = no fallback; "
            "the original error propagates as before."
        ),
    )

    # -- PostgreSQL --------------------------------------------------------
    database_url: str = Field(
        default="postgresql+asyncpg://aw_user:changeme@localhost:5432/adventureworks",
        description="Async SQLAlchemy connection URL",
    )
    pg_password: str = Field(default="changeme")

    # -- Neo4j -------------------------------------------------------------
    neo4j_uri: str = Field(default="bolt://localhost:7687")
    neo4j_password: str = Field(default="changeme")

    # -- Redis -------------------------------------------------------------
    redis_url: str = Field(default="redis://localhost:6379")

    # -- LangSmith ---------------------------------------------------------
    langsmith_api_key: str = Field(default="")
    langchain_project: str = Field(default="agentic-erp-supply-chain")
    langchain_tracing_v2: str = Field(default="false")

    # -- MLflow (opt-in: empty URI disables tracing and eval-run logging) ---
    mlflow_tracking_uri: str = Field(default="")
    mlflow_experiment_name: str = Field(default="agentic-erp-copilot")
    # Basic-auth user of the tracking server. The MLflow client reads these
    # from os.environ only; observability.mlflow_setup exports them from .env.
    mlflow_tracking_username: str = Field(default="")
    mlflow_tracking_password: str = Field(default="")

    # -- JWT ---------------------------------------------------------------
    jwt_secret_key: str = Field(default="changeme_replace_with_64_char_hex")
    jwt_algorithm: str = Field(default="HS256")
    jwt_expire_minutes: int = Field(default=60)

    # -- Named accounts (app/security/users.py) ----------------------------
    app_users: str = Field(
        default="",
        description='JSON: {"name": {"password_hash", "role", "tenant"}}; empty: no login.',
    )

    # -- Human-in-the-Loop -------------------------------------------------
    manager_approval_password: str = Field(
        default="",
        description=(
            "Secret required to approve/reject HiTL decisions via "
            "POST /api/approve/{id}. Empty = approvals are locked out. Ignored "
            "once APP_USERS holds an account with the manager or admin role."
        ),
    )

    # -----------------------------------------------------------------------
    # YAML-backed properties (no Pydantic overhead on hot paths)
    # -----------------------------------------------------------------------

    @property
    def _yaml(self) -> dict:
        """Cached YAML config. Re-read only once per process."""
        return _load_yaml()

    @property
    def intent_classifier_source(self) -> str:
        """``agent.intent_classifier_source``: "file" (default) or "registry" (WP11)."""
        return str((self._yaml.get("agent") or {}).get("intent_classifier_source", "file"))

    @property
    def prompt_source(self) -> str:
        """``prompts.source``: "registry" (default) or "code" (MLflow blueprint WP7)."""
        return str((self._yaml.get("prompts") or {}).get("source", "registry"))

    @property
    def raw_config(self) -> dict:
        """The parsed config.yaml (read-only use: MLflow version tracking)."""
        return dict(self._yaml)

    @property
    def mlflow_client_env(self) -> dict[str, str]:
        """MLflow client environment defaults (``observability.mlflow``)."""
        block = (self._yaml.get("observability") or {}).get("mlflow") or {}
        return {str(k): str(v) for k, v in block.items()}

    @property
    def llm_provider(self) -> str:
        """``llm.provider``: "anthropic" (default) or "openai_compatible"."""
        return str(self._yaml["llm"].get("provider", "anthropic"))

    @property
    def llm_via_gateway(self) -> bool:
        """``llm.via_gateway``: route chat calls through the MLflow AI Gateway (WP13)."""
        return bool(self._yaml["llm"].get("via_gateway", False))

    @property
    def llm_gateway_endpoint(self) -> str:
        return str(self._yaml["llm"].get("gateway_endpoint", "erp-chat"))

    @property
    def llm_base_url(self) -> str:
        return self._yaml["llm"]["base_url"]

    @property
    def llm_model(self) -> str:
        return self._yaml["llm"]["model"]

    @property
    def llm_temperature(self) -> float:
        return float(self._yaml["llm"]["temperature"])

    @property
    def llm_max_tokens(self) -> int:
        return int(self._yaml["llm"]["max_tokens"])

    @property
    def fallback_llm_model(self) -> str:
        return self._yaml["llm"]["fallback_model"]

    @property
    def llm_structured_output_method(self) -> str:
        return str(self._yaml["llm"].get("structured_output_method", "function_calling"))

    def _timeout(self, key: str, default: float) -> float:
        return float((self._yaml.get("timeouts") or {}).get(key, default))

    @property
    def llm_timeout_s(self) -> float:
        return self._timeout("llm_seconds", 30)

    @property
    def llm_max_retries(self) -> int:
        return int(self._timeout("llm_max_retries", 1))

    @property
    def llm_request_kwargs(self) -> dict:
        """Timeout and retry budget for every ChatOpenAI client (``**`` it in)."""
        return {"timeout": self.llm_timeout_s, "max_retries": self.llm_max_retries}

    @property
    def redis_connect_timeout_s(self) -> float:
        return self._timeout("redis_connect_seconds", 2)

    @property
    def redis_socket_timeout_s(self) -> float:
        return self._timeout("redis_socket_seconds", 5)

    @property
    def redis_client_kwargs(self) -> dict:
        return {
            "socket_connect_timeout": self.redis_connect_timeout_s,
            "socket_timeout": self.redis_socket_timeout_s,
        }

    @property
    def neo4j_connection_timeout_s(self) -> float:
        return self._timeout("neo4j_connection_seconds", 5)

    @property
    def neo4j_acquisition_timeout_s(self) -> float:
        return self._timeout("neo4j_acquisition_seconds", 10)

    @property
    def chat_request_timeout_s(self) -> float:
        return self._timeout("chat_request_seconds", 120)

    @property
    def intent_confidence_threshold(self) -> float:
        return float(self._yaml["agent"]["intent_confidence_threshold"])

    @property
    def human_approval_cost_threshold(self) -> float:
        return float(self._yaml["agent"]["human_approval_cost_threshold"])

    @property
    def approval_window_s(self) -> int:
        """Plans of one user are added up over this period (split orders)."""
        return int(float(self._yaml["agent"].get("approval_window_hours", 24)) * 3600)

    @property
    def _auth(self) -> dict:
        return self._yaml.get("auth") or {}

    @property
    def require_login(self) -> bool:
        return bool(self._auth.get("require_login", True))

    @property
    def max_password_attempts(self) -> int:
        return int(self._auth.get("max_password_attempts", 5))

    @property
    def lockout_s(self) -> int:
        return int(float(self._auth.get("lockout_minutes", 15)) * 60)

    @property
    def vrp_time_limit_s(self) -> int:
        return int(self._yaml["solvers"].get("vrp_time_limit_sec", 5))

    @property
    def rag_config(self) -> dict:
        return self._yaml["rag"]

    @property
    def cache_ttl(self) -> int:
        return int(self._yaml["cache"]["ttl_seconds"])

    @property
    def solver_seed(self) -> int:
        return int(self._yaml["solvers"]["random_seed"])

    @property
    def solver_time_limit(self) -> int:
        return int(self._yaml["solvers"]["default_time_limit_sec"])

    @property
    def otel_endpoint(self) -> str:
        return self._yaml["observability"]["otel_endpoint"]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance.

    Cached after first call — safe for both sync and async contexts.
    """
    _warn_if_shell_overrides_dotenv()
    return Settings()  # type: ignore[call-arg]
