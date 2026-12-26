"""Application version tracking as an MLflow LoggedModel (MLflow blueprint WP6).

One LoggedModel ``agentic-erp-copilot`` per (git sha, config hash). Traces
created while it is active link to it, and evaluation runs can pass its id,
so quality numbers tie back to the exact code and configuration.

* ``git_sha``: ``APP_GIT_SHA`` (set by the Docker build arg), else
  ``git rev-parse --short HEAD`` with ``-dirty`` for local changes, else
  ``unknown``.
* ``config_hash``: first 12 hex chars of SHA-256 over the canonical JSON of the
  settings the code actually reads (llm, agent, rag with the effective top-k,
  solvers, cache ttl) plus the prompt versions in use.

Never raises: a failure leaves tracing on without a model link.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess  # nosec B404 - fixed git invocations, no user input
from pathlib import Path
from typing import Any

from app.rag.topk import effective_top_k

logger = logging.getLogger(__name__)

MODEL_NAME = "agentic-erp-copilot"
_SECTIONS = ("llm", "agent", "rag", "solvers")
_REPO_ROOT = Path(__file__).resolve().parents[3]
_active: dict[str, str] = {}


def reset() -> None:
    """Forget the active version (tests)."""
    _active.clear()


def _git(*args: str) -> str | None:
    git = shutil.which("git")
    if git is None or not (_REPO_ROOT / ".git").exists():
        return None
    try:
        out = subprocess.run(  # noqa: S603  # nosec B603 - fixed argv
            [git, *args], cwd=_REPO_ROOT, capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_sha() -> str:
    env = os.environ.get("APP_GIT_SHA", "").strip()
    if env and env != "unknown":
        return env
    sha = _git("rev-parse", "--short", "HEAD")
    if not sha:
        return "unknown"
    return f"{sha}-dirty" if _git("status", "--porcelain") else sha


def effective_settings(
    yaml_cfg: dict[str, Any], prompt_versions: dict[str, int] | None = None
) -> dict[str, Any]:
    """Settings as the code reads them (see F10 for the top-k keys)."""
    eff: dict[str, Any] = {name: dict(yaml_cfg.get(name) or {}) for name in _SECTIONS}
    rag = eff["rag"]
    top_k = int(rag.get("final_top_k", rag.get("top_k", 5)))
    rag["effective_dense_top_k"], rag["effective_sparse_top_k"] = effective_top_k(rag, top_k)
    eff["cache"] = {"ttl_seconds": (yaml_cfg.get("cache") or {}).get("ttl_seconds")}
    if prompt_versions:
        eff["prompts"] = dict(sorted(prompt_versions.items()))
    return eff


def config_hash(eff: dict[str, Any]) -> str:
    canonical = json.dumps(eff, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, dict):
            out.update(_flatten(item, f"{name}."))
        else:
            out[name] = str(item)[:500]
    return out


def activate_app_version(
    yaml_cfg: dict[str, Any], prompt_versions: dict[str, int] | None = None
) -> str | None:
    """Find or create this version's LoggedModel and make it active."""
    try:
        import mlflow

        eff = effective_settings(yaml_cfg, prompt_versions)
        sha, digest = git_sha(), config_hash(eff)
        if os.environ.get("MLFLOW_GIT_VERSIONING") == "1" and _git("rev-parse", "HEAD"):
            logger.warning("MLflow git-based model versioning is experimental (MLflow >= 3.4)")
            mlflow.genai.enable_git_model_versioning()
            model_id = mlflow.get_active_model_id()
        else:
            found = mlflow.search_logged_models(
                filter_string=(
                    f"name = '{MODEL_NAME}' AND tags.git_sha = '{sha}' "
                    f"AND tags.config_hash = '{digest}'"
                ),
                # Two processes starting together may both create one: pick
                # the oldest so every process links to the same model.
                order_by=[{"field_name": "creation_time", "ascending": True}],
                max_results=1,
                output_format="list",
            )
            if found:
                model_id = found[0].model_id
            else:
                model_id = mlflow.create_external_model(
                    name=MODEL_NAME,
                    tags={"git_sha": sha, "config_hash": digest},
                    params=_flatten(eff),
                ).model_id
            mlflow.set_active_model(model_id=model_id)
    except Exception as exc:
        logger.warning("MLflow app version tracking unavailable: %s", exc)
        return None
    _active.update({"app.git_sha": sha, "app.config_hash": digest})
    if model_id:
        _active["app.model_id"] = str(model_id)
    logger.info("MLflow app version %s / %s → model %s", sha, digest, model_id)
    return str(model_id) if model_id else None


def trace_metadata() -> dict[str, str]:
    """``app.git_sha`` and ``app.config_hash`` for request traces (WP3)."""
    return {k: v for k, v in _active.items() if k in ("app.git_sha", "app.config_hash")}
