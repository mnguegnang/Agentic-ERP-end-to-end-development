"""Prompt lookup through the MLflow Prompt Registry (MLflow blueprint WP7).

``get_prompt(name, **variables)`` returns the text an LLM call should use:

* the registry version behind the ``production`` alias, when MLflow is on,
  ``prompts.source`` in config.yaml is ``registry`` (default) and that alias
  exists; otherwise
* the in-code constant, which stays the fallback source of truth.

The request path never calls the registry. ``load_prompt`` is blocking HTTP,
and a call from an async graph node would stall every WebSocket on the event
loop. Templates are fetched by ``refresh_all()`` at start-up (in the
``init_mlflow_tracing`` worker thread) and again in a background thread once
they are older than ``CACHE_TTL_S``; ``get_prompt`` only reads that cache.

Registry templates use MLflow's ``{{var}}`` syntax; the code constants use
``str.format`` ``{var}``. ``registry_template`` converts the listed variables only.
"""

from __future__ import annotations

import importlib
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

from app.observability import spans

logger = logging.getLogger(__name__)

ALIAS = "production"
CACHE_TTL_S = 300.0


@dataclass(frozen=True)
class PromptSpec:
    name: str
    module: str
    attr: str
    key: str | None = None
    variables: tuple[str, ...] = ()


_ORCH = "app.agents.orchestrator"
_EXTRACT_INTENTS = (
    "jsp_schedule",
    "vrp_route",
    "robust_allocate",
    "meio_optimize",
    "bullwhip_analyze",
    "disruption_resource",
)

CATALOG: tuple[PromptSpec, ...] = (
    PromptSpec("erp.intent.system", _ORCH, "_INTENT_SYSTEM"),
    PromptSpec("erp.synthesis.system", _ORCH, "_SYNTH_SYSTEM"),
    PromptSpec("erp.extract.mcnf", _ORCH, "_MCNF_INSTRUCTIONS"),
    *(
        PromptSpec(f"erp.extract.{intent}", _ORCH, "_PARAM_EXTRACT_INSTRUCTIONS", key=intent)
        for intent in _EXTRACT_INTENTS
    ),
    PromptSpec("erp.kg.entity.system", "app.agents.kg_agent", "_ENTITY_SYSTEM"),
    PromptSpec(
        "erp.kg.relation.system", "app.agents.kg_agent", "_RELATION_SYSTEM", variables=("menu",)
    ),
    PromptSpec("erp.crag.relevance_batch.system", "app.rag.evaluator", "_BATCH_EVAL_SYSTEM_PROMPT"),
    PromptSpec("erp.crag.rewrite.system", "app.rag.evaluator", "_REWRITE_SYSTEM_PROMPT"),
    PromptSpec("erp.contextualize.system", "app.rag.contextualizer", "_SYSTEM"),
    PromptSpec(
        "erp.contextualize.user",
        "app.rag.contextualizer",
        "_PROMPT",
        variables=("document", "chunk"),
    ),
)
_BY_NAME = {spec.name: spec for spec in CATALOG}


@dataclass
class _Entry:
    template: str | None  # None: no production alias (or registry error) → code
    version: int | None
    fetched_at: float


_cache: dict[str, _Entry] = {}
_lock = threading.Lock()
_refreshing = threading.Event()
_warned: set[str] = set()


def reset() -> None:
    """Drop cached registry templates (tests)."""
    with _lock:
        _cache.clear()
    _warned.clear()


def by_name(name: str) -> PromptSpec:
    return _BY_NAME[name]


def code_template(spec: PromptSpec) -> str:
    """The in-code constant (``str.format`` syntax)."""
    value = getattr(importlib.import_module(spec.module), spec.attr)
    return str(value[spec.key] if spec.key is not None else value)


def registry_template(spec: PromptSpec) -> str:
    """The code constant in MLflow's ``{{var}}`` syntax (declared variables only)."""
    text = code_template(spec)
    for var in spec.variables:
        text = text.replace("{" + var + "}", "{{" + var + "}}")
    return text


def render_registry(template: str, variables: dict[str, Any]) -> str:
    """Fill ``{{var}}`` placeholders; other text, single braces included, is literal."""
    for var, value in variables.items():
        template = template.replace("{{" + var + "}}", str(value))
    return template


def _source() -> str:
    try:
        from app.config import get_settings

        return str(get_settings().prompt_source)
    except Exception:
        return "code"


def _use_registry() -> bool:
    return spans.enabled() and _source() == "registry"


def _warn_once(name: str, message: str, *args: Any) -> None:
    if name not in _warned:
        _warned.add(name)
        logger.warning(message, *args)


def _fetch(spec: PromptSpec) -> _Entry:
    import mlflow

    now = time.monotonic()
    try:
        version = mlflow.genai.load_prompt(
            f"prompts:/{spec.name}@{ALIAS}", allow_missing=True, link_to_model=True
        )
    except Exception as exc:
        _warn_once(spec.name, "prompt %s: registry unavailable (%s); using code", spec.name, exc)
        return _Entry(None, None, now)
    if version is None:
        _warn_once(spec.name, "prompt %s has no @%s alias; using code", spec.name, ALIAS)
        return _Entry(None, None, now)
    return _Entry(str(version.template), int(version.version), now)


def refresh_all() -> dict[str, int]:
    """Blocking: fetch every catalog prompt's production version. Worker threads only.

    Returns name -> registry version for the prompts the registry serves
    (feeds the app version's config hash, blueprint WP6).
    """
    if not _use_registry():
        return {}
    fetched = {spec.name: _fetch(spec) for spec in CATALOG}
    with _lock:
        before = {name: e.version for name, e in _cache.items()}
        _cache.update(fetched)
    for name, entry in fetched.items():
        if name in before and before[name] != entry.version:
            # The app's LoggedModel was resolved at start-up with the old version;
            # traces carry app.prompt_versions, the model link is stale until restart.
            logger.warning(
                "prompt %s @%s moved %s -> %s; restart the API to relink its app version",
                name,
                ALIAS,
                before[name],
                entry.version,
            )
    return resolved_versions()


def resolved_versions() -> dict[str, int]:
    with _lock:
        return {name: e.version for name, e in _cache.items() if e.version is not None}


def _schedule_refresh() -> None:
    """Refresh in a daemon thread; at most one refresh runs at a time."""
    if _refreshing.is_set():
        return
    _refreshing.set()

    def _run() -> None:
        try:
            refresh_all()
        finally:
            _refreshing.clear()

    threading.Thread(target=_run, name="prompt-refresh", daemon=True).start()


def get_prompt(name: str, **variables: Any) -> str:
    """Prompt text for ``name``: registry ``production`` version, else the code constant."""
    spec = _BY_NAME[name]
    if _use_registry():
        with _lock:
            entry = _cache.get(name)
        if entry is None or time.monotonic() - entry.fetched_at > CACHE_TTL_S:
            _schedule_refresh()
        if entry is not None and entry.template is not None:
            spans.set_current_attribute(f"prompt.{name}.version", entry.version)
            return render_registry(entry.template, variables)
    text = code_template(spec)
    return text.format(**variables) if spec.variables else text
