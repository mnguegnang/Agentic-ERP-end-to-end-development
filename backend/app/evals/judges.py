"""Which model judges the agent's answers (review 2026-11-26, finding F2).

The generator is ``llm.model``. A judge scoring outputs of its own model rates
them higher than human annotators do (Panickssery, Bowman and Feng, "LLM
Evaluators Recognize and Favor Their Own Generations", NeurIPS 2024; shown for
the same model, not for a model family). The judge is therefore configured on
its own, ``observability.judge_model`` in config.yaml, and every eval run
records ``judge_model``, ``generator_model`` and ``judge_same_model`` so a
self-judged score is visible as weak evidence instead of passing silently.

A different model from the same vendor removes the same-model case only; it
is not a validated judge. Human-label agreement (judge_validation.py, kappa
gate) is still what decides whether a judge may gate anything.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

#: Used when config.yaml has no ``observability.judge_model``.
DEFAULT_JUDGE_MODEL = "claude-sonnet-5-5"


def configured_judge_model() -> str:
    try:
        from app.config import get_settings

        obs = get_settings().raw_config.get("observability") or {}
        return str(obs.get("judge_model") or DEFAULT_JUDGE_MODEL)
    except Exception:
        return DEFAULT_JUDGE_MODEL


def judge_model_uri(explicit: str | None = None) -> str:
    """MLflow judge URI: ``explicit`` if given, else ``anthropic:/<judge_model>``."""
    return explicit or f"anthropic:/{configured_judge_model()}"


def model_name(uri: str) -> str:
    """``anthropic:/claude-x`` -> ``claude-x``; ``gateway:/erp-judge`` -> ``erp-judge``."""
    return uri.split(":/", 1)[1] if ":/" in uri else uri


def judge_lineage(judge_uri: str, generator_model: str) -> dict[str, str]:
    """Run params naming judge and generator; warns when they are the same model.

    A ``gateway:/`` judge is compared by endpoint name only; the model behind
    the endpoint is set by setup_gateway.py from the same config key.
    """
    same = model_name(judge_uri) == generator_model
    if same:
        logger.warning(
            "Judge %s is the same model as the generator: its scores favour its own "
            "outputs and are weak evidence. Set observability.judge_model.",
            judge_uri,
        )
    return {
        "judge_model": judge_uri,
        "generator_model": generator_model,
        "judge_same_model": "true" if same else "false",
    }
