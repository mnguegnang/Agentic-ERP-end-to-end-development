"""P1: deterministic handling of meta, out-of-scope and low-confidence queries.

Covers the failure seen in production: "Tell me an example of question to ask"
was classified ``unclear`` at 0% confidence, routed through kg_agent and
solver_dispatch, and answered with "Analysis complete. Solver status:
no_solver_needed" after the synthesis LLM call failed.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from app.agents import orchestrator
from app.agents.orchestrator import (
    clarify_or_help_node,
    classify_intent,
    route_by_intent,
    run_orchestrator,
    synthesize_response,
)
from app.api.schemas import VALID_INTENTS, IntentClassification


def _state(intent: str | None, **extra: object) -> dict:
    return {
        "messages": [{"role": "user", "content": "Tell me an example of question to ask"}],
        "intent": intent,
        "intent_confidence": 0.0,
        "solver_output": None,
        "kg_subgraph": None,
        "rag_documents": None,
        "rag_evaluation": None,
        "human_approval_required": False,
        "approval_status": None,
        "error": None,
        **extra,
    }


def _settings() -> MagicMock:
    s = MagicMock()
    s.intent_confidence_threshold = 0.7
    s.human_approval_cost_threshold = 10_000.0
    return s


# ── label set and routing ────────────────────────────────────────────────────


def test_label_set_has_help_class() -> None:
    assert "out_of_scope_or_help" in VALID_INTENTS
    assert len(VALID_INTENTS) == 11


@pytest.mark.parametrize("intent", ["unclear", "out_of_scope_or_help"])
def test_unclear_and_help_route_to_help_node(intent: str) -> None:
    assert route_by_intent(_state(intent)) == "help"


# ── the help node is deterministic and never calls an LLM ───────────────────


@pytest.mark.asyncio
async def test_help_intent_returns_capabilities_and_examples() -> None:
    with patch("app.agents.orchestrator.make_chat_model", side_effect=AssertionError("LLM called")):
        out = await clarify_or_help_node(_state("out_of_scope_or_help", intent_confidence=0.95))
    text = out["final_response"]
    assert "contract" in text.lower() and "route" in text.lower()
    assert text.count("\n- ") >= 4  # a list of example questions
    assert out["error"] is None  # a real answer, safe to cache


@pytest.mark.asyncio
async def test_low_confidence_asks_to_rephrase() -> None:
    out = await clarify_or_help_node(_state("unclear", intent_confidence=0.4))
    text = out["final_response"].lower()
    assert "rephrase" in text
    assert "analysis complete" not in text


@pytest.mark.asyncio
async def test_classifier_outage_is_reported_honestly() -> None:
    out = await clarify_or_help_node(_state("unclear", classifier_degraded=True))
    text = out["final_response"].lower()
    assert "unavailable" in text
    assert out["error"] is not None  # degraded: must stay out of the semantic cache


@pytest.mark.asyncio
async def test_keyword_fallback_marks_classifier_degraded() -> None:
    with (
        patch("app.agents.orchestrator.get_settings", return_value=_settings()),
        patch(
            "app.agents.orchestrator.llm_classify_intent",
            AsyncMock(side_effect=RuntimeError("429 quota")),
        ),
    ):
        out = await classify_intent(_state(None))
    assert out["intent"] == "unclear"
    assert out["classifier_degraded"] is True


# ── degraded synthesis no longer pretends the analysis succeeded ────────────


@pytest.mark.asyncio
async def test_synthesis_failure_is_explicit_and_shows_solver_result() -> None:
    llm = MagicMock()
    llm.ainvoke = AsyncMock(side_effect=RuntimeError("429 quota"))
    state = _state(
        "mcnf_solve",
        solver_output={"status": "OPTIMAL", "total_cost": 1000.0, "flows": []},
    )
    with patch("app.agents.orchestrator.with_quota_fallback", return_value=llm):
        out = await synthesize_response(state)
    text = out["final_response"]
    assert "Analysis complete" not in text
    assert "could not" in text.lower()
    assert "OPTIMAL" in text and "1,000" in text
    assert out["error"] is not None


# ── end to end through the compiled graph ───────────────────────────────────


@pytest.mark.asyncio
async def test_meta_question_never_reaches_kg_or_solver() -> None:
    classification = IntentClassification(
        intent="out_of_scope_or_help",
        intent_confidence=0.95,
        ddd_context="visibility",
        reasoning="asks what the assistant can do",
    )
    kg = AsyncMock(side_effect=AssertionError("kg_agent called"))
    solver = AsyncMock(side_effect=AssertionError("solver_dispatch called"))
    orchestrator._GRAPH = None  # rebuild with the patched nodes
    try:
        with (
            patch("app.agents.orchestrator.get_settings", return_value=_settings()),
            patch(
                "app.agents.orchestrator.llm_classify_intent",
                AsyncMock(return_value=classification),
            ),
            patch("app.agents.orchestrator.kg_agent_node", kg),
            patch("app.agents.orchestrator.solver_dispatch_node", solver),
        ):
            response = await run_orchestrator("Tell me an example of question to ask")
    finally:
        orchestrator._GRAPH = None
    assert response.intent == "out_of_scope_or_help"
    assert "\n- " in response.content
    assert response.solver_result is None


# ── a compiled DSPy artifact built on the old label set is reported ─────────


def test_stale_compiled_artifact_lists_missing_labels() -> None:
    from app.agents.dspy_classifier import missing_labels

    old = '{"desc": "Exactly one of: bullwhip_analyze, contract_query, multi_step"}'
    assert "out_of_scope_or_help" in missing_labels(old)
    assert missing_labels(" ".join(sorted(VALID_INTENTS))) == set()
