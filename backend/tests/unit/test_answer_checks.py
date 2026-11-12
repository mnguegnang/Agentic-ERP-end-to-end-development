"""P2: every number in a synthesized answer must appear in the context the LLM saw."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from app.agents.answer_checks import extract_numbers, solver_context, ungrounded_numbers
from app.agents.orchestrator import synthesize_response

# ── number extraction ────────────────────────────────────────────────────────


def test_extracts_currency_percent_and_scaled_numbers() -> None:
    found = {
        m.raw: m.value for m in extract_numbers("Cost $1,234.56, fill 12.5%, about 1.2 million")
    }
    assert found["$1,234.56"] == pytest.approx(1234.56)
    assert found["12.5%"] == pytest.approx(12.5)
    assert found["1.2 million"] == pytest.approx(1_200_000)


@pytest.mark.parametrize("text", ["supplier S1", "part C-007", "BRG-001", "the 2nd plant", "Q3"])
def test_identifiers_are_not_numbers(text: str) -> None:
    assert extract_numbers(text) == []


# ── grounding against the context ───────────────────────────────────────────

_CTX = "Original query: Route 500 units\n\nSolver result: " + json.dumps(
    {"status": "OPTIMAL", "total_cost": 1234.567, "service_level": 0.25}
)


def test_numbers_copied_from_context_are_grounded() -> None:
    answer = "Routing 500 units costs $1,234.57 (rounded: $1,235) at a 25% service level."
    assert ungrounded_numbers(answer, _CTX) == []


def test_invented_number_is_flagged() -> None:
    assert ungrounded_numbers("The total cost is $1,300.", _CTX) == ["$1,300"]


def test_small_counts_are_ignored_but_large_ones_checked() -> None:
    assert ungrounded_numbers("Use 3 trucks.", _CTX) == []
    assert ungrounded_numbers("Use 15 trucks.", _CTX) == ["15"]


# ── the solver result reaches the LLM without blind truncation ──────────────


def test_large_solver_output_keeps_every_key_field() -> None:
    big = {"status": "OPTIMAL", "total_cost": 98765.4, "flows": [{"i": i} for i in range(500)]}
    ctx = solver_context(big, budget=2000)
    assert len(ctx) <= 2000
    assert "98765.4" in ctx and "OPTIMAL" in ctx
    assert "flows_omitted" in ctx


# ── synthesize_response: regenerate once, then fall back ────────────────────


def _state(**extra: object) -> dict:
    return {
        "messages": [{"role": "user", "content": "Route 500 units from A to B"}],
        "intent": "mcnf_solve",
        "solver_output": {"status": "OPTIMAL", "total_cost": 1000.0},
        "kg_subgraph": None,
        "rag_documents": None,
        "rag_evaluation": None,
        "human_approval_required": False,
        "approval_status": None,
        "error": None,
        **extra,
    }


def _llm(*answers: str) -> MagicMock:
    llm = MagicMock()
    llm.ainvoke = AsyncMock(side_effect=[MagicMock(content=a) for a in answers])
    return llm


@pytest.mark.asyncio
async def test_grounded_answer_is_kept_with_one_call() -> None:
    llm = _llm("Routing 500 units costs $1,000.")
    with patch("app.agents.orchestrator.with_quota_fallback", return_value=llm):
        out = await synthesize_response(_state())
    assert out["final_response"] == "Routing 500 units costs $1,000."
    assert llm.ainvoke.await_count == 1
    assert out["answer_check"]["passed"] is True
    assert out["error"] is None


@pytest.mark.asyncio
async def test_invented_number_triggers_one_regeneration_naming_it() -> None:
    llm = _llm("It costs $1,450.", "Routing 500 units costs $1,000.")
    with patch("app.agents.orchestrator.with_quota_fallback", return_value=llm):
        out = await synthesize_response(_state())
    assert out["final_response"] == "Routing 500 units costs $1,000."
    retry_prompt = llm.ainvoke.await_args_list[1].args[0][-1].content
    assert "$1,450" in retry_prompt
    assert out["answer_check"] == {
        "passed": True,
        "regenerated": True,
        "ungrounded_first": ["$1,450"],
        "ungrounded_final": [],
    }


@pytest.mark.asyncio
async def test_still_ungrounded_falls_back_to_solver_rendering() -> None:
    llm = _llm("It costs $1,450.", "It costs $1,460.")
    with patch("app.agents.orchestrator.with_quota_fallback", return_value=llm):
        out = await synthesize_response(_state())
    text = out["final_response"]
    assert "1,450" not in text and "1,460" not in text
    assert "1,000" in text and "OPTIMAL" in text
    assert out["error"] == "numeric_check_failed"  # keeps it out of the cache


@pytest.mark.asyncio
async def test_fallback_still_states_pending_approval() -> None:
    llm = _llm("It costs $99,999.", "It costs $88,888.")
    state = _state(
        solver_output={"status": "OPTIMAL", "total_cost": 25000.0},
        human_approval_required=True,
    )
    with patch("app.agents.orchestrator.with_quota_fallback", return_value=llm):
        out = await synthesize_response(state)
    assert "approval" in out["final_response"].lower()
    assert "25,000" in out["final_response"]


@pytest.mark.asyncio
async def test_without_solver_the_answer_is_kept_with_a_warning() -> None:
    llm = _llm("Payment is due in 45 days.", "Payment is due in 45 days.")
    state = _state(
        intent="contract_query",
        solver_output=None,
        rag_documents=[{"chunk_text": "Payment terms: net 30 days from invoice."}],
        rag_evaluation="correct",
    )
    with patch("app.agents.orchestrator.with_quota_fallback", return_value=llm):
        out = await synthesize_response(state)
    assert out["final_response"].startswith("Payment is due in 45 days.")
    assert "could not be verified" in out["final_response"]
    assert "45" in out["final_response"].split("could not be verified")[1]
