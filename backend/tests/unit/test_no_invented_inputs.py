"""Without the language model, a missing value is asked for, never assumed.

"6000 units ... unit cost 5" was solved at cost 1.0 per unit: 6,000 instead of
30,000, called OPTIMAL and released without approval (evaluation 2026-12-23, K11).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from app.agents import orchestrator
from app.agents.orchestrator import _regex_extract_mcnf_params


@pytest.mark.parametrize(
    ("query", "cost"),
    [
        ("Route 6000 units from Plant P to Store R. Arc capacity 9000, unit cost 5.", 5),
        ("Route 3000 units from Hamburg to Berlin, capacity 5000, at 12 EUR per unit.", 12),
        (
            "Route 50 units from factory (node A) to DC (node B). Arc capacity 100, cost_per_unit=5.",
            5,
        ),
        ("Route 50 units from A to B, capacity 100, $2.50 per unit.", 2.5),
    ],
)
def test_complete_one_arc_request_is_parsed(query: str, cost: float) -> None:
    parsed = _regex_extract_mcnf_params(query)
    assert parsed is not None
    assert parsed.arcs[0].cost_per_unit == cost


@pytest.mark.parametrize(
    "query",
    [
        "Route 6000 units from P to R. Arc capacity 9000.",
        "Route 6000 units from P to R. Unit cost 5.",
        "Route goods from P to R. Arc capacity 9000, unit cost 5.",
        "Route 300 units from S1 to D1. Arcs: S1 to H capacity 400 cost 3, "
        "H to D1 capacity 400 cost 2, S1 to D1 capacity 100 cost 9.",
    ],
    ids=["no cost", "no capacity", "no demand", "several arcs"],
)
def test_incomplete_or_larger_request_is_not_guessed(query: str) -> None:
    assert _regex_extract_mcnf_params(query) is None


@pytest.mark.asyncio
async def test_outage_with_a_missing_cost_asks_instead_of_solving() -> None:
    down = AsyncMock(side_effect=RuntimeError("no model"))
    with (
        patch.object(orchestrator, "llm_classify_intent", new=down),
        patch.object(orchestrator, "_make_llm", side_effect=RuntimeError("no model")),
        patch.object(orchestrator, "solve_mcnf", side_effect=AssertionError("solver ran")),
    ):
        reply = await orchestrator.run_orchestrator(
            "min-cost network flow: route 6000 units from P to R, capacity 9000"
        )
    assert reply.solver_result["status"] == "needs_clarification"


@pytest.mark.asyncio
async def test_low_confidence_asks_back() -> None:
    from app.api.schemas import IntentClassification

    unsure = IntentClassification(
        intent="mcnf_solve", intent_confidence=0.4, ddd_context="logistics", reasoning="t"
    )
    with patch.object(orchestrator, "llm_classify_intent", new=AsyncMock(return_value=unsure)):
        reply = await orchestrator.run_orchestrator("do the thing")
    assert reply.intent == "unclear"
    assert reply.solver_result is None
