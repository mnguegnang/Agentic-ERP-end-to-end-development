"""A unit cost the user never wrote must not price a plan (review 2026-12-26)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from app.agents import orchestrator
from app.agents.orchestrator import Extraction
from app.agents.stated_costs import unstated_costs
from app.api.schemas import (
    IntentClassification,
    SolveDisruptionInput,
    SolveMcnfInput,
    SolveMeioInput,
    SolveRobustInput,
)


def _mcnf(*costs: float, demand: float = 6000, capacity: float = 9000) -> SolveMcnfInput:
    return SolveMcnfInput.model_validate(
        {
            "nodes": ["P", "R"],
            "arcs": [
                {"from": "P", "to": "R", "capacity": capacity, "cost_per_unit": c} for c in costs
            ],
            "commodities": [{"source": "P", "sink": "R", "demand": demand}],
        }
    )


@pytest.mark.parametrize(
    ("query", "cost"),
    [
        ("Route 6000 units from P to R, capacity 9000, unit cost 5.", 5),
        ("Route 6000 units from P to R, capacity 9000, cost_per_unit=5.", 5),
        ("Route 6000 units from P to R, capacity 9000, at two dollars each.", 2),
        ("Route 6000 units from P to R, capacity 9000, at twenty-five euros per unit.", 25),
        ("Route 6000 units from P to R, capacity 9000, 50 cents per unit.", 0.5),
        ("Route 6000 units from P to R, capacity 9000, $2.50 each.", 2.5),
        ("Route 6000 units from P to R, capacity 9000, at 2,50 EUR per unit.", 2.5),
        ("Route 6000 units from P to R, capacity 9000, 5EUR per unit.", 5),
        ("Route 6000 units from P to R, capacity 9000, price $1,250.", 1250),
        ("Route 6000 units from P to R, capacity 9000, price 1.5k.", 1500),
        ("Route 6000 units from P to R, capacity 9000, transport is free.", 0),
        ("Route 6000 units from P to R (9000, 5).", 5),
        ("Route 6000 units from P to R, capacity 9000, unit cost 6000.", 6000),
        ("Route 6000 units from P to R, capacity 9000, cost per stage 1.", 1),
    ],
)
def test_stated_cost_is_accepted(query: str, cost: float) -> None:
    assert unstated_costs(query, _mcnf(cost)) == []


@pytest.mark.parametrize(
    ("query", "cost"),
    [
        ("Route 6000 units from P to R, capacity 9000.", 1),
        ("Route 6000 units from node 1 to node 2, capacity 9000.", 1),
        ("Route 6000 units from S1 to D1, capacity 9000.", 1),
        ("Route 6000 units over one arc from P to R, capacity 9000.", 1),
        ("Route 6000 units with 2 trucks from P to R, capacity 9000.", 2),
        ("Route 6000 units from P to R, capacity 9000.", 6000),
        ("Route 6000 units from P to R, capacity 9000.", 9000),
        ("Route 6000 units from P to R, capacity 9000.", 0),
        ("Route 6000 units from P to R at minimum cost, 95% on time, capacity 9000.", 95),
    ],
    ids=["none", "node label", "glued id", "one arc", "count", "demand", "capacity", "0", "%"],
)
def test_invented_cost_is_reported(query: str, cost: float) -> None:
    assert unstated_costs(query, _mcnf(cost)) == [cost]


def test_one_invented_cost_among_stated_ones_is_reported() -> None:
    query = "Route 6000 units from P to R. Road: capacity 9000, cost 5. Rail: capacity 9000."
    assert unstated_costs(query, _mcnf(5, 7)) == [7]


def test_other_priced_solvers_are_checked() -> None:
    robust = SolveRobustInput.model_validate(
        {"suppliers": [{"cost_mean": 10, "cost_uncertainty": 2, "capacity": 300}], "demand": 200}
    )
    assert unstated_costs("Allocate 200 units, supplier 1 cost 10 ± 2, capacity 300", robust) == []
    assert unstated_costs("Allocate 200 units, supplier 1 capacity 300", robust) == [10]

    meio = SolveMeioInput.model_validate(
        {
            "stages": [
                {"holding_cost": h, "demand_std": 20, "lead_time": t}
                for h, t in ((1, 3), (2, 2), (4, 1))
            ]
        }
    )
    stated = "3 stages with holding costs 1, 2 and 4, demand std 20, lead times 3, 2 and 1"
    assert unstated_costs(stated, meio) == []
    assert unstated_costs("3 stages with demand std 20, lead times 3, 2 and 1", meio) == [1, 2, 4]

    disruption = SolveDisruptionInput.model_validate(
        {
            "affected_components": ["C1"],
            "alt_suppliers": [{"id": "S1", "component": "C1", "cost": 5, "capacity": 60}],
            "demands": [{"component": "C1", "quantity": 50}],
        }
    )
    assert unstated_costs("Need 50 units of C1; S1 at cost 5, capacity 60", disruption) == []
    assert unstated_costs("Need 50 units of C1; S1 has capacity 60", disruption) == [5]


async def _run(intent: str, query: str, extracted: Any, solver: str) -> Any:
    classified = IntentClassification(
        intent=intent, intent_confidence=0.95, ddd_context="logistics", reasoning="t"
    )
    model = AsyncMock()
    model.ainvoke = AsyncMock(return_value=AsyncMock(content="Assessment from the graph."))
    with (
        patch.object(orchestrator, "llm_classify_intent", new=AsyncMock(return_value=classified)),
        patch.object(
            orchestrator,
            "_extract_solver_params",
            new=AsyncMock(return_value=Extraction(extracted)),
        ),
        patch.object(orchestrator, "_make_llm", return_value=model),
        patch.object(orchestrator, "kg_agent_node", new=AsyncMock(side_effect=lambda s: s)),
        patch.object(orchestrator, solver, side_effect=AssertionError("solver ran")),
    ):
        return await orchestrator.run_orchestrator(query)


@pytest.mark.asyncio
async def test_plan_with_an_invented_cost_is_refused() -> None:
    query = "Route 6000 units from P to R, capacity 9000."
    reply = await _run("mcnf_solve", query, _mcnf(1), "solve_mcnf")
    assert reply.solver_result["status"] == "needs_clarification"
    assert "unit cost" in reply.content
    assert reply.error  # not cached


@pytest.mark.asyncio
async def test_disruption_without_costs_gets_the_assessment_and_the_reason() -> None:
    extracted = SolveDisruptionInput.model_validate(
        {
            "affected_components": ["C1"],
            "alt_suppliers": [{"id": "S1", "component": "C1", "cost": 7, "capacity": 60}],
            "demands": [{"component": "C1", "quantity": 50}],
        }
    )
    query = "C1 is disrupted, we need 50 units. S1 has capacity 60."
    reply = await _run("disruption_resource", query, extracted, "solve_disruption")
    assert reply.solver_result["status"] == "no_solver_needed"
    assert "unit cost" in reply.solver_result["note"]
