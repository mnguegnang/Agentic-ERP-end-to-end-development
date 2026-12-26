"""P4: business-rule validation, bounded repair retry, and clarification instead of
silently running a solver on empty defaults."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from app.agents import orchestrator
from app.agents.orchestrator import (
    _extract_solver_params,
    solver_dispatch_node,
    synthesize_response,
)
from app.api.schemas import (
    SolveDisruptionInput,
    SolveMcnfInput,
    SolveMeioInput,
    SolveVrpInput,
)
from pydantic import ValidationError

# ── business rules the JSON schema cannot express ───────────────────────────

_VRP_OK = {
    "depot": 0,
    "locations": [
        {"id": "D", "x": 0, "y": 0, "demand": 0},
        {"id": "A", "x": 2, "y": 3, "demand": 40},
    ],
    "vehicle_capacity": 60,
    "num_vehicles": 1,
}


def test_valid_vrp_passes() -> None:
    SolveVrpInput.model_validate(_VRP_OK)


@pytest.mark.parametrize(
    "patch_,needle",
    [
        ({"depot": 5}, "depot"),
        (
            {
                "locations": [
                    {"id": "D", "x": 0, "y": 0, "demand": 10},
                    {"id": "A", "x": 2, "y": 3, "demand": 40},
                ]
            },
            "depot",
        ),
        (
            {
                "locations": [
                    {"id": "A", "x": 0, "y": 0, "demand": 0},
                    {"id": "A", "x": 2, "y": 3, "demand": 40},
                ]
            },
            "unique",
        ),
    ],
)
def test_invalid_vrp_rejected(patch_: dict, needle: str) -> None:
    with pytest.raises(ValidationError, match=needle):
        SolveVrpInput.model_validate({**_VRP_OK, **patch_})


def test_mcnf_arc_must_reference_known_nodes() -> None:
    with pytest.raises(ValidationError, match="unknown node"):
        SolveMcnfInput.model_validate(
            {
                "nodes": ["A", "B"],
                "arcs": [{"from": "A", "to": "C", "capacity": 10, "cost_per_unit": 1}],
                "commodities": [{"source": "A", "sink": "B", "demand": 5}],
            }
        )


def test_mcnf_source_must_differ_from_sink() -> None:
    with pytest.raises(ValidationError, match="differ"):
        SolveMcnfInput.model_validate(
            {
                "nodes": ["A", "B"],
                "arcs": [{"from": "A", "to": "B", "capacity": 10, "cost_per_unit": 1}],
                "commodities": [{"source": "A", "sink": "A", "demand": 5}],
            }
        )


@pytest.mark.parametrize(
    "preds,needle", [([[], [7]], "out of range"), ([[1], [0]], "cycle"), ([[0], []], "itself")]
)
def test_meio_predecessors_must_form_a_dag(preds: list, needle: str) -> None:
    stages = [
        {"holding_cost": 1, "demand_std": 1, "lead_time": 1, "predecessors": p} for p in preds
    ]
    with pytest.raises(ValidationError, match=needle):
        SolveMeioInput.model_validate({"stages": stages})


def test_disruption_demand_must_be_for_an_affected_component() -> None:
    with pytest.raises(ValidationError, match="affected"):
        SolveDisruptionInput.model_validate(
            {
                "affected_components": ["C1"],
                "alt_suppliers": [{"id": "S", "component": "C1", "cost": 1, "capacity": 5}],
                "demands": [{"component": "C9", "quantity": 3}],
            }
        )


# ── the repair loop ─────────────────────────────────────────────────────────


def _vrp_error() -> ValidationError:
    try:
        SolveVrpInput.model_validate({**_VRP_OK, "depot": 5})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a validation error")


def _structured(*results: object) -> tuple[MagicMock, MagicMock]:
    structured = MagicMock()
    structured.ainvoke = AsyncMock(side_effect=list(results))
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    return llm, structured


@pytest.mark.asyncio
async def test_validation_error_is_fed_back_once_and_repaired() -> None:
    good = SolveVrpInput.model_validate(_VRP_OK)
    llm, structured = _structured(_vrp_error(), good)
    with patch("app.agents.orchestrator._make_llm", return_value=llm):
        result = await _extract_solver_params("q", SolveVrpInput, "extract")
    assert result.value == good and result.problem is None
    retry_prompt = structured.ainvoke.await_args_list[1].args[0][-1].content
    assert "depot" in retry_prompt


@pytest.mark.asyncio
async def test_no_structured_output_counts_as_a_failure() -> None:
    good = SolveVrpInput.model_validate(_VRP_OK)
    llm, structured = _structured(None, good)
    with patch("app.agents.orchestrator._make_llm", return_value=llm):
        result = await _extract_solver_params("q", SolveVrpInput, "extract")
    assert result.value == good
    assert structured.ainvoke.await_count == 2


@pytest.mark.asyncio
async def test_retries_are_bounded() -> None:
    llm, structured = _structured(_vrp_error(), _vrp_error(), _vrp_error())
    with patch("app.agents.orchestrator._make_llm", return_value=llm):
        result = await _extract_solver_params("q", SolveVrpInput, "extract")
    assert result.value is None and "depot" in result.problem
    assert structured.ainvoke.await_count == 2  # first try + one repair


@pytest.mark.asyncio
async def test_llm_outage_is_not_retried() -> None:
    llm, structured = _structured(RuntimeError("timeout"))
    with patch("app.agents.orchestrator._make_llm", return_value=llm):
        result = await _extract_solver_params("q", SolveVrpInput, "extract")
    assert result.value is None and result.llm_unavailable is True
    assert structured.ainvoke.await_count == 1


@pytest.mark.parametrize("method,expected", [("json_schema", True), ("function_calling", False)])
@pytest.mark.asyncio
async def test_strict_schema_mode_is_config_gated(method: str, expected: bool) -> None:
    llm, _ = _structured(SolveVrpInput.model_validate(_VRP_OK))
    settings = MagicMock()
    settings.llm_structured_output_method = method
    # Strict JSON schema applies to an OpenAI-compatible primary (Anthropic: tool calling).
    settings.llm_provider = "openai_compatible"
    settings.llm_via_gateway = False
    with (
        patch("app.agents.orchestrator._make_llm", return_value=llm),
        patch("app.agents.orchestrator.get_settings", return_value=settings),
        patch("app.agents.llm_factory.get_settings", return_value=settings),
    ):
        await _extract_solver_params("q", SolveVrpInput, "extract")
    kwargs = llm.with_structured_output.call_args.kwargs
    assert (kwargs.get("method") == "json_schema" and kwargs.get("strict") is True) is expected


# ── failure → a clarification question, never a solver run on empty input ──


def _dispatch_state(intent: str) -> dict:
    return {
        "messages": [{"role": "user", "content": "Plan routes for my trucks"}],
        "intent": intent,
        "human_approval_required": False,
        "error": None,
    }


@pytest.mark.asyncio
async def test_failed_extraction_asks_for_clarification_without_solving() -> None:
    llm, _ = _structured(_vrp_error(), _vrp_error())
    settings = MagicMock()
    settings.human_approval_cost_threshold = 10_000.0
    with (
        patch("app.agents.orchestrator._make_llm", return_value=llm),
        patch("app.agents.orchestrator.get_settings", return_value=settings),
        patch("app.agents.orchestrator.solve_vrp", side_effect=AssertionError("solver ran")),
    ):
        out = await solver_dispatch_node(_dispatch_state("vrp_route"))
    so = out["solver_output"]
    assert so["status"] == "needs_clarification"
    assert "depot" in so["clarification"]
    assert out["error"] is not None  # never cached

    synth_llm = MagicMock()
    synth_llm.ainvoke = AsyncMock(side_effect=AssertionError("synthesis LLM called"))
    with patch("app.agents.orchestrator.with_quota_fallback", return_value=synth_llm):
        final = await synthesize_response({**out, "kg_subgraph": None, "rag_documents": None})
    assert final["final_response"] == so["clarification"]


@pytest.mark.asyncio
async def test_mcnf_still_uses_regex_fallback_before_asking() -> None:
    llm, _ = _structured(RuntimeError("429"))
    settings = MagicMock()
    settings.human_approval_cost_threshold = 10_000.0
    state = _dispatch_state("mcnf_solve")
    state["messages"] = [
        {
            "role": "user",
            "content": "Route 500 units from factory (node A) to customer (node B). "
            "Arc capacity 1000, cost_per_unit=2.",
        }
    ]
    with (
        patch("app.agents.orchestrator._make_llm", return_value=llm),
        patch("app.agents.orchestrator.get_settings", return_value=settings),
    ):
        out = await solver_dispatch_node(state)
    assert out["solver_output"]["status"] == "OPTIMAL"
    assert out["solver_output"]["total_cost"] == pytest.approx(1000.0)


def test_module_exposes_retry_budget() -> None:
    assert orchestrator._MAX_EXTRACTION_ATTEMPTS == 2


_SOLVERS = (
    "solve_mcnf",
    "solve_jsp",
    "solve_vrp",
    "solve_robust_minmax",
    "solve_meio_gsm",
    "analyze_bullwhip",
    "solve_disruption",
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "intent",
    [
        "mcnf_solve",
        "jsp_schedule",
        "vrp_route",
        "robust_allocate",
        "meio_optimize",
        "bullwhip_analyze",
    ],
)
async def test_no_solver_runs_on_empty_inputs_for_any_intent(intent: str) -> None:
    """Review item 4: a failed extraction never yields a trivial OPTIMAL."""
    from contextlib import ExitStack

    from app.agents.orchestrator import Extraction

    failed = Extraction(value=None, problem="missing fields")
    settings = MagicMock()
    settings.human_approval_cost_threshold = 10_000.0
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "app.agents.orchestrator._extract_solver_params",
                new=AsyncMock(return_value=failed),
            )
        )
        stack.enter_context(
            patch(
                "app.agents.orchestrator._extract_mcnf_params",
                new=AsyncMock(return_value=failed),
            )
        )
        stack.enter_context(patch("app.agents.orchestrator.get_settings", return_value=settings))
        for name in _SOLVERS:
            stack.enter_context(
                patch(f"app.agents.orchestrator.{name}", side_effect=AssertionError(name))
            )
        out = await solver_dispatch_node(_dispatch_state(intent))
    assert out["solver_output"]["status"] == "needs_clarification"
    assert out["solver_output"].get("status") != "OPTIMAL"
    assert out["error"] == "param_extraction_failed"
