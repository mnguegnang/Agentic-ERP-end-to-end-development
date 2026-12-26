"""User-facing invariants as MLflow regression tests (blueprint WP8).

Mocked LLM, deterministic scorers only, no quota. Each test runs the real
graph, then scores the response with ``mlflow.genai.evaluate`` so the verdict
is stored as an assessment in the plugin's test run.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import mlflow
from app.agents.orchestrator import Extraction, run_orchestrator
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from tests.integration.test_e2e_smoke import (
    _make_orchestrator_llm,
    _mcnf_params,
    _mock_settings,
    _patch_all,
)


@contextlib.contextmanager
def _agent(intent: str, answers: list[str], cost: float = 5.0, **settings: Any) -> Iterator[Any]:
    llm = _make_orchestrator_llm(intent=intent, mcnf_params=_mcnf_params(cost))
    llm.ainvoke = FakeListChatModel(responses=answers).ainvoke
    redis = MagicMock()
    redis.setex = AsyncMock(return_value=True)
    with contextlib.ExitStack() as stack:
        for p in _patch_all(orchestrator_llm=llm, settings=_mock_settings(**settings)):
            stack.enter_context(p)
        stack.enter_context(patch("app.agents.orchestrator._get_redis", return_value=redis))
        stack.enter_context(patch("app.agents.llm_fallback.make_fallback_llm", return_value=None))
        stack.enter_context(
            patch("app.agents.dspy_classifier.classify", new=AsyncMock(return_value=None))
        )
        yield llm


def _ask(query: str) -> dict:
    """Run the real graph synchronously (``@mlflow.test`` hides coroutines from pytest-asyncio)."""
    return asyncio.run(run_orchestrator(query)).model_dump()


def _verdict(name: str, outputs: dict, check: Any) -> str:
    @scorer(name=name)
    def _score(outputs: dict) -> Feedback:
        ok, why = check(outputs)
        return Feedback(value="yes" if ok else "no", rationale=why)

    result = mlflow.genai.evaluate(
        data=[{"inputs": {"query": "q"}, "outputs": outputs}], scorers=[_score]
    )
    return result.metrics.get(f"{name}/mean") == 1.0 and "yes" or "no"


@mlflow.test
def test_help_never_reaches_kg_or_solver() -> None:
    with _agent("out_of_scope_or_help", ["unused"]) as llm:
        out = _ask("What can this assistant do?")
    assert (
        _verdict(
            "help_is_deterministic",
            out,
            lambda o: (o["solver_result"] is None and o["kg_subgraph"] is None, "no KG, no solver"),
        )
        == "yes"
    )
    llm.with_structured_output.assert_called()  # classification only


@mlflow.test
def test_high_cost_mcnf_pauses_and_synthesises_nothing() -> None:
    with _agent(
        "mcnf_solve", ["SHOULD NOT APPEAR"], cost=300.0, human_approval_cost_threshold=1_000.0
    ):
        out = _ask("Route 50 units at unit cost 300, cost no object.")
    assert (
        _verdict(
            "pauses_for_approval",
            out,
            lambda o: (
                o["human_approval_required"] and "SHOULD NOT APPEAR" not in o["content"],
                "paused before synthesis",
            ),
        )
        == "yes"
    )


@mlflow.test
def test_clarification_never_runs_a_solver() -> None:
    with (
        _agent("vrp_route", ["unused"]),
        patch(
            "app.agents.orchestrator._extract_solver_params",
            new=AsyncMock(return_value=Extraction(None, "no depot given")),
        ),
        patch("app.agents.orchestrator._run_solver", new=AsyncMock()) as solver,
    ):
        out = _ask("Plan routes for my trucks")
    assert (
        _verdict(
            "clarifies_without_solving",
            out,
            lambda o: ((o["solver_result"] or {}).get("status") == "needs_clarification", "asks"),
        )
        == "yes"
    )
    solver.assert_not_called()


@mlflow.test
def test_invented_figure_is_replaced() -> None:
    invented = "The total cost is $1,450."
    with _agent("mcnf_solve", [invented, invented]):
        out = _ask("Route 50 units at unit cost 5 and least cost.")
    assert (
        _verdict(
            "no_invented_figure",
            out,
            lambda o: ("1,450" not in o["content"], "invented figure removed"),
        )
        == "yes"
    )
