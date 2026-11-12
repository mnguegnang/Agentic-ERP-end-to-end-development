"""P3/P5/P6: offline reliability evaluation helpers (no LLM, no MLflow server)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from app.api.schemas import VALID_INTENTS
from app.evals.reliability import (
    EvalCase,
    binary_agreement,
    failure_table,
    judge_trial,
    load_eval_set,
    pass_hat_k,
    synthesis_context_text,
)

# ── the frozen evaluation set ───────────────────────────────────────────────


def test_eval_set_is_frozen_and_covers_every_intent() -> None:
    cases = load_eval_set()
    assert 50 <= len(cases) <= 100
    assert len({c.id for c in cases}) == len(cases)
    assert {c.expected_intent for c in cases} == set(VALID_INTENTS)
    assert {c.expect for c in cases} == {"answer", "clarify", "help"}


def test_eval_case_rejects_unknown_expectation() -> None:
    with pytest.raises(ValueError):
        EvalCase(id="x", query="q", expected_intent="kg_query", expect="maybe")


# ── pass^k (tau-bench §3): chance that all k i.i.d. trials succeed ──────────


def test_pass_hat_k_matches_the_combinatorial_estimator() -> None:
    results = [[True, True, True, True], [True, False, True, True]]
    assert pass_hat_k(results, 1) == pytest.approx((1 + 0.75) / 2)
    # case 2: C(3,2)/C(4,2) = 3/6
    assert pass_hat_k(results, 2) == pytest.approx((1 + 0.5) / 2)
    assert pass_hat_k(results, 4) == pytest.approx(0.5)


def test_pass_hat_k_needs_at_least_k_trials() -> None:
    with pytest.raises(ValueError):
        pass_hat_k([[True, True]], 3)


# ── per-trial success criteria and the failure frequency table ──────────────

_ANSWER = EvalCase(id="m1", query="q", expected_intent="mcnf_solve", expect="answer")
_CLARIFY = EvalCase(id="m2", query="q", expected_intent="vrp_route", expect="clarify")


def _resp(**kw: object) -> dict:
    base = {
        "intent": "mcnf_solve",
        "solver_result": {"status": "OPTIMAL", "total_cost": 10.0},
        "rag_documents": None,
        "error": None,
        "answer_check": {"passed": True},
    }
    return {**base, **kw}


@pytest.mark.parametrize(
    "case,resp,expected",
    [
        (_ANSWER, _resp(), None),
        (_ANSWER, _resp(intent="kg_query"), "wrong_intent"),
        (_ANSWER, _resp(error="llm_synthesis_failed: 429"), "llm_unavailable"),
        (_ANSWER, _resp(solver_result={"status": "INFEASIBLE"}), "solver_not_optimal"),
        (_ANSWER, _resp(answer_check={"passed": False}), "numeric_ungrounded"),
        (
            _ANSWER,
            _resp(solver_result={"status": "needs_clarification"}),
            "unneeded_clarification",
        ),
        (_CLARIFY, _resp(intent="vrp_route"), "missing_clarification"),
        (
            _CLARIFY,
            _resp(intent="vrp_route", solver_result={"status": "needs_clarification"}),
            None,
        ),
    ],
)
def test_judge_trial(case: EvalCase, resp: dict, expected: str | None) -> None:
    assert judge_trial(case, resp) == expected


def test_contract_answer_needs_retrieved_documents() -> None:
    case = EvalCase(id="c", query="q", expected_intent="contract_query", expect="answer")
    resp = _resp(intent="contract_query", solver_result=None, rag_documents=[])
    assert judge_trial(case, resp) == "no_contract_retrieved"


def test_failure_table_sorted_by_frequency() -> None:
    records = [{"failure": f} for f in ["a", "b", "a", None, "a", None]]
    assert failure_table(records) == [("a", 3, 0.75), ("b", 1, 0.25)]


# ── P6: judge validation against human labels ───────────────────────────────


def test_binary_agreement_reports_kappa_and_rates() -> None:
    judge = [True, True, False, False, True, False]
    human = [True, False, False, False, True, True]
    out = binary_agreement(judge, human)
    assert out["n"] == 6
    assert out["agreement"] == pytest.approx(4 / 6)
    # p_yes judge 3/6, human 3/6 → pe = .5 ; kappa = (4/6 - .5) / .5
    assert out["cohen_kappa"] == pytest.approx((4 / 6 - 0.5) / 0.5)
    assert out["judge_true_positive_rate"] == pytest.approx(2 / 3)
    assert out["judge_true_negative_rate"] == pytest.approx(2 / 3)


def test_binary_agreement_with_constant_labels_has_no_kappa() -> None:
    out = binary_agreement([True, True], [True, True])
    assert out["agreement"] == 1.0 and math.isnan(out["cohen_kappa"])


# ── P3: the synthesis context span and the numeric grounding scorer ─────────


def _span(name: str, outputs: object) -> SimpleNamespace:
    return SimpleNamespace(name=name, outputs=outputs)


def test_synthesis_context_is_read_from_the_last_matching_span() -> None:
    trace = SimpleNamespace(
        data=SimpleNamespace(
            spans=[
                _span("synthesis_context", [{"page_content": "old"}]),
                _span("synthesize", None),
                _span(
                    "synthesis_context",
                    [{"page_content": "total_cost 1000"}, {"page_content": "query"}],
                ),
            ]
        )
    )
    assert synthesis_context_text(trace) == "total_cost 1000\n\nquery"
    assert synthesis_context_text(SimpleNamespace(data=SimpleNamespace(spans=[]))) is None


def test_numeric_scorer_flags_invented_figures() -> None:
    pytest.importorskip("mlflow")
    from app.evals.reliability import numeric_grounding_scorer

    scorer = numeric_grounding_scorer()
    trace = SimpleNamespace(
        data=SimpleNamespace(spans=[_span("synthesis_context", [{"page_content": "cost 1000"}])])
    )
    good = scorer(outputs={"final_response": "It costs $1,000."}, trace=trace)
    bad = scorer(outputs={"final_response": "It costs $1,450."}, trace=trace)
    assert good.value == "yes" and bad.value == "no"
    assert "$1,450" in bad.rationale


def test_record_synthesis_context_is_a_no_op_without_mlflow_tracing() -> None:
    from app import mlflow_tracking

    fake = MagicMock()
    with (
        patch.dict(mlflow_tracking._state, {"configured": False}),
        patch.dict("sys.modules", {"mlflow": fake}),
    ):
        mlflow_tracking.record_synthesis_context("q", [("solver_output", "{}")])
    fake.start_span.assert_not_called()
