"""Scoring of contract answers against expected values, and the runner's selection."""

from __future__ import annotations

import pytest
from app.evals import mlflow_eval, scorers
from app.evals.answer_match import says_not_found, states_value
from app.evals.reliability import EvalCase, judge_trial, load_eval_set
from scripts.run_reliability_eval import _eval_set, _select


@pytest.mark.parametrize(
    ("answer", "value", "stated"),
    [
        ("Payment is due net 45 days.", "45", True),
        ("Terms are net-45.", "45", True),
        ("Contract SA-045 says 30 days.", "45", False),
        ("A 1.5% monthly charge.", "1.5", True),
        ("Interest is 1.25%.", "1.5", False),
        ("Two audits per year.", "2", True),
        ("Discount from USD 1,000,000.", "1000000", True),
        ("It ends on 30 June 2029.", "2029-06-30", True),
        ("It ends on June 30, 2029.", "2029-06-30", True),
        ("It ends on 30 June 2028.", "2029-06-30", False),
        ("Governed by German law.", "Germany", True),
        ("Governed by Swiss law.", "Germany", False),
        ("SA-008 and SA-016 have ended.", "SA-016", True),
    ],
)
def test_states_value(answer: str, value: str, stated: bool) -> None:
    assert states_value(answer, value) is stated


@pytest.mark.parametrize(
    ("answer", "not_found"),
    [
        ("The agreement does not specify a warranty period.", True),
        ("I found no contract passage that answers this question.", True),
        ("There is no late-delivery penalty clause in SA-039.", True),
        ("The warranty period is 24 months.", False),
        ("Payment is due within 30 days. Late payments cost 1.5%.", False),
    ],
)
def test_says_not_found(answer: str, not_found: bool) -> None:
    assert says_not_found(answer) is not_found


def _response(content: str, docs: int = 1, error: str | None = None) -> dict:
    return {
        "intent": "contract_query",
        "content": content,
        "rag_documents": [{"chunk_text": "x"}] * docs,
        "error": error,
    }


def _case(expect: str, *expected: str) -> EvalCase:
    return EvalCase("c", "q", "contract_query", expect, expected=expected)


@pytest.mark.parametrize(
    ("case", "response", "failure"),
    [
        (_case("answer", "45", "60"), _response("45 and 60 days"), None),
        (_case("answer", "45", "60"), _response("45 days"), "wrong_contract_value"),
        (_case("answer"), _response("anything"), None),
        (_case("answer", "45"), _response("45 days", docs=0), "no_contract_retrieved"),
        (_case("not_found"), _response("whatever", docs=0), None),
        (_case("not_found"), _response("The contract does not mention a warranty."), None),
        (_case("not_found"), _response("The warranty is 24 months."), "invented_contract_answer"),
        (
            _case("not_found"),
            _response("", docs=0, error="contract_search_unavailable"),
            "no_contract_retrieved",
        ),
    ],
)
def test_contract_verdicts(case: EvalCase, response: dict, failure: str | None) -> None:
    assert judge_trial(case, response) == failure
    # The MLflow path must see the expected values too.
    (record,) = mlflow_eval.reliability_records([case])
    again = scorers._case(record["inputs"], record["expectations"])
    assert judge_trial(again, response) == failure


def test_scorers_accept_an_honest_not_found() -> None:
    expectations = {"expected_intent": "contract_query", "expect": "not_found"}
    response = _response("No warranty clause.", docs=0)
    assert scorers.check_behaviour(response, expectations)[0]
    assert scorers.check_contract(response, expectations)[0]


def test_sample_covers_every_question_type() -> None:
    path, prefix = _eval_set("contracts")
    cases = load_eval_set(path)
    chosen = _select(cases, None, 10)
    assert len(chosen) == 10 and prefix == "erp-contract-questions"
    assert {c.category for c in chosen} == {c.category for c in cases}
    assert _select(cases, 3, None) == cases[:3] and _select(cases, None, None) == cases
    with pytest.raises(SystemExit):
        _select(cases, 3, 10)


def test_dataset_name_separates_the_two_sets() -> None:
    cases = [_case("answer", "45")]
    full = mlflow_eval.dataset_target(cases, "sha", subset=False, prefix="p")
    assert full == ("p", "sha")
    assert mlflow_eval.dataset_target(cases, "sha", subset=True, prefix="p")[0] == "p-subset"
