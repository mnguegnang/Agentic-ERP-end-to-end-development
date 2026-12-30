"""Code scorers for ``mlflow.genai.evaluate`` (MLflow blueprint WP8).

Deterministic checks only; every pass/fail scorer returns ``Feedback`` with
value ``"yes"``/``"no"`` (MLflow aggregates those; stored "pass"/"fail" can drop
out of aggregates). ``failure_category`` returns the ``judge_trial`` failure
code, so the failure taxonomy keeps one source of truth.

``outputs`` is ``WsResponse.model_dump()``; ``expectations`` holds
``expected_intent`` and ``expect`` (answer / clarify / help / not_found) from the
dataset, and for contract questions the ``expected`` values.
"""

from __future__ import annotations

import re
from typing import Any

from app.evals.reliability import OK_SOLVER_STATUSES, EvalCase, judge_trial

#: Words that mention the approval process. The synthesis prompt forbids them
#: unless the context carries a ``NOTE:`` line (approval status). Tuned on the
#: 55-row reliability set: none of its non-approval answers needs them.
APPROVAL_WORDS = re.compile(
    r"\b(approv\w*|manager|sign[- ]?off|human[- ]review|authori[sz]\w*)\b", re.IGNORECASE
)
FAILURE_NONE = "none"


def _case(inputs: dict[str, Any], expectations: dict[str, Any]) -> EvalCase:
    return EvalCase(
        id=str(expectations.get("case_id", "row")),
        query=str((inputs or {}).get("query", "")),
        expected_intent=str(expectations["expected_intent"]),
        expect=str(expectations["expect"]),
        expected=tuple(expectations.get("expected") or ()),
    )


def _yes_no(ok: bool, rationale: str) -> Any:
    from mlflow.entities import Feedback

    return Feedback(value="yes" if ok else "no", rationale=rationale)


def check_intent(outputs: dict[str, Any], expectations: dict[str, Any]) -> tuple[bool, str]:
    got, want = outputs.get("intent"), expectations.get("expected_intent")
    return got == want, f"intent {got!r}, expected {want!r}"


def check_behaviour(outputs: dict[str, Any], expectations: dict[str, Any]) -> tuple[bool, str]:
    """answer / clarify / help, judged from the response shape."""
    status = (outputs.get("solver_result") or {}).get("status")
    if status == "needs_clarification":
        got = "clarify"
    elif outputs.get("intent") in ("out_of_scope_or_help", "unclear"):
        got = "help"
    else:
        got = "answer"
    want = expectations.get("expect")
    if want == "not_found" and got == "answer":
        # Same response shape as an answer; failure_category judges the content.
        got = "not_found"
    return got == want, f"behaviour {got!r}, expected {want!r}"


def check_solver_status(outputs: dict[str, Any]) -> tuple[bool, str]:
    status = (outputs.get("solver_result") or {}).get("status")
    if status in (None, "no_solver_needed", "needs_clarification"):
        return True, f"no solver result to judge ({status})"
    return status in OK_SOLVER_STATUSES, f"solver status {status!r}"


def check_contract(outputs: dict[str, Any], expectations: dict[str, Any]) -> tuple[bool, str]:
    if expectations.get("expected_intent") != "contract_query":
        return True, "not a contract question"
    if expectations.get("expect") == "not_found":
        return True, "the contracts do not cover this question"
    n = len(outputs.get("rag_documents") or [])
    return n > 0, f"{n} contract chunks retrieved"


def check_no_unrequested_approval(outputs: dict[str, Any], context: str | None) -> tuple[bool, str]:
    """Deterministic version of the synthesis rule on approval mentions."""
    if outputs.get("human_approval_required") or (context and "NOTE:" in context):
        return True, "approval is part of this answer's context"
    hits = sorted({m.group(0).lower() for m in APPROVAL_WORDS.finditer(outputs.get("content", ""))})
    return not hits, ("mentions " + ", ".join(hits)) if hits else "no approval mention"


def build_scorers() -> list[Any]:
    """The WP8 code scorers, plus the existing numeric grounding scorer."""
    from mlflow.entities import Feedback
    from mlflow.genai.scorers import scorer

    from app.evals.reliability import numeric_grounding_scorer, synthesis_context_text

    @scorer(name="intent_match")
    def intent_match(outputs: dict, expectations: dict) -> Feedback:
        return _yes_no(*check_intent(outputs, expectations))

    @scorer(name="expected_behaviour")
    def expected_behaviour(outputs: dict, expectations: dict) -> Feedback:
        return _yes_no(*check_behaviour(outputs, expectations))

    @scorer(name="solver_status_ok")
    def solver_status_ok(outputs: dict) -> Feedback:
        return _yes_no(*check_solver_status(outputs))

    @scorer(name="contract_retrieved")
    def contract_retrieved(outputs: dict, expectations: dict) -> Feedback:
        return _yes_no(*check_contract(outputs, expectations))

    @scorer(name="no_unrequested_approval_mention")
    def no_unrequested_approval_mention(outputs: dict, trace: Any = None) -> Feedback:
        context = synthesis_context_text(trace) if trace is not None else None
        return _yes_no(*check_no_unrequested_approval(outputs, context))

    @scorer(name="failure_category")
    def failure_category(inputs: dict, outputs: dict, expectations: dict) -> Feedback:
        code = judge_trial(_case(inputs, expectations), outputs) or FAILURE_NONE
        return Feedback(value=code, rationale="judge_trial failure code")

    return [
        intent_match,
        expected_behaviour,
        solver_status_ok,
        contract_retrieved,
        no_unrequested_approval_mention,
        failure_category,
        numeric_grounding_scorer(),
    ]
