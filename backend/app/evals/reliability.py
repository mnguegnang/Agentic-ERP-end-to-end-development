"""Offline reliability evaluation helpers (P3 groundedness, P5 pass^k, P6 judges).

Pure functions plus thin MLflow glue. Nothing here calls an LLM: the runner
(``scripts/run_reliability_eval.py``) runs the agent and the judges, this
module only decides what a trial's outcome means and aggregates it.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.agents.answer_checks import ungrounded_numbers
from app.evals.answer_match import says_not_found, states_value

EVAL_SET_PATH = Path(__file__).resolve().parents[2] / "evals" / "reliability_eval_set.jsonl"

EXPECTATIONS = frozenset({"answer", "clarify", "help", "not_found"})
OK_SOLVER_STATUSES = frozenset({"OPTIMAL", "FEASIBLE"})
_NO_SOLVER = (None, "no_solver_needed")
_DEGRADED_PREFIXES = ("llm_synthesis_failed", "intent_classifier_unavailable")

SYNTHESIS_CONTEXT_SPAN = "synthesis_context"


@dataclass(frozen=True)
class EvalCase:
    """One frozen evaluation query and the behaviour it should produce.

    ``expect``: ``answer`` (a solved or retrieved answer), ``clarify`` (the
    query lacks required values, so the agent must ask for them), ``help``
    (a meta or off-topic question answered by the help node) or ``not_found``
    (the contracts do not cover it, and the answer must say so).

    ``expected``: values the answer must state. ``gold``: the (contract number,
    section) pairs that state them. ``category`` and ``kind`` group the report.
    """

    id: str
    query: str
    expected_intent: str
    expect: str
    category: str = ""
    kind: str = ""
    expected: tuple[str, ...] = ()
    gold: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "expected", tuple(self.expected))  # lists in the JSON file
        object.__setattr__(self, "gold", tuple((str(n), str(s)) for n, s in self.gold))
        if self.expect not in EXPECTATIONS:
            raise ValueError(f"{self.id}: expect must be one of {sorted(EXPECTATIONS)}")


def load_eval_set(path: Path = EVAL_SET_PATH) -> list[EvalCase]:
    with path.open(encoding="utf-8") as fh:
        return [EvalCase(**json.loads(line)) for line in fh if line.strip()]


# ── per-trial outcome ───────────────────────────────────────────────────────


def judge_trial(case: EvalCase, response: dict[str, Any]) -> str | None:
    """Failure category of one trial, or None when the trial succeeded.

    ``response`` is ``WsResponse.model_dump()``. The categories are the first
    open codes for error analysis; extend them after reading real traces.
    """
    error = response.get("error") or ""
    if error.startswith(_DEGRADED_PREFIXES):
        return "llm_unavailable"
    if response.get("intent") != case.expected_intent:
        return "wrong_intent"
    if case.expect == "help":
        return None

    status = (response.get("solver_result") or {}).get("status")
    if case.expect == "clarify":
        return None if status == "needs_clarification" else "missing_clarification"

    if status == "needs_clarification":
        return "unneeded_clarification"
    if status not in _NO_SOLVER and status not in OK_SOLVER_STATUSES:
        return "solver_not_optimal"
    if case.expected_intent == "contract_query" and (
        failure := _judge_contract_answer(case, response)
    ):
        return failure
    if not (response.get("answer_check") or {"passed": True}).get("passed", True):
        return "numeric_ungrounded"
    return None


def _judge_contract_answer(case: EvalCase, response: dict[str, Any]) -> str | None:
    content = str(response.get("content") or "")
    if case.expect == "not_found":
        if response.get("error"):  # an outage also finds nothing
            return "no_contract_retrieved"
        found_nothing = not response.get("rag_documents") or says_not_found(content)
        return None if found_nothing else "invented_contract_answer"
    if not response.get("rag_documents"):
        return "no_contract_retrieved"
    if not all(states_value(content, value) for value in case.expected):
        return "wrong_contract_value"
    return None


# ── aggregation ─────────────────────────────────────────────────────────────


def pass_hat_k(results: Sequence[Sequence[bool]], k: int) -> float:
    """pass^k: chance that all k i.i.d. trials of a task succeed, averaged over tasks.

    Definition from tau-bench (Yao et al. 2024, arXiv:2406.12045, §3). With n
    trials and c successes per task, C(c, k) / C(n, k) is the probability that
    k trials drawn without replacement all succeeded, an unbiased estimate of
    p^k. pass^1 is the plain success rate.
    """
    if not results:
        raise ValueError("no results")
    total = 0.0
    for trials in results:
        n, c = len(trials), sum(bool(t) for t in trials)
        if n < k:
            raise ValueError(f"need at least k={k} trials per task, got {n}")
        total += math.comb(c, k) / math.comb(n, k)
    return total / len(results)


def failure_table(records: Iterable[dict[str, Any]]) -> list[tuple[str, int, float]]:
    """(failure, count, share of failed trials), most frequent first."""
    counts = Counter(r["failure"] for r in records if r.get("failure"))
    failed = sum(counts.values())
    return [(f, n, n / failed) for f, n in counts.most_common()]


def binary_agreement(judge: Sequence[bool], human: Sequence[bool]) -> dict[str, float]:
    """Agreement of an LLM judge with human pass/fail labels (P6).

    ``True`` means "pass". Cohen's kappa corrects raw agreement for chance; it
    is NaN when either rater gives a single label to every item.
    """
    if len(judge) != len(human) or not judge:
        raise ValueError("judge and human labels must be non-empty and the same length")
    n = len(judge)
    agree = sum(j == h for j, h in zip(judge, human, strict=True)) / n
    pj, ph = sum(judge) / n, sum(human) / n
    expected = pj * ph + (1 - pj) * (1 - ph)
    kappa = (agree - expected) / (1 - expected) if expected < 1 else math.nan
    pos = [j for j, h in zip(judge, human, strict=True) if h]
    neg = [j for j, h in zip(judge, human, strict=True) if not h]
    return {
        "n": n,
        "agreement": agree,
        "cohen_kappa": kappa,
        "judge_true_positive_rate": sum(pos) / len(pos) if pos else math.nan,
        "judge_true_negative_rate": sum(not j for j in neg) / len(neg) if neg else math.nan,
    }


# ── MLflow: read what synthesis saw, score the numbers in the answer ────────


def synthesis_context_text(trace: Any) -> str | None:
    """Context the synthesis LLM received, from the last synthesis_context span."""
    spans = [s for s in trace.data.spans if s.name == SYNTHESIS_CONTEXT_SPAN]
    if not spans:
        return None
    outputs = spans[-1].outputs
    if isinstance(outputs, str):
        outputs = json.loads(outputs)
    return "\n\n".join(str(d.get("page_content", "")) for d in outputs or [])


def _answer_text(outputs: Any) -> str:
    if isinstance(outputs, dict):
        return str(outputs.get("final_response") or outputs.get("content") or "")
    return str(outputs or "")


def numeric_grounding_scorer() -> Any:
    """MLflow scorer: every number in the answer appears in the synthesis context."""
    from mlflow.entities import Feedback
    from mlflow.genai.scorers import scorer

    @scorer(name="numeric_grounding")
    def numeric_grounding(outputs: Any, trace: Any) -> Feedback:
        context = synthesis_context_text(trace)
        if context is None:
            return Feedback(value="yes", rationale="Deterministic reply: no LLM-written answer.")
        bad = ungrounded_numbers(_answer_text(outputs), context)
        if bad:
            return Feedback(value="no", rationale="Not in the context: " + ", ".join(bad))
        return Feedback(value="yes", rationale="Every number appears in the context.")

    return numeric_grounding
