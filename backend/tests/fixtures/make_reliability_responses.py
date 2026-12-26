"""Regenerate reliability_responses.jsonl: one recorded response per eval row.

A deterministic fake agent (no LLM) that cycles through every judge_trial
outcome, so the A6 parity test (MLflow blueprint WP8) covers each failure code:

    python backend/tests/fixtures/make_reliability_responses.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_BACKEND))

from app.evals.reliability import load_eval_set  # noqa: E402

OUT = Path(__file__).with_name("reliability_responses.jsonl")
_OUTCOMES = (
    "ok",
    "wrong_intent",
    "llm_unavailable",
    "solver_not_optimal",
    "numeric_ungrounded",
    "ok",
    "unneeded_clarification",
    "no_contract",
)


def response_for(case, outcome: str) -> dict:
    intent = case.expected_intent
    r: dict = {"role": "assistant", "content": "answer", "intent": intent, "error": None}
    if case.expect == "help":
        r["content"] = "I can help with routing, scheduling and contracts."
    elif case.expect == "clarify":
        status = (
            "OPTIMAL"
            if outcome in ("solver_not_optimal", "unneeded_clarification")
            else ("needs_clarification")
        )
        r["solver_result"] = {"status": status}
    else:
        r["solver_result"] = (
            {"status": "OPTIMAL"}
            if intent.endswith(
                ("_solve", "_schedule", "_route", "_allocate", "_optimize", "_analyze")
            )
            else None
        )
        if intent == "contract_query" and outcome != "no_contract":
            r["rag_documents"] = [{"id": "11", "chunk_text": "penalty 2% per week"}]
        if outcome == "solver_not_optimal" and r["solver_result"]:
            r["solver_result"] = {"status": "INFEASIBLE"}
        if outcome == "unneeded_clarification":
            r["solver_result"] = {"status": "needs_clarification"}
        if outcome == "numeric_ungrounded":
            r["answer_check"] = {"passed": False}
    if outcome == "wrong_intent":
        r["intent"] = "kg_query" if intent != "kg_query" else "mcnf_solve"
    if outcome == "llm_unavailable":
        r["error"] = "llm_synthesis_failed: connection error"
    return r


def main() -> None:
    rows = []
    for i, case in enumerate(load_eval_set()):
        rows.append({"id": case.id, "response": response_for(case, _OUTCOMES[i % len(_OUTCOMES)])})
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
