"""Curated regression cases must be evaluable by the WP8 scorers (review F5).

Before: ``record_for`` stored only ``source_trace_id`` and ``intent_seen``, so
``failure_category`` / ``intent_match`` raised KeyError('expected_intent') on
every ``erp-regressions`` row and the curation loop never closed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("mlflow")

from app.evals.reliability import judge_trial  # noqa: E402
from app.evals.scorers import _case  # noqa: E402
from scripts import curate_regressions  # noqa: E402


def _trace(query: str = "Which suppliers provide bolts?") -> SimpleNamespace:
    info = SimpleNamespace(
        trace_id="tr-" + "c" * 32,
        request_preview=json.dumps({"query": query}),
        tags={"intent": "mcnf_solve", "degraded": "intent_keyword_fallback"},
    )
    return SimpleNamespace(info=info)


def test_curated_record_carries_the_labels_the_scorers_read() -> None:
    record = curate_regressions.record_for(_trace(), expected_intent="kg_query", expect="answer")
    case = _case(record["inputs"], record["expectations"])  # KeyError before the fix
    assert (case.expected_intent, case.expect) == ("kg_query", "answer")
    assert record["expectations"]["source_trace_id"] == "tr-" + "c" * 32
    assert record["expectations"]["case_id"] == "tr-" + "c" * 32
    # A wrong-intent answer is a failure for this case.
    assert judge_trial(case, {"intent": "mcnf_solve", "content": "x"}) is not None


def test_labels_are_validated() -> None:
    with pytest.raises(ValueError):
        curate_regressions.record_for(_trace(), expected_intent="not_an_intent", expect="answer")
    with pytest.raises(ValueError):
        curate_regressions.record_for(_trace(), expected_intent="kg_query", expect="maybe")
