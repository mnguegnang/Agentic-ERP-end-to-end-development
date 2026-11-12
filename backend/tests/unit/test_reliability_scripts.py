"""Glue of the reliability scripts, driven by a fake agent (no LLM, no services)."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from app.api.schemas import WsResponse
from app.evals.reliability import EvalCase

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run_eval = _load("run_reliability_eval")
judge_validation = _load("judge_validation")

_CASES = [
    EvalCase(
        id="h1", query="What can you do?", expected_intent="out_of_scope_or_help", expect="help"
    ),
    EvalCase(id="v1", query="Plan routes", expected_intent="vrp_route", expect="clarify"),
]


@pytest.mark.asyncio
async def test_trials_summary_and_error_analysis() -> None:
    calls = {"n": 0}

    async def fake_agent(query: str) -> WsResponse:
        calls["n"] += 1
        if query == "What can you do?":
            return WsResponse(content="help", intent="out_of_scope_or_help")
        # flaky: asks for clarification on odd calls only
        status = "needs_clarification" if calls["n"] % 2 else "OPTIMAL"
        return WsResponse(content="x", intent="vrp_route", solver_result={"status": status})

    with patch("app.agents.orchestrator.run_orchestrator", fake_agent):
        records = await run_eval._run_trials(_CASES, k=2, tracing=False)

    assert len(records) == 4
    summary = run_eval._summarise(_CASES, records, k=2)
    assert summary["pass_hat_1"] == pytest.approx((1 + 0.5) / 2)
    assert summary["pass_hat_2"] == pytest.approx((1 + 0) / 2)
    assert summary["failures"] == [{"failure": "missing_clarification", "count": 1, "share": 1.0}]
    report = run_eval._error_analysis(summary, records)
    assert "| missing_clarification | 1 | 100% |" in report
    assert "`v1` trial 2" in report


def test_score_reads_a_labelled_sheet(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    sheet = tmp_path / "s.csv"
    rows = [("yes", "yes"), ("no", "no"), ("yes", "no"), ("no", "no"), ("yes", ""), ("yes", "yes")]
    with sheet.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["judge_grounded", "human_grounded"])
        w.writerows(rows)
    assert judge_validation.score(sheet, "judge_grounded", "human_grounded", None) == 0
    out = capsys.readouterr().out
    assert '"n": 5' in out and "1 rows skipped" in out
    assert judge_validation.score(sheet, "judge_grounded", "human_grounded", 0.99) == 1


def test_stratified_sample_spreads_across_intents() -> None:
    records = [{"expected_intent": i, "id": n} for i in ("a", "b", "c") for n in range(10)]
    picked = judge_validation._stratified_sample(records, 6, seed=1)
    assert sorted(r["expected_intent"] for r in picked) == ["a", "a", "b", "b", "c", "c"]
