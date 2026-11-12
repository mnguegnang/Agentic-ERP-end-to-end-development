"""LIVE: nightly reliability gate on a small slice of the frozen eval set (P3, P5).

Runs the help and clarification cases (cheap: 1 to 2 LLM calls each) k=2 times
and fails if pass^2 drops below the target. The full run, with the
groundedness judge and the error-analysis report, is
``python backend/scripts/run_reliability_eval.py``.

    pytest backend/tests/integration/test_reliability_eval_live.py -v -s
"""

from __future__ import annotations

import os

import pytest
from app.agents.orchestrator import run_orchestrator
from app.config import get_settings
from app.evals.reliability import judge_trial, load_eval_set, pass_hat_k

pytestmark = [
    pytest.mark.slow,
    pytest.mark.live_llm,
    pytest.mark.skipif(
        os.getenv("MOCK_LLM", "").lower() == "true" or not get_settings().github_token,
        reason="live LLM test: needs GITHUB_TOKEN and MOCK_LLM unset",
    ),
]

_K = 2
_TARGET = float(os.getenv("RELIABILITY_PASS_HAT_K_TARGET", "0.8"))


@pytest.mark.asyncio
async def test_help_and_clarification_pass_hat_k() -> None:
    cases = [c for c in load_eval_set() if c.expect in ("help", "clarify")]
    results, failures = [], []
    for case in cases:
        trials = []
        for _ in range(_K):
            response = (await run_orchestrator(case.query)).model_dump()
            failure = judge_trial(case, response)
            trials.append(failure is None)
            if failure:
                failures.append(f"{case.id}: {failure}")
        results.append(trials)
    score = pass_hat_k(results, _K)
    print(f"pass^{_K} = {score:.3f} over {len(cases)} cases; failures: {failures}")
    assert score >= _TARGET, failures
