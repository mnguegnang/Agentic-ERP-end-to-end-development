---
name: baseline
description: Test baseline captured 2026-11-12 before the reliability work (P1-P7), and the command that reproduces it
metadata:
  type: project
---

Captured 2026-11-12, before any reliability edit.

Command (venv `agentic-erp-dev`, ~8 min, dominated by test_e2e_smoke.py):

    MOCK_LLM=true MOCK_NEO4J=true pytest backend/tests/unit \
      backend/tests/integration/test_agent_eval.py backend/tests/integration/test_e2e_smoke.py \
      backend/tests/integration/test_baseline_chain.py backend/tests/red_team -q -rA

Baseline: 440 passed, 0 failed. After the session: 532 passed, 0 failed.

**Why:** regressions are measured as a diff of test-ID sets, not a pass count.
**How to apply:** re-capture before the next fix batch if the code moved since.
