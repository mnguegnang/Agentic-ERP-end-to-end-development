---
name: review-summary
description: 2026-11-12 sessions: chat stop/new chat, MLflow, reliability P1-P7, then latency/KG/cache/event-loop fixes, with open items
metadata:
  type: project
---

## Review Complete (2026-11-12)
- Findings fixed: P1, P2, P4 (High, Confirmed); P3/P5/P6 and P7a built, not run (Medium).
- Pre-existing, not fixed: pip-audit advisories in pinned deps (Medium).
- Test suite: baseline 440 pass / 0 fail → 532 pass / 0 fail; broke: none (2 tests intentionally changed).
- Gates re-run: ruff, black, mypy, bandit, tsc clean; gitleaks no leaks; pip-audit advisories (pre-existing).
- Error analysis: not run (needs live quota). Measurement validity: no judge validated yet.
- Details: project `Review_Log.md`.

Open items:
- Recompile `compiled_intent_classifier.json` (11 labels) and re-measure README CV figure on the 110-row set.
- Run `test_structured_output_live.py` before enabling `structured_output_method: json_schema`.
- Run `run_reliability_eval.py`, then label with `judge_validation.py` before gating on the judge.
- `seed_contracts --contextualize`: keep only if CRAG Recall@5 improves.
- Synthesis still sees 1 contract chunk of 500 characters (R4); not changed.

## Later session (2026-11-12): slow chatbot + items 1-4
- Fixed: bounded timeouts + 120 s request deadline; KG schema whitelist + full-text entity resolution + validated depth; scoped FLAT-index cache (Redis 8.2); solvers/embedding/rerank in threads; dead Dockerfile.worker removed.
- Live: replies 1.3 s / 4.8 s with LLM unreachable (was ~3.5 min). VPN DNS still blocks GitHub Models: user action.
- Open: frontend sends no `?token=` yet (all chats share the public scope); PyTorch GIL release unverified; process pool if pure-Python CPU work grows.
