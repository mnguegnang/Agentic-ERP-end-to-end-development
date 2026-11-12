# Review log

## 2026-11-12: chat stop, new conversation, MLflow (user-requested changes, LEAD mode)

Baseline before any edit: `pytest backend/tests/unit/` 134 passed, 0 failed.

### 1. Stop an in-flight chat request
- Change: `/ws/chat` runs each answer as a task. A `{"type": "stop", "request_id"}` frame cancels it, replies echo `request_id`, and a disconnect cancels running work. The frontend shows a Stop button (and Esc) while loading and drops replies to stopped requests.
- Limit: cancellation takes effect at the next `await`. A step already executing finishes and its result is discarded. A HiTL record already written to Redis before a stop stays until its 24 h TTL.
- Files: `backend/app/api/routes_chat.py`, `backend/app/api/schemas.py`, `frontend/src/App.tsx`, `frontend/src/components/ChatPanel.tsx`, `frontend/src/types.ts`, `backend/tests/unit/test_chat_stop.py` (6 tests).
- Evidence: headless Chrome against the real route with a stubbed orchestrator. The server log showed `CANCELLED` for both the Stop click and Esc.

### 2. New conversation
- Change: "New chat" header button clears messages, solver panel, KG panel and the `erp-chat-history` localStorage entry. It asks for confirmation when an approval is pending.
- Cause of the report: history lives in browser localStorage, so restarting Docker never cleared it.

### 3. MLflow (opt-in)
- Change: `backend/app/mlflow_tracking.py` enables `mlflow.langchain.autolog()` at startup and logs the intent CV run when `MLFLOW_TRACKING_URI` is set. No-op when unset or when mlflow is not installed. Compose gains an `mlflow` service (v3.18.0, port 5000).
- Files: `backend/app/mlflow_tracking.py`, `backend/app/main.py`, `backend/app/config.py`, `backend/scripts/crossval_intent_classifier.py`, `backend/requirements.txt`, `.env.example`, `docker/docker-compose.yml`, `backend/tests/unit/test_mlflow_tracking.py` (6 tests).
- Evidence: real MLflow 3.18.0 server plus real LangGraph 0.2.60 with a fake chat model. Traces were persisted and read back, including a run paused by `interrupt()`. An unlisted Host header got 403 and `mlflow:5000` got 200 with `--allowed-hosts`.
- Open: MLflow warns that LangChain autologging is tested with langchain 1.0.4 or newer (installed 0.3.13). An unreachable server is retried for about 4 minutes in a background thread. The rebuilt Docker stack is untested.

### Regression guard
fixed 0 | broke 0 | pre-existing failures 0. Collected: 134 → 146. ruff, black, mypy clean; `tsc --noEmit` clean. pip-audit, gitleaks and mutation testing not run.

## 2026-11-12: response reliability improvements P1 to P7 (LEAD mode, Test-First)

Source: `Response_Reliability_Improvements.md` (local, gitignored). User decisions: Test-First delivery; build but do not run anything that spends LLM quota or needs human labels; add an 11th intent.

Baseline before any edit: 440 passed, 0 failed (unit, `test_agent_eval.py`, `test_e2e_smoke.py`, `test_baseline_chain.py`, `red_team/`; `MOCK_LLM=true MOCK_NEO4J=true`).

### P1. Deterministic help, clarification and outage replies (High, Confirmed)
- Evidence: `classify_intent` set confidence 0.0 only in its keyword-fallback branch; `route_by_intent` sent `unclear` to `kg_agent` → `solver_dispatch` (`no_solver_needed`); the "Analysis complete. Solver status: …" text existed only in the `except` of `synthesize_response`. Reproduction: `test_help_routing.py`, 10 tests, red before the fix (collection error: `clarify_or_help_node` missing).
- Fix: new intent `out_of_scope_or_help` (schema, prompt, RBAC, frontend badge); `unclear` and `out_of_scope_or_help` route to `clarify_or_help_node` → END (no LLM). The keyword fallback sets `classifier_degraded`, and the help node then reports the outage and marks the reply uncacheable. The degraded synthesis reply now says the model was unavailable and shows the raw results (`agents/help_text.py`). The labelled gate grew from 100 to 110 rows. The DSPy loader warns when the compiled artifact predates a label.
- Changed expectation: `test_route_by_intent_all_intents[unclear-kg_query]` is now `[unclear-help]`.
- Open: `compiled_intent_classifier.json` must be recompiled, and the README CV figure (91.0% → 99.0%) re-measured on the 110-row set. Both spend quota.

### P2. Numeric grounding of synthesized answers (High, Confirmed)
- Evidence: synthesis received `json.dumps(solver_out)[:800]`, and nothing checked the answer's numbers. Reproduction: `test_answer_checks.py`, 15 tests, red before the fix.
- Fix: `agents/answer_checks.py` extracts the numbers in an answer and accepts one only if a context number equals it at the precision shown. It ignores identifiers and bare integers ≤ 10. `synthesize_response` regenerates once naming the bad figures. If they persist, a solver answer is replaced by the rendered solver result and other answers get a visible warning (`error=numeric_check_failed`, never cached). The solver context is now compact JSON within a 6,000-character budget that keeps every scalar. The prompt forbids new totals and percentages.
- Live check (fake chat model, real LangGraph): `$1,450` was flagged and replaced by `$1,000` on the regeneration.

### P4. Strict extraction, business rules, bounded repair (High, Confirmed)
- Evidence: on extraction failure 6 solvers ran on empty defaults and returned a trivial OPTIMAL result. Verified on the installed langchain-openai 0.2.14: invalid tool arguments raise `pydantic.ValidationError`, and a reply without a tool call returns `None` silently. Reproduction: `test_param_extraction.py`, 19 tests, red before the fix.
- Fix: model validators (MCNF node references, source ≠ sink; VRP depot index, depot demand 0, unique ids; MEIO predecessor range and acyclicity; disruption demands for affected components). `_extract_solver_params` makes 2 attempts at most and feeds the validation error back. An LLM or client-construction error is not retried. Failure → `needs_clarification` with the required fields, no solver run, passed through synthesis verbatim. `disruption_resource` falls back to the KG answer. MCNF keeps its regex fallback. `llm.structured_output_method` (default `function_calling`) gates `json_schema` + `strict=True`.
- Regression found and fixed: 9 dispatch tests passed only because extraction failed on a MagicMock settings object and the solver then ran on empty defaults. They now hand the dispatcher valid parameters. `…extraction_failure_falls_back_to_defaults` is now `…asks_instead_of_solving`.
- Unverified: strict `json_schema` on GitHub Models. `tests/integration/test_structured_output_live.py` (2 calls) checks it.

### P3, P5, P6. Evaluation harness (Medium, built, not run)
- `app/evals/reliability.py`: 55-case frozen set (`backend/evals/reliability_eval_set.jsonl`, 5 per intent; expectations are a first draft), per-trial failure codes, pass^k (C(c,k)/C(n,k)), failure table, judge-human agreement (Cohen's kappa, TPR, TNR), and an MLflow `numeric_grounding` scorer.
- `mlflow_tracking.record_synthesis_context` emits a RETRIEVER span holding exactly the context synthesis saw, so RetrievalGroundedness judges against that rather than the larger retrieved set. The first live check showed the span becoming a separate trace. Fixed with `autolog(run_tracer_inline=True)`, per the MLflow 3.18 docstring for manual spans in async LangGraph nodes. Re-check: 1 trace, span under `synthesize`, read by MLflow's `extract_retrieval_context_from_trace`; `mlflow.genai.evaluate` on persisted traces attached the scorer verdict as a trace assessment.
- `scripts/run_reliability_eval.py` (cost prompt, k trials, `error_analysis.md`, judge defaults to `anthropic:/<fallback_model>` and counts trials where Haiku also generated). `scripts/judge_validation.py` (export sheet, CRAG-grader sheet, score with `--min-kappa`). `test_reliability_eval_live.py` is a nightly gate, `slow` + `live_llm`.
- Test note: `test_reliability_scripts.py` was written after the script code (characterisation tests, never observed red).

### P7a. Contextual retrieval (Medium, built, not run)
- `rag/contextualizer.py`; nullable `context_prefix` column (init.sql, ORM, Alembic `c3f1e2d4b5a6`, plus `ADD COLUMN IF NOT EXISTS` in the seed script); `seed_contracts --contextualize` upgrades existing chunks in place. BM25 tokens and the embedding include the prefix; `chunk_text` and synthesis are unchanged. The retriever falls back to the old query on `UndefinedColumnError`, so BM25 is never silently disabled.
- Test fix: the first BM25 test passed vacuously (2 documents → idf 0 → tie → first row won). Rewritten with 3 documents and the match last; a mutant that ignores the prefix now fails.

### Regression guard
fixed 0 | broke 0 | pre-existing failures 0. Collected 440 → 532 (MOCK_LLM, same suite set). The 2 baseline IDs missing from the pass set are the 2 intentionally changed tests above. ruff, black, mypy, bandit (-ll) clean; `tsc --noEmit` clean; gitleaks (`detect --no-git`) no leaks in changed trees.

### Pre-existing finding, not fixed (Medium, Confirmed)
`pip-audit --path agentic-erp-dev/lib/python3.11/site-packages` reports known advisories in installed packages this work did not change, among them pyjwt, starlette, langchain-core, langgraph, pillow, aiohttp, urllib3 and transformers. Upgrading pinned dependencies is the user's decision.

## 2026-11-12: chatbot takes minutes to answer, plus KG, cache and event-loop items 1-4 (LEAD mode, Test-First)

Report: `issue-chatbot-no-response.png`, replies 3-4 min after the question, with "Analysis complete. Solver status: no_solver_needed".
Baseline before any edit: 532 passed, 0 failed (same command as the P1-P7 entry).

### A. Minutes of silence when a dependency is unreachable (High, Confirmed)
- Evidence: API log for the 19:12 UTC request: Redis cache lookup failed at 19:15:14 ("Timeout connecting to server"), two Neo4j reads at 30 s each ("Couldn't connect to neo4j:7687"), reply at 19:16:24. In the container, TCP to redis/postgres/neo4j timed out and external DNS failed.
- Root causes: (1) host network. Container-to-container traffic was dropped (Docker 29.8, ufw active); `docker compose down && up -d` recreated the network and fixed it. DNS goes through the WireGuard VPN (`gnguegnang`, routing domain `~.`, server 10.128.21.40), which cannot resolve `models.inference.ai.azure.com` (trafficmanager CNAME). Not fixable in code. (2) code: no bounded waits. redis-py 5.2.1 has no connect timeout by default; Neo4j driver 5.27 waits 30 s per connect; openai SDK waits up to 600 s with 2 retries.
- Fix: `config.yaml` `timeouts:` (LLM 30 s / 1 retry, Redis 2 s connect / 5 s op, Neo4j 5 s connect / 10 s pool, chat request 120 s). All 6 `ChatOpenAI` clients and the Anthropic fallback take `**settings.llm_request_kwargs`; all 3 Redis clients and the Neo4j driver take explicit timeouts; `/ws/chat` wraps each request in `asyncio.timeout` and replies with `error: request_timeout`.
- Evidence after: rebuilt stack, LLM still unreachable through the VPN: replies in 1.3 s and 4.8 s through the UI (headless Chrome), honest outage text, KG panel 4 nodes / 6 edges. Screenshot: `~/Documents/Industrial_projects/issue-chatbot-after-fix.png`.
- Tests: `test_dependency_timeouts.py` (11), red before the fix.

### 1. KG relation whitelist offered relations with no edges (High, Confirmed)
- Evidence: seed creates SUPPLIED_BY, PROVIDES, USED_IN, PROCESSED_AT, SHIPS_TO, BOUND_BY; `kg_agent._ALLOWED_RELATIONS` added STORED_AT, ALTERNATIVE_FOR, MANAGED_BY, DISRUPTS and omitted PROCESSED_AT; MCP server had its own copy. Live `db.relationshipTypes()` returned exactly the 6 seeded types.
- Fix: `app/kg/schema.py` is the single whitelist (test parses `seed_neo4j.py` to keep them equal). Start-up (`init_kg_schema`, not awaited) narrows it to `db.relationshipTypes()`; it can narrow, never widen. Relation prompt and heuristics are generated from it; alternatives now start from PROVIDES (the graph has no ALTERNATIVE_FOR edge).

### 2. Entity resolution by substring + LIMIT 1; ignored max_depth (High, Confirmed)
- Fix: full-text index `entity_names` (seed script + start-up), `resolve_entity` query ranked `exact DESC, score DESC, name ASC`, deterministic CONTAINS fallback when the index is missing; traversal binds the seed by `elementId`. `max_depth` validated to 1..4 and applied as `length(path) <= $max_depth`.
- Live check (Neo4j 5.26): `[*1..$d]` is rejected ("Parameter maps cannot be used in MATCH patterns"), so the bound stays literal; depth 1/2/4 gave 4/12/30 rows; exact name ranks first; "Electronics" returns two tied candidates, now exposed as `seed_candidates`.
- Bug found live, missed by mocks: a `$query` parameter collides with `AsyncSession.run(query, ...)`; renamed `$term`, guard test added (observed red).

### 3. Semantic cache unscoped and linear (High, Confirmed)
- Fix: `CacheScope(tenant, role)` from a verified JWT (`/ws/chat?token=`; bad token closes 4401, no token = public). Exact key prefixed by scope hash; semantic level is one KNN query on a FLAT COSINE index with `(@tenant:{..} @role:{..})` pre-filter, DIALECT 2. Without the Query Engine the semantic level is disabled with a warning. Compose and CI move to `redis:8.2-alpine` (observed: 8.2.11 accepts `FT._LIST`; 7.4.8 replies "unknown command").
- Evidence: `tests/integration/test_semantic_cache_redis.py` against real Redis 8.2: 3 passed; with the tag filter removed (mutant) the crowd-out test fails.

### 4. CPU work on the event loop; dead worker image (Medium, Confirmed)
- Fix: solvers via `_run_solver` (`asyncio.to_thread`); query embedding, BM25 and cross-encoder rerank via `asyncio.to_thread`. `docker/Dockerfile.worker` removed (its `app.worker` module never existed). Silent OPTIMAL on empty inputs was already fixed by P4; a test across all 6 solver intents now guards it (passed before the change: characterisation).
- Evidence: ticker test, 0 and 1 loop ticks during a 0.5 s blocking call before; ≥10 after. CP-SAT releases the GIL while solving (or-tools `cp_model_helper.cc`, `gil_scoped_release`); PyTorch GIL behaviour not verified.
- Note: Blueprint still lists `Dockerfile.worker`; a process pool or Celery would be needed for pure-Python CPU work.

### Intentional test changes
`red_team/test_injection.py` expected QUERIES set (+2 resolution queries); `test_chat_stop.py` cache stub accepts `scope`; `test_semantic_cache.py` rewritten for the index API (all previous behaviours kept).
