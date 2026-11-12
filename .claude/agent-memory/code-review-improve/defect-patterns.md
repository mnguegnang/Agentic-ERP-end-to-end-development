---
name: defect-patterns
description: Recurring test and tooling traps in this repo (tests passing only via mocked failures, vacuous BM25 tests, gate CLIs that resolve wrongly)
metadata:
  type: feedback
---

1. Tests that pass only because a mock makes something fail. Example: solver-dispatch tests built `ChatOpenAI` from a MagicMock settings object, so extraction failed and the solver ran on empty defaults, which is the defect itself.
   **Why:** such tests pin bugs in place and break when the bug is fixed.
   **How to apply:** when a fix breaks many tests at once, check whether they depended on the failure path before "fixing" the tests.

2. BM25 tests with 2 documents are vacuous: a term in 1 of 2 docs has idf log(1.5/1.5) = 0, every score ties, and the first row wins.
   **How to apply:** use 3 or more documents, put the expected hit last, and run a mutant once.

3. Gate tooling on this machine: `gitleaks` is an old build without `dir` (use `gitleaks detect --no-git --source <path> --redact`); `pip-audit` resolves to Anaconda, so pass `--path agentic-erp-dev/lib/python3.11/site-packages`.
   **Why:** both silently produced meaningless output on first use.

4. MLflow manual spans inside async LangGraph nodes need `mlflow.langchain.autolog(run_tracer_inline=True)`, or they become separate traces. Verify against a real local server, not fakes.

5. Neo4j: a Cypher parameter named `$query` collides with `AsyncSession.run(query, **params)`; every call fails, and `execute_read` swallows it as `[]`. Mocks of `execute_read` cannot see it. `test_kg_schema.py` guards reserved names.
   **How to apply:** verify new Cypher against the live Neo4j (published port 7687) before calling it done.

6. A slow chat on this machine is usually the host network, not the code: the WireGuard VPN `gnguegnang` routes all DNS (`~.`) to a server that cannot resolve `models.inference.ai.azure.com`, and Docker inter-container traffic can drop after firewall reloads (fixed by `docker compose down && up -d`).
   **How to apply:** check `docker compose logs api` timestamps and in-container socket tests before touching code.
