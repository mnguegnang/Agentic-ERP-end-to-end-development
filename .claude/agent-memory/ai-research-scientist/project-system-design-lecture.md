---
name: project-system-design-lecture
description: System-design lecture v2 + Excalidraw drills for the ERP copilot (SAP interview 16 Nov 2026); location, structure, current open code defects
metadata:
  type: project
---

Built 2026-11-12 for the SAP Data Science Expert (Domain Models) interview on 2026-11-16
(25-min system design slot with a diagram tool; user practises on excalidraw.com).

Location (outside repo): `/home/nguegnang/Documents/Industrial_projects/Agentic-ERP-SupplyChain-Copilot-learning/system_design/`
- v2 (2026-11-12, after user feedback [[feedback-lecture-register]]): `ERP_Copilot_System_Design_Lecture.tex`
  + `parts/p0..p6_*.tex` (Parts: running example, foundations, building blocks, reliability/security/eval,
  LLM design, case study, interview practice), 53 pages, `refs.bib` (biber, dashed=false).
- v1 (interview-coaching style, addressed to user) archived in `archive_v1/` with its ledgers.
- Status 2026-11-13: v2 aligned to code (A01 to A12 in CORRECTIONS.md, compiled 11-12 23:25; no code change since).
  v2 fact-check launched 11-13: partA (p0 to p2), partB (p3, p4), partC (p5, p6, main). Next: act on ledgers,
  log fixes as F-ids in CORRECTIONS.md, recompile, combine ledgers, present at gate.
- Fact-check: 3 parallel ledgers `...partA/B/C.factcheck.md`; combine into `...tex.factcheck.md` for the gate.
- `excalidraw/`: D1–D5, P1–P4, validator, checker; D1/D4/D5 rebuilt 2026-11-12 for the new code.
- Raw source texts were in the session scratchpad (wiped); DDIA is blocked by O'Reilly (not cited);
  Xu chapters 1–3 are open on bytebytego.com (cited as primary).

**Why:** user wants to master system design principles and articulate this project's design.

**How to apply:** the repo working tree changed on 2026-11-12 (Review_Log.md): timeouts, to_thread,
kg/schema.py whitelist, full-text entity resolution, scoped Redis 8.2 FLAT cache, help intent (11 intents,
7 nodes), bounded param repair, numeric grounding check, eval harness (built, not run). Re-read
Review_Log.md before trusting any defect below. Still open at that date:
- GitHub Models retired 2026-07-30; fallback fires only on openai.RateLimitError (inference: degraded mode).
- retriever reads top_k_dense/top_k_sparse vs config dense_top_k/bm25_top_k; asyncpg connect per query.
- MemorySaver; approval check-then-act race; gate only on total_cost; approved_by client-supplied.
- rbac.py, sanitizer.py unwired; JWT only scopes cache; no max message length.
- synthesis sees rag_documents[0][:500]; grading fail-open; multi_step no planner.
- Full backend read 2026-11-12 23:30 (alignment A01–A12 in CORRECTIONS.md): KG relation list is a set filter;
  default seed TQ-Electronics GmbH; config default_time_limit_sec unused (JSP/VRP 30 s); JWT has no tenant claim
  and the browser sends no token; DSPy classifier active only in local venv (Docker lacks dspy); /health static;
  contract agent passes supplier_id=None.
