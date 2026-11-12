---
name: project-prior-research-cycle
description: A complete 4-phase research cycle on Agentic Decision Intelligence already exists in this repo, with lecture, literature review and blueprint artifacts
metadata:
  type: project
---

A full PI cycle was run in this repo before 2026-05-03 and its artifacts sit in the repo root:
`Agentic_Decision_Intelligence_Literature_Review.tex/.pdf`, `..._Lecture.tex/.pdf`,
`..._Code_Lecture.tex/.pdf` (2,981 lines) and `..._Implementation_Blueprint.md` (1,237 lines,
6 stages). `Developer_Log.md` records every Stage 6 milestone as complete through ADR-014.

**Why:** this matters because a new session that ignores it will re-survey covered ground. The
blueprint's stated next step is Project 2, the `Agentic-ERP-Deploy` repository, blocked on Azure
secrets and a provisioned ACR. Since then master added a DSPy cross-validation harness reporting
91.0% to 99.0% on intent classification, +8.0 ± 4.5 pp over 5 folds.

**How to apply:** before proposing research on agentic orchestration, CRAG, HiTL or solver
dispatch, read the existing blueprint first. Genuinely open threads the user has not yet taken up:
the DPO/QLoRA tool-accuracy work in `fine_tune/` has only ever run on Lightning AI L4, and the
±4.5 pp interval on the DSPy result is wide relative to the +8.0 pp effect it reports.

Note: agent memory was empty before 2026-09-11, so that cycle left no notes. Do not assume future
sessions inherit anything not written here.
