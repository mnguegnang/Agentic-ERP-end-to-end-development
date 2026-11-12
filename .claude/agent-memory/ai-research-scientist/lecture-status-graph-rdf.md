---
name: lecture-status-graph-rdf
description: Build status, structure and compile procedure for the neo4j_lecture LaTeX artifact
metadata:
  type: project
---

Delivered 2026-09-11. `neo4j_lecture/` is git-ignored on purpose (entry added to `.gitignore`),
because the user asked for it as personal learning material.

**Why:** the user wanted a from-scratch teaching artifact on property graphs and RDF with a
concrete trade-off analysis, grounded in books and vendor reference docs, not a survey.

**How to apply:** extend by adding a file under `sections/` and one `\input` line. Do not
restructure the citation device.

## Layout
- `Graph_Knowledge_Representation_Lecture.tex` — preamble only, `\input`s 11 section files
- `sections/00_preface` … `10_sources` — Parts 1 to 11, 76 pages compiled
- No `.bib`. Citations use a `\src{}` margin-note macro resolving to `[S-n]` entries in
  `sections/10_sources.tex`, each with a direct URL and an evidence-type label.

## Compile
`pdflatex -interaction=nonstopmode Graph_Knowledge_Representation_Lecture.tex` twice.
TeX Live 2023 on this machine has every package used. No biber or bibtex pass.

## Gotcha that cost a compile
`\cyp{}` wraps `\lstinline`, which breaks on braces in its argument. Any Cypher snippet
containing `{ }` must use `\code{...\{...\}}` instead.

## Distinctive parts worth reusing elsewhere
- Part 10 is a claim-by-claim factuality audit table: claim, section, source + locator, verdict
  (Verified / Vendor claim / Version-dependent / Provisional / Secondary locator / My inference).
  It also names the 4 things that could not be verified. This is the pattern the user wants.
- Part 7 is the 10-axis trade-off analysis with every benchmark number carrying its conditions.
