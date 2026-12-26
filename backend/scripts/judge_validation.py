"""Validate LLM judges against human labels before trusting them (P6, P7b).

1. Export a labelling sheet (no LLM calls for `export`):

       python backend/scripts/judge_validation.py export \\
           --records evals/results/<run>/records.jsonl --n 60 --sheet sheet.csv

   It holds the query, the exact context synthesis saw, the answer and the
   groundedness judge's verdict. Fill `human_grounded` (yes/no) and
   `human_critique` WITHOUT looking at the judge columns first.

2. Export a CRAG relevance-grader sheet (SPENDS 1 LLM call per query; needs
   Postgres with seeded contracts):

       python backend/scripts/judge_validation.py export-grader --sheet grader.csv

   Fill `human_relevant` (yes/no) for every query-chunk pair.

3. Score agreement:

       python backend/scripts/judge_validation.py score --sheet sheet.csv
       python backend/scripts/judge_validation.py score --sheet grader.csv \\
           --judge-col grader_relevant --human-col human_relevant

Re-run 1 and 3 whenever the judge prompt, judge model or generator changes.

Inside MLflow (blueprint WP9; review queues are experimental, MLflow >= 3.14):

       python backend/scripts/judge_validation.py queue \
           --records evals/results/<run>/records.jsonl --n 60 --reviewer alice --reviewer bob
       python backend/scripts/judge_validation.py score-assessments \
           --name retrieval_groundedness --min-kappa 0.60

   `queue` puts a stratified sample of traces in a review queue whose question
   has the judge's assessment name; reviewers answer it in the MLflow UI.
   `score-assessments` pairs each trace's HUMAN and LLM_JUDGE assessments of
   that name. A judge decides anything automatically (WP10) only if kappa is
   ABOVE --min-kappa (0.60) on at least 30 traces.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

_YES = {"yes", "y", "true", "1", "pass"}
_NO = {"no", "n", "false", "0", "fail"}


def _stratified_sample(records: list[dict], n: int, seed: int) -> list[dict]:
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_intent[r["expected_intent"]].append(r)
    rng = random.Random(seed)
    for group in by_intent.values():
        rng.shuffle(group)
    picked: list[dict] = []
    while len(picked) < n and any(by_intent.values()):
        for group in by_intent.values():
            if group and len(picked) < n:
                picked.append(group.pop())
    return picked


def export(records_path: Path, n: int, sheet: Path, seed: int) -> int:
    import mlflow
    from app.evals.reliability import synthesis_context_text

    records = [json.loads(line) for line in records_path.read_text().splitlines() if line]
    rows = []
    for r in _stratified_sample([r for r in records if r.get("trace_id")], n, seed):
        trace = mlflow.get_trace(r["trace_id"])
        context = synthesis_context_text(trace)
        if context is None:  # deterministic reply: nothing for a judge to grade
            continue
        verdict = next(
            (a for a in trace.info.assessments or [] if a.name == "retrieval_groundedness"), None
        )
        rows.append(
            {
                "trace_id": r["trace_id"],
                "case_id": r["case_id"],
                "query": r["query"],
                "context": context[:3000],
                "answer": r["content"],
                "human_grounded": "",
                "human_critique": "",
                "judge_grounded": getattr(verdict, "value", ""),
                "judge_rationale": getattr(verdict, "rationale", ""),
            }
        )
    _write(sheet, rows)
    print(f"{len(rows)} rows → {sheet}. Label human_grounded before reading the judge columns.")
    return 0


async def _grade(queries: list[str]) -> list[dict]:
    from app.rag.evaluator import INCORRECT, evaluate_relevance_batch
    from app.rag.retriever import _hybrid_retrieve

    rows = []
    for q in queries:
        docs = await _hybrid_retrieve(q, None, 5) or []
        labels = await evaluate_relevance_batch(q, docs) if docs else []
        for doc, label in zip(docs, labels, strict=True):
            rows.append(
                {
                    "query": q,
                    "chunk_id": doc.get("id"),
                    "chunk_text": doc.get("chunk_text", "")[:1500],
                    "human_relevant": "",
                    "grader_label": label,
                    "grader_relevant": "no" if label == INCORRECT else "yes",
                }
            )
    return rows


def export_grader(sheet: Path) -> int:
    from app.evals.reliability import load_eval_set

    queries = [c.query for c in load_eval_set() if c.expected_intent == "contract_query"]
    rows = asyncio.run(_grade(queries))
    _write(sheet, rows)
    print(f"{len(rows)} query-chunk pairs → {sheet}. Label human_relevant first.")
    return 0


def score(sheet: Path, judge_col: str, human_col: str, min_kappa: float | None) -> int:
    from app.evals.reliability import binary_agreement

    def parse(v: str) -> bool | None:
        v = (v or "").strip().lower()
        return True if v in _YES else False if v in _NO else None

    with sheet.open(newline="", encoding="utf-8") as fh:
        pairs = [(parse(r[judge_col]), parse(r[human_col])) for r in csv.DictReader(fh)]
    labelled = [(j, h) for j, h in pairs if j is not None and h is not None]
    if not labelled:
        print("No rows have both a judge and a human label.", file=sys.stderr)
        return 2
    judge, human = zip(*labelled, strict=True)
    result = binary_agreement(list(judge), list(human))
    print(json.dumps(result, indent=2))
    print(f"({len(pairs) - len(labelled)} rows skipped: missing or unreadable labels)")
    if min_kappa is not None and not result["cohen_kappa"] >= min_kappa:
        print(f"FAIL: Cohen's kappa below {min_kappa}; do not gate on this judge.", file=sys.stderr)
        return 1
    return 0


def _write(sheet: Path, rows: list[dict]) -> None:
    if not rows:
        sheet.write_text("")
        return
    with sheet.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


MIN_PAIRED = 30


def _as_pass(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("yes", "true", "pass", "1"):
        return True
    if text in ("no", "false", "fail", "0"):
        return False
    return None


def paired_assessments(traces: list, name: str) -> tuple[list[bool], list[bool]]:
    """(judge, human) verdicts for traces that carry both, by assessment name."""
    judge: list[bool] = []
    human: list[bool] = []
    for trace in traces:
        by_source: dict[str, bool] = {}
        for a in trace.info.assessments or []:
            fb = getattr(a, "feedback", None)
            if a.name != name or fb is None:
                continue
            verdict = _as_pass(fb.value)
            if verdict is not None:
                by_source[str(a.source.source_type)] = verdict
        if "HUMAN" in by_source and "LLM_JUDGE" in by_source:
            judge.append(by_source["LLM_JUDGE"])
            human.append(by_source["HUMAN"])
    return judge, human


def score_assessments(traces: list, name: str, min_kappa: float | None) -> int:
    from app.evals.reliability import binary_agreement

    judge, human = paired_assessments(traces, name)
    if not judge:
        print(f"no trace carries both a HUMAN and an LLM_JUDGE {name!r} assessment")
        return 2
    result = binary_agreement(judge, human)
    print(json.dumps(result, indent=2))
    if len(judge) < MIN_PAIRED:
        print(f"only {len(judge)} paired labels; the gate needs at least {MIN_PAIRED}")
        return 1 if min_kappa is not None else 0
    if min_kappa is not None and not result["cohen_kappa"] > min_kappa:
        print(f"FAIL: kappa {result['cohen_kappa']:.3f} is not above {min_kappa}")
        return 1
    return 0


def make_queue(trace_ids: list[str], name: str, reviewers: list[str], queue_name: str) -> str:
    """Review queue whose question is the judge's assessment ``name``."""
    import mlflow
    import mlflow.genai.review_queues as rq
    from mlflow.genai.label_schemas import InputPassFail, create_label_schema, get_label_schema

    experiment_id = mlflow.tracking.fluent._get_experiment_id()
    try:  # reuse the question across labelling rounds (overwrite is Databricks-only)
        schema = get_label_schema(name, experiment_id=experiment_id)
    except Exception:
        schema = create_label_schema(
            name,
            type="feedback",
            input=InputPassFail(positive_label="yes", negative_label="no"),
            instruction="Is every claim in the answer supported by the context shown? "
            "Decide before looking at any judge verdict.",
            enable_comment=True,
        )
    queue = rq.create_review_queue(
        queue_name, queue_type="custom", users=reviewers, schema_ids=[schema.schema_id]
    )
    rq.add_items_to_review_queue(queue.queue_id, item_ids=trace_ids)
    return str(queue.queue_id)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--records", type=Path, required=True)
    e.add_argument("--n", type=int, default=60)
    e.add_argument("--sheet", type=Path, required=True)
    e.add_argument("--seed", type=int, default=42)
    g = sub.add_parser("export-grader")
    g.add_argument("--sheet", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--sheet", type=Path, required=True)
    s.add_argument("--judge-col", default="judge_grounded")
    s.add_argument("--human-col", default="human_grounded")
    s.add_argument("--min-kappa", type=float, default=None)
    q = sub.add_parser("queue")
    q.add_argument("--records", type=Path, required=True)
    q.add_argument("--n", type=int, default=60)
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--name", default="retrieval_groundedness")
    q.add_argument("--reviewer", action="append", required=True)
    q.add_argument("--queue-name", default="judge-validation")
    sa = sub.add_parser("score-assessments")
    sa.add_argument("--name", default="retrieval_groundedness")
    sa.add_argument("--min-kappa", type=float, default=None)
    sa.add_argument("--max-traces", type=int, default=1000)
    a = p.parse_args()

    if a.cmd in ("queue", "score-assessments"):
        from app.mlflow_tracking import init_mlflow_tracing

        if not init_mlflow_tracing():
            print("Set MLFLOW_TRACKING_URI to the server holding the traces.", file=sys.stderr)
            return 2
        import mlflow

        if a.cmd == "score-assessments":
            traces = mlflow.search_traces(return_type="list", max_results=a.max_traces)
            return score_assessments(traces, a.name, a.min_kappa)
        records = [json.loads(line) for line in a.records.read_text().splitlines() if line]
        picked = _stratified_sample([r for r in records if r.get("trace_id")], a.n, a.seed)
        queue_id = make_queue([r["trace_id"] for r in picked], a.name, a.reviewer, a.queue_name)
        print(f"review queue {queue_id}: {len(picked)} traces for {', '.join(a.reviewer)}")
        return 0

    if a.cmd == "export":
        from app.mlflow_tracking import init_mlflow_tracing

        if not init_mlflow_tracing():
            print("Set MLFLOW_TRACKING_URI to the server holding the traces.", file=sys.stderr)
            return 2
        return export(a.records, a.n, a.sheet, a.seed)
    if a.cmd == "export-grader":
        return export_grader(a.sheet)
    return score(a.sheet, a.judge_col, a.human_col, a.min_kappa)


if __name__ == "__main__":
    sys.exit(main())
