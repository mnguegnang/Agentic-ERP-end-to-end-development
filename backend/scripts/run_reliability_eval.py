"""Reliability evaluation: pass^k, failure taxonomy and LLM-judge scores (P3, P5).

THIS SCRIPT SPENDS LLM QUOTA. Every trial runs the full agent (about 2 to 4
LLM calls), and the groundedness judge adds 1 call per written answer. It
needs the live stack (Postgres, Neo4j, Redis) and GITHUB_TOKEN; set
MLFLOW_TRACKING_URI to keep traces and run the judges.

    # 20 cases x 4 trials, judged by Claude Haiku (judge != generator)
    python backend/scripts/run_reliability_eval.py --k 4 --limit 20

    # nightly gate: fail when pass^4 drops below 0.8
    python backend/scripts/run_reliability_eval.py --k 4 --yes --min-pass-hat-k 0.8

Outputs go to evals/results/<timestamp>/ (records.jsonl, summary.json,
error_analysis.md) and, when tracing is on, to an MLflow run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

_LLM_CALLS_PER_TRIAL = 3  # classify + extract/grade + synthesize, a rough mean


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--k", type=int, default=4, help="trials per case (pass^k)")
    p.add_argument("--limit", type=int, default=None, help="first N cases only")
    p.add_argument("--intent", action="append", help="only these intents (repeatable)")
    p.add_argument("--judge-model", default=None, help="default: anthropic:/<llm.fallback_model>")
    p.add_argument("--no-judge", action="store_true", help="skip the LLM groundedness judge")
    p.add_argument("--min-pass-hat-k", type=float, default=None, help="exit 1 below this")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--yes", action="store_true", help="do not ask for cost confirmation")
    return p.parse_args()


async def _run_trials(cases: list, k: int, tracing: bool) -> list[dict]:
    from app.agents.orchestrator import run_orchestrator
    from app.evals.reliability import judge_trial

    records: list[dict] = []
    for case in cases:
        for trial in range(1, k + 1):
            t0 = time.monotonic()
            response = await run_orchestrator(case.query)
            trace_id = None
            if tracing:
                import mlflow

                trace_id = mlflow.get_last_active_trace_id()
            payload = json.loads(json.dumps(response.model_dump(), default=str))
            failure = judge_trial(case, payload)
            records.append(
                {
                    "case_id": case.id,
                    "trial": trial,
                    "query": case.query,
                    "expected_intent": case.expected_intent,
                    "expect": case.expect,
                    "intent": payload.get("intent"),
                    "solver_status": (payload.get("solver_result") or {}).get("status"),
                    "answer_check": payload.get("answer_check"),
                    "error": payload.get("error"),
                    "content": payload.get("content"),
                    "failure": failure,
                    "trace_id": trace_id,
                    "latency_s": round(time.monotonic() - t0, 2),
                }
            )
            print(f"{case.id} trial {trial}/{k}: {failure or 'ok'}", flush=True)
    return records


def _summarise(cases: list, records: list[dict], k: int) -> dict:
    from app.evals.reliability import failure_table, pass_hat_k

    by_case: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_case[r["case_id"]].append(r["failure"] is None)
    intent_of = {c.id: c.expected_intent for c in cases}
    by_intent: dict[str, list[list[bool]]] = defaultdict(list)
    for cid, trials in by_case.items():
        by_intent[intent_of[cid]].append(trials)
    results = list(by_case.values())
    return {
        "cases": len(results),
        "k": k,
        "pass_hat_1": pass_hat_k(results, 1),
        f"pass_hat_{k}": pass_hat_k(results, k),
        "per_intent": {
            i: {"pass_hat_1": pass_hat_k(r, 1), f"pass_hat_{k}": pass_hat_k(r, k)}
            for i, r in sorted(by_intent.items())
        },
        "failures": [
            {"failure": f, "count": n, "share": round(s, 3)} for f, n, s in failure_table(records)
        ],
    }


def _error_analysis(summary: dict, records: list[dict]) -> str:
    k = summary["k"]
    lines = [
        "# Error analysis",
        "",
        f"pass^1 = {summary['pass_hat_1']:.3f}, pass^{k} = {summary[f'pass_hat_{k}']:.3f} "
        f"over {summary['cases']} cases x {k} trials.",
        "",
        "The failure categories are first-draft codes. Read the traces below, write a",
        "critique per failure, and split or rename categories until no new modes appear.",
        "",
        "| Failure | Count | Share of failures |",
        "|---|---|---|",
    ]
    lines += [f"| {f['failure']} | {f['count']} | {f['share']:.0%} |" for f in summary["failures"]]
    for f in summary["failures"]:
        lines += ["", f"## {f['failure']}", ""]
        for r in [r for r in records if r["failure"] == f["failure"]][:5]:
            lines.append(
                f"- `{r['case_id']}` trial {r['trial']} (trace `{r['trace_id']}`): {r['query']}"
            )
    return "\n".join(lines) + "\n"


def _run_judges(records: list[dict], judge_model: str) -> dict:
    import mlflow
    from app.evals.reliability import SYNTHESIS_CONTEXT_SPAN, numeric_grounding_scorer
    from mlflow.genai.scorers import RetrievalGroundedness

    mlflow.flush_trace_async_logging()
    traces = [mlflow.get_trace(r["trace_id"]) for r in records if r["trace_id"]]
    written = [t for t in traces if any(s.name == SYNTHESIS_CONTEXT_SPAN for s in t.data.spans)]
    if not written:
        return {}
    # A judge from the same family as the generator favours its own outputs
    # (self-enhancement bias). Haiku also writes answers when the 429 fallback
    # fires, so count those trials.
    same_family = 0
    if judge_model.startswith("anthropic:"):
        same_family = sum(any("Anthropic" in s.name for s in t.data.spans) for t in written)
    result = mlflow.genai.evaluate(
        data=written,
        scorers=[RetrievalGroundedness(model=judge_model), numeric_grounding_scorer()],
    )
    return {
        "judge_model": judge_model,
        "judged_traces": len(written),
        "judge_same_family_as_generator": same_family,
        "judge_run_id": result.run_id,
        "metrics": result.metrics,
    }


def main() -> int:
    args = _args()
    from app.config import get_settings
    from app.evals.reliability import load_eval_set
    from app.mlflow_tracking import init_mlflow_tracing

    settings = get_settings()
    if not settings.github_token:
        print("GITHUB_TOKEN is not set: the agent cannot run.", file=sys.stderr)
        return 2

    cases = load_eval_set()
    if args.intent:
        cases = [c for c in cases if c.expected_intent in set(args.intent)]
    cases = cases[: args.limit] if args.limit else cases
    judge = not args.no_judge
    calls = len(cases) * args.k * _LLM_CALLS_PER_TRIAL + (len(cases) * args.k if judge else 0)
    print(f"{len(cases)} cases x {args.k} trials: about {calls} LLM calls.")
    if not args.yes and input("Spend this quota? [y/N] ").strip().lower() != "y":
        return 1

    tracing = init_mlflow_tracing()
    if not tracing:
        print("MLFLOW_TRACKING_URI unset or unreachable: no traces, judges skipped.")

    out = args.out or Path("evals/results") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    records = asyncio.run(_run_trials(cases, args.k, tracing))
    summary = _summarise(cases, records, args.k)
    if tracing and judge:
        summary["judges"] = _run_judges(
            records, args.judge_model or f"anthropic:/{settings.fallback_llm_model}"
        )

    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "error_analysis.md").write_text(_error_analysis(summary, records))
    print(
        json.dumps({k: v for k, v in summary.items() if k != "per_intent"}, indent=2, default=str)
    )

    if tracing:
        import mlflow

        with mlflow.start_run(run_name=f"reliability-pass^{args.k}"):
            mlflow.log_params({"k": args.k, "cases": len(cases), "intents": args.intent or "all"})
            mlflow.log_metrics(
                {"pass_hat_1": summary["pass_hat_1"], "pass_hat_k": summary[f"pass_hat_{args.k}"]}
            )
            mlflow.log_artifacts(str(out))

    gate = args.min_pass_hat_k
    if gate is not None and summary[f"pass_hat_{args.k}"] < gate:
        print(f"FAIL: pass^{args.k} {summary[f'pass_hat_{args.k}']:.3f} < {gate}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
