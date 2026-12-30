"""Reliability evaluation: pass^k, failure taxonomy and LLM-judge scores (P3, P5).

THIS SCRIPT SPENDS LLM QUOTA. Every trial runs the full agent (about 2 to 4
LLM calls), and the groundedness judge adds 1 call per written answer. It
needs the live stack (Postgres, Neo4j, Redis) and the provider key (ANTHROPIC_API_KEY); set
MLFLOW_TRACKING_URI to keep traces and run the judges.

    # 20 cases x 4 trials, judged by Claude Haiku (judge != generator)
    python backend/scripts/run_reliability_eval.py --k 4 --limit 20

    # contract questions with known answers: 10 of them, spread over the 6 types
    python backend/scripts/run_reliability_eval.py --eval-set contracts --k 1 --sample 10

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
from typing import Any

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

_LLM_CALLS_PER_TRIAL = 3  # classify + extract/grade + synthesize, a rough mean


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--k", type=int, default=4, help="trials per case (pass^k)")
    p.add_argument("--limit", type=int, default=None, help="first N cases only")
    p.add_argument(
        "--sample", type=int, default=None, help="N cases spread evenly over the whole set"
    )
    p.add_argument(
        "--eval-set",
        choices=("reliability", "contracts"),
        default="reliability",
        help="reliability: 55 questions over all intents; contracts: 150 contract questions",
    )
    p.add_argument("--intent", action="append", help="only these intents (repeatable)")
    p.add_argument(
        "--judge-model",
        default=None,
        help="default: anthropic:/<observability.judge_model>; must differ from llm.model",
    )
    p.add_argument("--no-judge", action="store_true", help="skip the LLM groundedness judge")
    p.add_argument("--min-pass-hat-k", type=float, default=None, help="exit 1 below this")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--yes", action="store_true", help="do not ask for cost confirmation")
    p.add_argument(
        "--engine",
        choices=("evaluate", "legacy"),
        default="evaluate",
        help="evaluate: mlflow.genai.evaluate on a versioned dataset (needs MLflow); "
        "legacy: the original loop",
    )
    p.add_argument(
        "--compare-to",
        default=None,
        help="baseline parent run id: compare trial 1 of each (experimental in MLflow 3.18)",
    )
    return p.parse_args()


async def _run_trials(cases: list, k: int, tracing: bool) -> list[dict]:
    from app.agents.orchestrator import run_orchestrator
    from app.evals.reliability import judge_trial

    records: list[dict] = []
    for case in cases:
        for trial in range(1, k + 1):
            t0 = time.monotonic()
            response = await run_orchestrator(case.query)
            # The response carries its own trace id (blueprint WP3);
            # get_last_active_trace_id is process-wide and wrong under concurrency.
            trace_id = response.trace_id if tracing else None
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


def _eval_set(name: str) -> tuple[Path, str]:
    """(file, MLflow dataset prefix) of an evaluation set."""
    from app.evals import mlflow_eval
    from app.evals.contract_questions import CONTRACT_EVAL_SET_PATH
    from app.evals.reliability import EVAL_SET_PATH

    if name == "contracts":
        return CONTRACT_EVAL_SET_PATH, mlflow_eval.CONTRACT_PREFIX
    return EVAL_SET_PATH, mlflow_eval.RELIABILITY_PREFIX


def _select(cases: list, limit: int | None, sample: int | None) -> list:
    """The first ``limit`` cases, or ``sample`` cases at even distances through the set."""
    if limit and sample:
        raise SystemExit("use --limit or --sample, not both")
    if sample and sample < len(cases):
        return [cases[i * len(cases) // sample] for i in range(sample)]
    return cases[:limit] if limit else cases


def _main_evaluate(args: argparse.Namespace, cases: list, judge: bool, settings: Any) -> int:
    """Blueprint WP8: k evaluate runs on the versioned dataset, linked to the app version."""
    from app.evals import mlflow_eval

    # 1 evaluate worker, and no trace-probe call: run_orchestrator traces itself,
    # so the probe would be one extra paid agent run per trial (review F9).
    with mlflow_eval.eval_env():
        return _evaluate(args, cases, judge, settings)


def _evaluate(args: argparse.Namespace, cases: list, judge: bool, settings: Any) -> int:
    import mlflow
    from app import prompts
    from app.evals import judges, mlflow_eval, scorers
    from app.observability import versioning

    set_path, set_prefix = _eval_set(args.eval_set)
    prefix, source_key = mlflow_eval.dataset_target(
        cases,
        mlflow_eval.file_sha256(set_path),
        subset=bool(args.limit or args.sample or args.intent),
        prefix=set_prefix,
    )
    ds = mlflow_eval.sync_dataset(
        prefix,
        mlflow_eval.reliability_records(cases),
        role="eval",
        source_file=set_path.name,
        source_sha256=source_key,
        git_sha=versioning.git_sha(),
    )

    async def agent(query: str) -> dict:
        from app.agents.orchestrator import run_orchestrator

        response = await run_orchestrator(query)
        return json.loads(json.dumps(response.model_dump(), default=str))

    # One event loop for every trial: the orchestrator's async clients are
    # bound to the loop that first used them (review F8).
    predict, close_loop = mlflow_eval.single_loop_predict(agent)

    lineage = mlflow_eval.lineage_params(ds.name, ds.dataset_id, prompts.resolved_versions())
    eval_scorers = scorers.build_scorers()
    if judge:
        from mlflow.genai.scorers import RetrievalGroundedness

        model = judges.judge_model_uri(args.judge_model)
        lineage.update(judges.judge_lineage(model, settings.llm_model))
        eval_scorers.append(RetrievalGroundedness(model=model))
    try:
        out = mlflow_eval.run_trials(
            mlflow.genai.datasets.get_dataset(dataset_id=ds.dataset_id),
            [c.id for c in cases],
            predict,
            eval_scorers,
            args.k,
            model_id=mlflow.get_active_model_id(),
            lineage=lineage,
            run_name=f"reliability-pass^{args.k}",
            intent_of={c.id: c.category or c.expected_intent for c in cases},
        )
    finally:
        close_loop()
    print(json.dumps(out["metrics"], indent=2))
    if args.compare_to:
        print("compare_evaluations is EXPERIMENTAL in MLflow 3.18.")
        baseline = mlflow.MlflowClient().search_runs(
            experiment_ids=[
                mlflow.get_experiment_by_name(settings.mlflow_experiment_name).experiment_id
            ],
            filter_string=f"tags.mlflow.parentRunId = '{args.compare_to}' AND tags.trial = '1'",
        )
        if not baseline:
            print(f"no trial-1 child under {args.compare_to}", file=sys.stderr)
        else:
            result = mlflow.genai.compare_evaluations(
                candidate_run_id=out["child_run_ids"][0],
                baseline_run_id=baseline[0].info.run_id,
                confidence_level=0.95,
                log_results=True,
            )
            print(result)
    gate = args.min_pass_hat_k
    value = out["metrics"][f"pass_hat_{args.k}"]
    if gate is not None and value < gate:
        print(f"FAIL: pass^{args.k} {value:.3f} < {gate}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    args = _args()
    from app.config import get_settings
    from app.evals.reliability import load_eval_set
    from app.mlflow_tracking import init_mlflow_tracing

    settings = get_settings()
    from app.agents.llm_factory import missing_credentials

    missing = missing_credentials()
    if missing:
        print(f"{', '.join(missing)} not set: the agent cannot run.", file=sys.stderr)
        return 2

    cases = load_eval_set(_eval_set(args.eval_set)[0])
    if args.intent:
        cases = [c for c in cases if c.expected_intent in set(args.intent)]
    cases = _select(cases, args.limit, args.sample)
    judge = not args.no_judge
    calls = len(cases) * args.k * _LLM_CALLS_PER_TRIAL + (len(cases) * args.k if judge else 0)
    print(f"{len(cases)} cases x {args.k} trials: about {calls} LLM calls.")
    if not args.yes and input("Spend this quota? [y/N] ").strip().lower() != "y":
        return 1

    tracing = init_mlflow_tracing()
    if not tracing:
        print("MLFLOW_TRACKING_URI unset or unreachable: no traces, judges skipped.")
    if args.engine == "evaluate":
        if not tracing:
            print("--engine evaluate needs MLflow; use --engine legacy.", file=sys.stderr)
            return 2
        return _main_evaluate(args, cases, judge, settings)

    out = args.out or Path("evals/results") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    records = asyncio.run(_run_trials(cases, args.k, tracing))
    summary = _summarise(cases, records, args.k)
    if tracing and judge:
        from app.evals import judges

        judge_uri = judges.judge_model_uri(args.judge_model)
        summary["judges"] = {
            **judges.judge_lineage(judge_uri, settings.llm_model),
            **_run_judges(records, judge_uri),
        }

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
