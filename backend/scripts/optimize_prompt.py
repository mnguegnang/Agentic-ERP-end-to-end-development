"""GEPA optimisation of the synthesis prompt (MLflow blueprint WP15, decision D4).

    add-train  --add <trace ids>     a human picks production traces into erp-prompt-train
                                     (role=train; never the eval sets)
    optimize   [--max-metric-calls 50] [--yes]
                                     SPENDS QUOTA: GEPA rewrites erp.synthesis.system against
                                     numeric_grounding + no_unrequested_approval_mention and
                                     registers the candidate as a new version. No alias moves.
    decide     --version N --candidate-run R1 --baseline-run R0
                                     moves @production to N only if no scorer mean dropped and
                                     pass_hat_1 did not drop (both runs: run_reliability_eval.py)

GEPA swaps candidate templates by patching ``PromptVersion.template``, so while
optimising, ``get_prompt("erp.synthesis.system")`` reads ``load_prompt(...)``
on every call instead of the app's cache.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

TARGET = "erp.synthesis.system"
TRAIN = "erp-prompt-train"
SCORERS = ("numeric_grounding", "no_unrequested_approval_mention")
CALLS_PER_METRIC = 4  # agent run (~3 LLM calls) + reflection share; a rough mean


def _queries(ds: Any) -> list[str]:
    return [str((row or {}).get("query", "")) for row in ds.to_df()["inputs"]]


def check_train_dataset(name: str = TRAIN) -> Any:
    """The role=train dataset, refused if any query is also in a role=eval dataset."""
    from app.evals.mlflow_eval import overlapping_queries
    from mlflow.genai import datasets

    all_ds = datasets.search_datasets()
    train = next((d for d in all_ds if d.name == name), None)
    if train is None or (train.tags or {}).get("role") != "train":
        raise SystemExit(f"{name} missing or not tagged role=train (use add-train)")
    evals = [q for d in all_ds if (d.tags or {}).get("role") == "eval" for q in _queries(d)]
    overlap = overlapping_queries(_queries(train), evals)
    if overlap:
        raise SystemExit(f"train/eval overlap (blueprint §2): {sorted(overlap)[:5]}")
    return train


def add_train(trace_ids: list[str], git_sha: str) -> str:
    import mlflow
    from mlflow.genai import datasets

    from scripts.curate_regressions import record_for

    existing = [d for d in datasets.search_datasets() if d.name == TRAIN]
    ds = (
        existing[0]
        if existing
        else datasets.create_dataset(
            name=TRAIN,
            tags={"role": "train", "source_file": "production traces", "git_sha": git_sha},
        )
    )
    ds.merge_records([record_for(mlflow.get_trace(t)) for t in trace_ids])
    return str(ds.dataset_id)


@contextlib.contextmanager
def live_target(prompt_uri: str) -> Iterator[None]:
    """Route the target prompt through load_prompt so GEPA's candidate is used."""
    import mlflow
    from app import prompts

    original = prompts.get_prompt

    def _get(name: str, **variables: Any) -> str:
        if name == TARGET:
            return prompts.render_registry(
                str(mlflow.genai.load_prompt(prompt_uri).template), variables
            )
        return original(name, **variables)

    with patch("app.agents.orchestrator.get_prompt", new=_get):
        yield


def make_predict(prompt_uri: str) -> Any:
    def predict(query: str) -> dict:
        from app.agents.orchestrator import run_orchestrator

        with live_target(prompt_uri):
            response = asyncio.run(run_orchestrator(query))
        return json.loads(json.dumps(response.model_dump(), default=str))

    return predict


def promotion_allowed(
    candidate: dict[str, float], baseline: dict[str, float]
) -> tuple[bool, list[str]]:
    """Blueprint rule: no scorer regresses and pass^1 does not drop."""
    reasons = []
    for key, base in baseline.items():
        if key == "pass_hat_1" or key.endswith("/mean"):
            cand = candidate.get(key)
            if cand is None or cand < base:
                reasons.append(f"{key}: {cand} < {base}")
    return not reasons, reasons


def _child_means(run_id: str) -> dict[str, float]:
    """pass_hat_1 of a parent run plus the scorer means of its first trial."""
    import mlflow

    client = mlflow.MlflowClient()
    parent = client.get_run(run_id)
    out = {"pass_hat_1": parent.data.metrics["pass_hat_1"]}
    trial = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{run_id}' AND tags.trial = '1'",
    )
    if trial:
        out.update({k: v for k, v in trial[0].data.metrics.items() if k.endswith("/mean")})
    return out


def decide(version: int, candidate_run: str, baseline_run: str) -> int:
    import mlflow

    ok, reasons = promotion_allowed(_child_means(candidate_run), _child_means(baseline_run))
    if not ok:
        print("NOT promoted:\n  " + "\n  ".join(reasons))
        return 1
    mlflow.genai.set_prompt_alias(TARGET, "production", version)
    print(f"{TARGET}@production -> v{version}")
    return 0


def optimize(max_metric_calls: int, yes: bool) -> int:
    import mlflow
    from app.config import get_settings
    from app.evals.scorers import build_scorers
    from mlflow.genai.optimize import GepaPromptOptimizer

    train = check_train_dataset()
    n = len(train.to_df())
    print(
        f"{n} training rows; up to {max_metric_calls} metric calls, about "
        f"{max_metric_calls * CALLS_PER_METRIC} Haiku calls (derived estimate)."
    )
    if not yes and input("Spend this quota? [y/N] ").strip().lower() != "y":
        return 1
    prod = mlflow.genai.load_prompt(f"prompts:/{TARGET}@production", allow_missing=True)
    if prod is None:
        print(f"{TARGET} has no @production alias: run register_prompts.py --promote first")
        return 2
    uri = f"prompts:/{TARGET}/{prod.version}"
    scorers = [s for s in build_scorers() if s.name in SCORERS]
    result = mlflow.genai.optimize_prompts(
        predict_fn=make_predict(uri),
        train_data=train,
        prompt_uris=[uri],
        optimizer=GepaPromptOptimizer(
            reflection_model=f"anthropic:/{get_settings().llm_model}",
            max_metric_calls=max_metric_calls,
        ),
        scorers=scorers,
    )
    (best,) = result.optimized_prompts
    print(f"candidate {best.uri}: score {result.initial_eval_score} -> {result.final_eval_score}")
    print("Next: evaluate it on the reliability set, then `decide` (no alias was moved).")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add-train")
    a.add_argument("--add", nargs="+", required=True, metavar="TRACE_ID")
    o = sub.add_parser("optimize")
    o.add_argument("--max-metric-calls", type=int, default=50, help="decision D4")
    o.add_argument("--yes", action="store_true")
    d = sub.add_parser("decide")
    d.add_argument("--version", type=int, required=True)
    d.add_argument("--candidate-run", required=True)
    d.add_argument("--baseline-run", required=True)
    args = p.parse_args()

    from app.observability import mlflow_setup, versioning

    if mlflow_setup._configure() is None:
        print("MLflow is not configured (MLFLOW_TRACKING_URI empty or server down).")
        return 2
    if args.cmd == "add-train":
        print(f"{TRAIN}: {add_train(args.add, versioning.git_sha())}")
        return 0
    if args.cmd == "optimize":
        return optimize(args.max_metric_calls, args.yes)
    return decide(args.version, args.candidate_run, args.baseline_run)


if __name__ == "__main__":
    raise SystemExit(main())
