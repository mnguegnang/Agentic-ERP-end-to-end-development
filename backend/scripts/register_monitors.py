"""Start automatic evaluation of production traces (MLflow blueprint WP10).

Registers ``RetrievalGroundedness`` judging through the AI Gateway endpoint
``erp-judge`` (Haiku, $5/month REJECT budget from setup_gateway.py) and starts
it on a sample of contract traces (config.yaml ``observability.monitors``).

Refuses unless the judge passed the WP9 gate on THIS server's labels: Cohen's
kappa above ``min_kappa`` on >= 30 traces carrying both a HUMAN and an
LLM_JUDGE ``retrieval_groundedness`` assessment. Code scorers are never
registered for automatic runs (they would execute inside the tracking server).

    python backend/scripts/register_monitors.py            # validate, register, start
    python backend/scripts/register_monitors.py --stop     # pause the judge
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

JUDGE_NAME = "retrieval_groundedness"


def monitor_config() -> dict[str, Any]:
    from app.config import get_settings

    cfg = (get_settings().raw_config.get("observability") or {}).get("monitors") or {}
    return {
        "judge_endpoint": str(cfg.get("judge_endpoint", "gateway:/erp-judge")),
        "sample_rate": float(cfg.get("sample_rate", 0.1)),
        "filter_string": str(cfg.get("filter_string", "tags.intent = 'contract_query'")),
        "min_kappa": float(cfg.get("min_kappa", 0.60)),
    }


def judge_validated(traces: list, min_kappa: float) -> bool:
    from scripts import judge_validation

    return judge_validation.score_assessments(traces, JUDGE_NAME, min_kappa) == 0


def start(cfg: dict[str, Any]) -> Any:
    """Register (or update) the judge and start sampling. Returns the scorer."""
    from mlflow.genai.scorers import (
        RetrievalGroundedness,
        ScorerSamplingConfig,
        get_scorer,
    )

    sampling = ScorerSamplingConfig(
        sample_rate=cfg["sample_rate"], filter_string=cfg["filter_string"]
    )
    try:
        judge = get_scorer(name=JUDGE_NAME)
        return judge.update(name=JUDGE_NAME, sampling_config=sampling)
    except Exception:
        judge = RetrievalGroundedness(model=cfg["judge_endpoint"]).register(name=JUDGE_NAME)
        return judge.start(name=JUDGE_NAME, sampling_config=sampling)


def stop() -> None:
    from mlflow.genai.scorers import get_scorer

    get_scorer(name=JUDGE_NAME).stop(name=JUDGE_NAME)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stop", action="store_true", help="pause the judge")
    args = p.parse_args()
    from app.observability import mlflow_setup

    mlflow = mlflow_setup._configure()
    if mlflow is None:
        print("MLflow is not configured (MLFLOW_TRACKING_URI empty or server down).")
        return 2
    if args.stop:
        stop()
        print(f"{JUDGE_NAME} stopped")
        return 0
    cfg = monitor_config()
    traces = mlflow.search_traces(return_type="list", max_results=2000)
    if not judge_validated(traces, cfg["min_kappa"]):
        print(
            "Judge NOT validated: label >= 30 traces first (judge_validation.py queue, "
            "then score-assessments). Nothing registered."
        )
        return 1
    judge = start(cfg)
    print(
        f"{JUDGE_NAME} judging {cfg['sample_rate']:.0%} of traces matching "
        f"{cfg['filter_string']!r} via {cfg['judge_endpoint']}: {judge}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
