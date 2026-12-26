"""Create the MLflow AI Gateway endpoints and the judge budget (blueprint WP10, WP13).

Idempotent. Creates, when missing:

    secret       erp-anthropic          the ANTHROPIC_API_KEY, stored encrypted by the server
    model defs   erp-haiku              anthropic / llm.model (application traffic)
                 erp-judge-model        anthropic / observability.judge_model (judges)
    endpoints    erp-judge              judges for automatic evaluation (WP10)
                 erp-chat               application traffic when llm.via_gateway is true (WP13)
    budget       REJECT once the judge endpoint spends --judge-budget-usd per month (D5: $5)

Run as the MLflow admin against the server (the key goes to the server, nowhere else):

    MLFLOW_TRACKING_URI=http://localhost:5001 MLFLOW_TRACKING_USERNAME=admin \\
    MLFLOW_TRACKING_PASSWORD=... python backend/scripts/setup_gateway.py

Gateway administration has no public client in MLflow 3.18; this uses the
tracking store (REST against a server), the same calls the UI makes.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

SECRET = "erp-anthropic"
MODEL_DEF = "erp-haiku"
JUDGE_MODEL_DEF = "erp-judge-model"
JUDGE = "erp-judge"
CHAT = "erp-chat"


def _store() -> Any:
    from mlflow.tracking._tracking_service.utils import _get_store

    return _get_store()


def _by_name(items: Any, attr: str, name: str) -> Any | None:
    return next((i for i in items if getattr(i, attr, None) == name), None)


def ensure_gateway(
    store: Any,
    anthropic_key: str,
    model: str,
    judge_budget_usd: float,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Create what is missing; return ids and what was created.

    ``judge_model`` (default: ``model``) backs ``erp-judge``; it should differ
    from ``model`` so the judge never scores its own model (review F2). An
    existing ``erp-judge`` endpoint is not relinked: a warning names the fix.
    """
    from mlflow.entities.gateway_budget_policy import (
        BudgetAction,
        BudgetDuration,
        BudgetDurationUnit,
        BudgetTargetScope,
        BudgetUnit,
    )
    from mlflow.entities.gateway_endpoint import (
        GatewayEndpointModelConfig,
        GatewayModelLinkageType,
    )

    created: list[str] = []
    secret = _by_name(store.list_secret_infos(), "secret_name", SECRET)
    if secret is None:
        secret = store.create_gateway_secret(
            secret_name=SECRET, secret_value={"api_key": anthropic_key}, provider="anthropic"
        )
        created.append(f"secret {SECRET}")
    model_def = _by_name(store.list_gateway_model_definitions(), "name", MODEL_DEF)
    if model_def is None:
        model_def = store.create_gateway_model_definition(
            name=MODEL_DEF, secret_id=secret.secret_id, provider="anthropic", model_name=model
        )
        created.append(f"model {MODEL_DEF} ({model})")
    judge_def = model_def
    if judge_model and judge_model != model:
        judge_def = _by_name(store.list_gateway_model_definitions(), "name", JUDGE_MODEL_DEF)
        if judge_def is None:
            judge_def = store.create_gateway_model_definition(
                name=JUDGE_MODEL_DEF,
                secret_id=secret.secret_id,
                provider="anthropic",
                model_name=judge_model,
            )
            created.append(f"model {JUDGE_MODEL_DEF} ({judge_model})")
    endpoints = {}
    for name, served in ((JUDGE, judge_def), (CHAT, model_def)):
        endpoint = _by_name(store.list_gateway_endpoints(), "name", name)
        if endpoint is None:
            endpoint = store.create_gateway_endpoint(
                name=name,
                model_configs=[
                    GatewayEndpointModelConfig(
                        model_definition_id=served.model_definition_id,
                        linkage_type=GatewayModelLinkageType.PRIMARY,
                    )
                ],
            )
            created.append(f"endpoint {name}")
        else:
            linked = {m.model_definition_id for m in endpoint.model_mappings or []}
            if served.model_definition_id not in linked:
                print(
                    f"WARNING: endpoint {name} does not serve {served.name}; "
                    "relink it in the MLflow UI (AI Gateway -> Endpoints)."
                )
        endpoints[name] = endpoint.endpoint_id
    policies = list(store.list_budget_policies())
    budget = next(
        (p for p in policies if getattr(p, "target_value", None) == endpoints[JUDGE]), None
    )
    if budget is None:
        budget = store.create_budget_policy(
            budget_unit=BudgetUnit.USD,
            budget_amount=judge_budget_usd,
            duration=BudgetDuration(unit=BudgetDurationUnit.MONTHS, value=1),
            target_scope=BudgetTargetScope.ENDPOINT,
            budget_action=BudgetAction.REJECT,
            target_value=endpoints[JUDGE],
        )
        created.append(f"budget ${judge_budget_usd:g}/month REJECT on {JUDGE}")
    return {"endpoints": endpoints, "budget_policy_id": budget.budget_policy_id, "created": created}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--judge-budget-usd", type=float, default=5.0, help="decision D5")
    args = p.parse_args()
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        from app.config import get_settings

        key = get_settings().anthropic_api_key
    if not key:
        print("ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        return 2
    from app.config import get_settings
    from app.observability import mlflow_setup

    if mlflow_setup._configure() is None:
        print("MLflow is not configured (MLFLOW_TRACKING_URI empty or server down).")
        return 2
    from app.evals.judges import configured_judge_model

    out = ensure_gateway(
        _store(),
        key,
        get_settings().llm_model,
        args.judge_budget_usd,
        judge_model=configured_judge_model(),
    )
    for line in out["created"] or ["nothing to create: gateway already set up"]:
        print(line)
    print(f"endpoints: {out['endpoints']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
