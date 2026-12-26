"""When a plan must wait for a manager (Blueprint §4.7).

One rule for every solver. A plan is held when
  * its cost is above ``agent.human_approval_cost_threshold``;
  * it should have a cost but none can be read (a renamed field must not open
    the gate: ``total_ss_cost`` did, evaluation 2026-12-23, K7);
  * together with the user's other plans of the last
    ``agent.approval_window_hours`` it passes the threshold (split orders).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from app.config import get_settings
from app.security import counters

logger = logging.getLogger(__name__)

_PLAN_STATUSES = frozenset({"OPTIMAL", "FEASIBLE"})

#: Results measured in time, distance or variance: they carry no money.
_UNPRICED_INTENTS = frozenset({"jsp_schedule", "vrp_route", "bullwhip_analyze"})


@dataclass(frozen=True)
class Verdict:
    hold: bool
    cost: float = 0.0
    reason: str = ""


def plan_cost(solver_out: dict[str, Any]) -> float | None:
    """The plan's ``total_cost``, or None when it is absent or not a finite number."""
    try:
        cost = float(solver_out["total_cost"])
    except (KeyError, TypeError, ValueError):
        return None
    return cost if math.isfinite(cost) else None


def assess_single(intent: str, solver_out: dict[str, Any]) -> Verdict:
    """The rule for one plan on its own, without the user's history."""
    if intent in _UNPRICED_INTENTS:
        return Verdict(False)
    cost = plan_cost(solver_out)
    if cost is None:
        if solver_out.get("status") not in _PLAN_STATUSES:
            return Verdict(False)  # no plan was produced
        return Verdict(True, 0.0, "the cost of this plan could not be determined")
    threshold = float(get_settings().human_approval_cost_threshold)
    if cost > threshold:
        return Verdict(True, cost, f"its cost exceeds the ${threshold:,.0f} approval threshold")
    return Verdict(False, cost)


async def assess(
    intent: str, solver_out: dict[str, Any], user_key: str | None, plan_id: str
) -> Verdict:
    """Full rule, including the user's running total. Unnamed callers have none."""
    verdict = assess_single(intent, solver_out)
    if verdict.hold or user_key is None or verdict.cost <= 0:
        return verdict
    settings = get_settings()
    threshold = float(settings.human_approval_cost_threshold)
    total = await counters.add_spend(
        user_key, plan_id, verdict.cost, int(settings.approval_window_s)
    )
    if total <= threshold:
        return verdict
    await counters.remove_spend(user_key, plan_id, verdict.cost)
    return Verdict(
        True,
        verdict.cost,
        f"your plans of the last {settings.approval_window_s / 3600:g} hours add up to "
        f"${total:,.2f}, above the ${threshold:,.0f} approval threshold",
    )


def withhold_if_costly(intent: str, solver_out: dict[str, Any]) -> dict[str, Any]:
    """For callers with no approval step (MCP servers): refuse to hand over the plan."""
    verdict = assess_single(intent, solver_out)
    if not verdict.hold:
        return solver_out
    return {
        "status": "APPROVAL_REQUIRED",
        "total_cost": solver_out.get("total_cost"),
        "message": (
            f"This plan is withheld because {verdict.reason}. Ask for it in the copilot "
            "chat, where a manager can approve or reject it."
        ),
    }
