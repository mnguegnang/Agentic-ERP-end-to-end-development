"""Role-Based Access Control (Blueprint §2.4).

Stage 4 implementation.
"""

from __future__ import annotations

from enum import StrEnum


class Role(StrEnum):
    VIEWER = "viewer"  # read-only queries
    ANALYST = "analyst"  # queries + solver invocations
    MANAGER = "manager"  # analyst rights + approves or rejects held plans
    ADMIN = "admin"  # full access including KG writes


_ANALYST_INTENTS: frozenset[str] = frozenset(
    {
        "kg_query",
        "contract_query",
        "mcnf_solve",
        "disruption_resource",
        "meio_optimize",
        "bullwhip_analyze",
        "jsp_schedule",
        "vrp_route",
        "robust_allocate",
        "multi_step",
        "out_of_scope_or_help",
    }
)

# Map role → allowed intents. Enforced by orchestrator.route_by_intent.
ROLE_PERMISSIONS: dict[Role, frozenset[str]] = {
    Role.VIEWER: frozenset({"kg_query", "contract_query", "out_of_scope_or_help"}),
    Role.ANALYST: _ANALYST_INTENTS,
    Role.MANAGER: _ANALYST_INTENTS,
    Role.ADMIN: frozenset({"*"}),
}

APPROVER_ROLES: frozenset[Role] = frozenset({Role.MANAGER, Role.ADMIN})


def is_allowed(role: Role | str, intent: str) -> bool:
    """True when ``role`` may use ``intent``. An unknown role may use nothing."""
    try:
        perms = ROLE_PERMISSIONS[Role(role)]
    except (KeyError, ValueError):
        return False
    return "*" in perms or intent in perms
