"""Approval of costly plans, through the real graph and the real HTTP routes.

Covers the 5 approval scenarios that failed in the evaluation of 2026-12-23 (K7).
Only the language model and Redis are replaced.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from app.agents import approval, orchestrator
from app.agents.graph_state import AgentState
from app.api import routes_approve
from app.api.schemas import IntentClassification
from app.mcp import server_cvxpy, server_ortools
from app.security import counters, users
from app.security.jwt_auth import create_access_token
from app.security.principal import Principal, acting_as
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

PASSWORD = "shared-manager-password"  # noqa: S105 - test value
ALICE = Principal("alice", "analyst", "acme")


class FakeRedis:
    """The few commands the decision store uses."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def setex(self, key: str, _ttl: int, value: str) -> None:
        self.data[key] = value

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        if nx and key in self.data:
            return False
        self.data[key] = value
        return True

    async def get(self, key: str) -> str | None:
        return self.data.get(key)

    async def delete(self, key: str) -> None:
        self.data.pop(key, None)

    async def ttl(self, _key: str) -> int:
        return 100


class Settings:
    """Real settings with a known manager password and no named accounts."""

    def __init__(self, **overrides: Any) -> None:
        from app.config import get_settings

        self._real = get_settings()
        self._over = {"manager_approval_password": PASSWORD, "app_users": "", **overrides}

    def __getattr__(self, name: str) -> Any:
        return self._over[name] if name in self._over else getattr(self._real, name)


def plan(cost: float) -> dict[str, Any]:
    return {"status": "OPTIMAL", "total_cost": cost, "flows": []}


@pytest.fixture
def redis() -> Iterator[FakeRedis]:
    store = FakeRedis()
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="Plan summary."))
    intent = IntentClassification(
        intent="mcnf_solve", intent_confidence=0.95, ddd_context="logistics", reasoning="t"
    )
    orchestrator._GRAPH = None
    with (
        patch.object(orchestrator, "_get_redis", return_value=store),
        patch.object(routes_approve, "_get_redis", return_value=store),
        patch.object(routes_approve, "get_settings", return_value=Settings()),
        patch.object(users, "get_settings", return_value=Settings()),
        patch.object(orchestrator, "llm_classify_intent", new=AsyncMock(return_value=intent)),
        patch.object(orchestrator, "_make_llm", return_value=llm),
        patch.object(orchestrator, "with_quota_fallback", side_effect=lambda x, **_: x),
        patch.object(orchestrator, "_extract_mcnf_params", new=AsyncMock(return_value=_PARAMS)),
    ):
        yield store
    orchestrator._GRAPH = None


_PARAMS = orchestrator.SolveMcnfInput.model_validate(
    {
        "nodes": ["A", "B"],
        "arcs": [{"from": "A", "to": "B", "capacity": 10, "cost_per_unit": 1}],
        "commodities": [{"source": "A", "sink": "B", "demand": 1}],
    }
)


async def ask(cost: float, who: Principal | None = ALICE) -> Any:
    with (
        patch.object(orchestrator, "solve_mcnf", new=lambda **_: plan(cost)),
        acting_as(who),
    ):
        return await orchestrator.run_orchestrator("route goods at unit cost 1")


def client(who: Principal | None = ALICE) -> AsyncClient:
    app = FastAPI()
    app.include_router(routes_approve.router)
    headers = {}
    if who:
        token = create_access_token(who.subject, who.role, who.tenant)
        headers["Authorization"] = f"Bearer {token}"
    return AsyncClient(transport=ASGITransport(app), base_url="http://t", headers=headers)


def decision(approved: bool = True, password: str = PASSWORD, by: str = "m.lee") -> dict:
    return {"approved": approved, "password": password, "approved_by": by}


# ── which plans are held ───────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(("cost", "held"), [(9_999.99, False), (10_000, False), (10_000.01, True)])
async def test_limit_is_exact(redis: FakeRedis, cost: float, held: bool) -> None:
    response = await ask(cost)
    assert response.human_approval_required is held
    assert (response.decision_id is not None) is held


@pytest.mark.parametrize(
    "intent", ["mcnf_solve", "disruption_resource", "robust_allocate", "meio_optimize"]
)
def test_every_priced_solver_is_gated(intent: str) -> None:
    assert approval.assess_single(intent, plan(20_000)).hold
    assert not approval.assess_single(intent, plan(20)).hold


@pytest.mark.parametrize(
    "out",
    [{"status": "OPTIMAL", "total_ss_cost": 986_912.0}, plan(float("nan")), {"status": "FEASIBLE"}],
)
def test_plan_without_a_readable_cost_is_held(out: dict) -> None:
    assert approval.assess_single("meio_optimize", out).hold


def test_schedules_and_missing_plans_are_not_held() -> None:
    assert not approval.assess_single("jsp_schedule", {"status": "OPTIMAL", "makespan": 8}).hold
    assert not approval.assess_single("mcnf_solve", {"status": "needs_clarification"}).hold


@pytest.mark.asyncio
async def test_safety_stock_plan_above_the_limit_waits() -> None:
    stages = [{"holding_cost": 500, "demand_std": 400, "lead_time": 9, "predecessors": []}]
    from app.solvers.meio_gsm import solve_meio_gsm

    verdict = await approval.assess("meio_optimize", solve_meio_gsm(stages, 0.95), None, "p")
    assert verdict.hold
    assert verdict.cost == pytest.approx(986_912, rel=1e-4)


@pytest.mark.asyncio
async def test_order_split_into_several_requests_is_held(redis: FakeRedis) -> None:
    held = [(await ask(4_000)).human_approval_required for _ in range(5)]
    # 4,000 and 8,000 pass; every further one would reach 12,000.
    assert held == [False, False, True, True, True]


@pytest.mark.asyncio
async def test_running_total_is_per_user_and_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [1_000.0]
    monkeypatch.setattr(counters.time, "time", lambda: clock[0])
    assert await counters.add_spend("a", "1", 6_000, 3600) == 6_000
    assert await counters.add_spend("b", "2", 6_000, 3600) == 6_000
    assert await counters.add_spend("a", "3", 6_000, 3600) == 12_000
    clock[0] += 3601
    assert await counters.add_spend("a", "4", 1_000, 3600) == 1_000


@pytest.mark.asyncio
async def test_mcp_servers_withhold_costly_plans() -> None:
    arcs = [{"from": "A", "to": "B", "capacity": 9_000, "cost_per_unit": 5}]
    out = await server_ortools.tool_solve_mcnf(
        ["A", "B"], arcs, [{"source": "A", "sink": "B", "demand": 6_000}]
    )
    assert out["status"] == "APPROVAL_REQUIRED"
    assert out["total_cost"] == pytest.approx(30_000)
    assert "flows" not in out
    stages = [{"holding_cost": 500, "demand_std": 400, "lead_time": 9, "predecessors": []}]
    held = await server_cvxpy.tool_solve_meio_gsm(stages, 0.95)
    assert "safety_stocks" not in held


@pytest.mark.asyncio
async def test_unreachable_store_never_offers_a_decision(redis: FakeRedis) -> None:
    redis.setex = AsyncMock(side_effect=ConnectionError("down"))  # type: ignore[method-assign]
    response = await ask(50_000)
    assert response.human_approval_required and response.decision_id is None
    assert response.error == "approval_store_unavailable"
    assert "Do not act on the plan" in response.content


# ── deciding ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_decision_reaches_the_answer_and_cannot_be_repeated(
    redis: FakeRedis, approved: bool
) -> None:
    url = f"/api/approve/{(await ask(50_000)).decision_id}"
    seen: list[str | None] = []
    real = orchestrator.synthesize_response

    async def spy(state: AgentState) -> AgentState:
        seen.append(state.get("approval_status"))
        return await real(state)

    orchestrator._GRAPH = None
    with patch.object(orchestrator, "synthesize_response", new=spy):
        async with client() as http:
            first = await http.post(url, json=decision(approved))
            second = await http.post(url, json=decision(not approved))
    expected = "approved" if approved else "rejected"
    assert (first.status_code, first.json()["status"]) == (200, expected)
    assert first.json()["submitted_by"] == "alice"
    assert seen == [expected]
    assert second.status_code == 409


@pytest.mark.asyncio
async def test_restart_does_not_lose_a_pending_decision(redis: FakeRedis) -> None:
    decision_id = (await ask(50_000)).decision_id
    orchestrator._GRAPH = None  # a new process has no paused runs
    async with client() as http:
        reply = await http.post(f"/api/approve/{decision_id}", json=decision())
    assert reply.json()["status"] == "approved"
    assert reply.json()["final_response"] == "Plan summary."


@pytest.mark.asyncio
async def test_run_that_cannot_resume_stays_pending(redis: FakeRedis) -> None:
    decision_id = (await ask(50_000)).decision_id
    with patch.object(orchestrator, "resume_orchestrator", new=AsyncMock(return_value=None)):
        async with client() as http:
            reply = await http.post(f"/api/approve/{decision_id}", json=decision())
    assert reply.status_code == 503
    assert json.loads(redis.data[f"hitl:{decision_id}"])["status"] == "pending"
    assert f"hitl-lock:{decision_id}" not in redis.data


@pytest.mark.asyncio
async def test_simultaneous_decisions_exactly_one_accepted(redis: FakeRedis) -> None:
    decision_id = (await ask(50_000)).decision_id
    real = orchestrator.resume_orchestrator

    async def slow(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.1)
        return await real(*args, **kwargs)

    with patch.object(orchestrator, "resume_orchestrator", new=slow):
        async with client() as http:
            replies = await asyncio.gather(
                *(http.post(f"/api/approve/{decision_id}", json=decision(a)) for a in (True, False))
            )
    assert sorted(r.status_code for r in replies) == [200, 409]
    winner = next(r for r in replies if r.status_code == 200)
    assert json.loads(redis.data[f"hitl:{decision_id}"])["status"] == winner.json()["status"]


# ── who may decide ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_wrong_password_leaves_the_decision_pending(redis: FakeRedis) -> None:
    url = f"/api/approve/{(await ask(50_000)).decision_id}"
    async with client() as http:
        assert (await http.post(url, json=decision(password="wrong"))).status_code == 403
        assert (await http.get(url)).json()["status"] == "pending"


@pytest.mark.asyncio
async def test_password_guessing_is_blocked(redis: FakeRedis) -> None:
    url = f"/api/approve/{(await ask(50_000)).decision_id}"
    async with client() as http:
        codes = [
            (await http.post(url, json=decision(password=f"guess{i}"))).status_code
            for i in range(8)
        ]
        assert codes == [403] * 5 + [429] * 3
        assert (await http.post(url, json=decision())).status_code == 429
    async with client(Principal("bob", "analyst", "acme")) as http:
        assert (await http.post(url, json=decision())).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("who", "code"), [(None, 401), (Principal("eve", "manager", "globex"), 404), (ALICE, 200)]
)
async def test_decision_is_visible_only_inside_its_tenant(
    redis: FakeRedis, who: Principal | None, code: int
) -> None:
    decision_id = (await ask(50_000)).decision_id
    async with client(who) as http:
        assert (await http.get(f"/api/approve/{decision_id}")).status_code == code


@pytest.mark.asyncio
async def test_named_manager_replaces_the_shared_password(redis: FakeRedis) -> None:
    accounts = {
        name: {"password_hash": users.hash_password(f"{name}-password"), "role": role, "tenant": t}
        for name, role, t in [
            ("mia", "manager", "acme"),
            ("alice", "analyst", "acme"),
            ("gus", "manager", "globex"),
        ]
    }
    url = f"/api/approve/{(await ask(50_000)).decision_id}"
    with patch.object(users, "get_settings", return_value=Settings(app_users=json.dumps(accounts))):
        async with client() as http:
            for by, password in [
                ("mia", PASSWORD),
                ("alice", "alice-password"),
                ("gus", "gus-password"),
            ]:
                reply = await http.post(url, json=decision(by=by, password=password))
                assert reply.status_code == 403, by
            reply = await http.post(url, json=decision(by="mia", password="mia-password"))
    assert (reply.status_code, reply.json()["approved_by"]) == (200, "mia")
