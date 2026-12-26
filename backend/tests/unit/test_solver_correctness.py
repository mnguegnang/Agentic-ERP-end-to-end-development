"""Every solver against an independent method on random small problems.

The evaluation of 2026-12-23 planted one fault per solver and only the network
flow fault was noticed. Each check here recomputes the optimum another way.
"""

from __future__ import annotations

import itertools
import math
import random
from statistics import NormalDist

import numpy as np
import pytest
from app.solvers.bullwhip import analyze_bullwhip
from app.solvers.disruption import solve_disruption
from app.solvers.jsp import solve_jsp
from app.solvers.mcnf import solve_mcnf
from app.solvers.meio_gsm import solve_meio_gsm
from app.solvers.robust_minmax import solve_robust_minmax
from app.solvers.vrp import solve_vrp

_SEEDS = range(12)


# ── safety stock ───────────────────────────────────────────────────────────


def _ss_cost(stages: list[dict], times: tuple[float, ...], z: float) -> float:
    """Cost of a plan, or infinity when a net lead time is negative."""
    total = 0.0
    for i, st in enumerate(stages):
        net = st["lead_time"] + max((times[p] for p in st["predecessors"]), default=0) - times[i]
        if net < -1e-6:
            return math.inf
        total += st["holding_cost"] * z * st["demand_std"] * math.sqrt(max(net, 0.0))
    return total


def _network(rng: random.Random, n: int, several_predecessors: bool) -> list[dict]:
    stages = []
    for i in range(n):
        k = rng.randint(1, min(i, 3 if several_predecessors else 1)) if i else 0
        stages.append(
            {
                "holding_cost": round(rng.uniform(0.2, 9), 2),
                "demand_std": rng.randint(5, 40),
                "lead_time": rng.randint(1, 4),
                "predecessors": sorted(rng.sample(range(i), k)),
            }
        )
    return stages


@pytest.mark.parametrize("several_predecessors", [False, True], ids=["tree", "general"])
@pytest.mark.parametrize("seed", _SEEDS)
def test_safety_stock_plan_is_optimal(seed: int, several_predecessors: bool) -> None:
    """Brute force over every whole-period plan: with whole lead times the optimum is one."""
    rng = random.Random(seed)
    stages = _network(rng, 4, several_predecessors)
    fed = {p for st in stages for p in st["predecessors"]}
    longest = sum(st["lead_time"] for st in stages)
    choices = [range(longest + 1) if i in fed else (0,) for i in range(len(stages))]
    z = NormalDist().inv_cdf(0.95)
    best = min(_ss_cost(stages, times, z) for times in itertools.product(*choices))

    out = solve_meio_gsm(stages, 0.95)

    assert out["status"] == "OPTIMAL"
    assert out["total_cost"] == pytest.approx(best, rel=1e-5)
    assert _ss_cost(stages, tuple(out["service_times"]), z) == pytest.approx(best, rel=1e-5)
    assert out["total_cost"] == out["total_ss_cost"]


def test_safety_stock_without_proof_is_not_called_optimal(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.solvers import meio_gsm

    monkeypatch.setattr(meio_gsm, "_MAX_GRID", 1)
    stages = _network(random.Random(1), 4, True)
    out = solve_meio_gsm(stages, 0.95)
    assert out["status"] == "FEASIBLE"
    z = NormalDist().inv_cdf(0.95)
    assert _ss_cost(stages, tuple(out["service_times"]), z) == pytest.approx(out["total_cost"])


def test_service_level_below_one_half_is_refused() -> None:
    with pytest.raises(ValueError, match="service_level"):
        solve_meio_gsm(_network(random.Random(0), 2, False), 0.3)


# ── vehicle routing ────────────────────────────────────────────────────────


def _locations(rng: random.Random, customers: int) -> list[dict]:
    depot = {"id": "d", "x": 0.0, "y": 0.0, "demand": 0}
    return [depot] + [
        {"id": f"c{i}", "x": rng.uniform(0, 50), "y": rng.uniform(0, 50), "demand": 4 + i % 3}
        for i in range(customers)
    ]


def _distance(locs: list[dict], stops: list[int]) -> float:
    return sum(
        math.hypot(locs[a]["x"] - locs[b]["x"], locs[a]["y"] - locs[b]["y"])
        for a, b in zip(stops, stops[1:])
    )


@pytest.mark.parametrize("seed", _SEEDS)
def test_vrp_plan_is_optimal_and_fits_the_vehicles(seed: int) -> None:
    locs, capacity = _locations(random.Random(seed), 5), 14
    best = math.inf
    for order in itertools.permutations(range(1, 6)):
        for cut in range(6):  # two vehicles: split the sequence once
            routes = [order[:cut], order[cut:]]
            if all(sum(locs[s]["demand"] for s in r) <= capacity for r in routes):
                best = min(best, sum(_distance(locs, [0, *r, 0]) for r in routes if r))

    out = solve_vrp(0, locs, capacity, 2)

    if best == math.inf:
        assert out["status"] == "INFEASIBLE"
        return
    assert out["status"] == "OPTIMAL"
    assert out["total_distance"] == pytest.approx(best, rel=1e-3)
    assert sorted(s for r in out["routes"] for s in r["stops"][1:-1]) == [1, 2, 3, 4, 5]


def test_large_vrp_respects_time_limit_and_is_not_called_optimal() -> None:
    import time

    locs, capacity = _locations(random.Random(3), 14), 30
    started = time.monotonic()
    out = solve_vrp(0, locs, capacity, 4, time_limit_sec=1)
    assert time.monotonic() - started < 5
    assert out["status"] == "FEASIBLE"
    assert all(sum(locs[s]["demand"] for s in r["stops"]) <= capacity for r in out["routes"])
    assert sorted(s for r in out["routes"] for s in r["stops"][1:-1]) == list(range(1, 15))


# ── network flow, job shop, robust allocation, disruption ──────────────────


def test_network_flow_overflows_to_the_dearer_arc() -> None:
    arcs = [
        {"from": "A", "to": "B", "capacity": 60, "cost_per_unit": 1},
        {"from": "A", "to": "C", "capacity": 100, "cost_per_unit": 2},
        {"from": "C", "to": "B", "capacity": 100, "cost_per_unit": 3},
    ]
    out = solve_mcnf(["A", "B", "C"], arcs, [{"source": "A", "sink": "B", "demand": 100}])
    assert out["total_cost"] == pytest.approx(60 * 1 + 40 * 5)


def test_job_shop_keeps_operation_order() -> None:
    job = {"operations": [{"machine": 0, "duration": 3}, {"machine": 1, "duration": 2}]}
    out = solve_jsp([job, job])
    ops = {(s["job"], s["op"]): s for s in out["schedule"]}
    assert all(ops[(j, 1)]["start"] >= ops[(j, 0)]["end"] for j in (0, 1))
    assert out["makespan"] == 8  # 3 + 3 on machine 0, then 2


@pytest.mark.parametrize("omega", [0.0, 1.0, 3.0])
def test_robust_cost_includes_the_uncertainty_term(omega: float) -> None:
    suppliers = [
        {"cost_mean": 10.0, "cost_uncertainty": 4.0, "capacity": 100},
        {"cost_mean": 12.0, "cost_uncertainty": 1.0, "capacity": 100},
    ]
    share = np.linspace(0, 100, 100_001)
    cost = 10 * share + 12 * (100 - share)
    cost += omega * np.sqrt((4 * share) ** 2 + (100 - share) ** 2)
    out = solve_robust_minmax(suppliers, 100, omega)
    assert out["total_cost"] == pytest.approx(float(cost.min()), rel=1e-4)


def test_disruption_buys_from_the_cheapest_suppliers_first() -> None:
    suppliers = [
        {"id": "dear", "component": "C1", "cost": 9.0, "capacity": 100},
        {"id": "cheap", "component": "C1", "cost": 5.0, "capacity": 80},
    ]
    out = solve_disruption(["C1"], suppliers, [{"component": "C1", "quantity": 100}])
    assert out["total_cost"] == pytest.approx(80 * 5 + 20 * 9)


def test_disruption_adds_up_repeated_demand_for_a_component() -> None:
    supplier = {"id": "A", "component": "C1", "cost": 5.0, "capacity": 500}
    demands = [{"component": "C1", "quantity": 100}, {"component": "C1", "quantity": 50}]
    out = solve_disruption(["C1"], [supplier], demands)
    assert out["allocations"][0]["quantity"] == 150


# ── bullwhip ───────────────────────────────────────────────────────────────


def test_bullwhip_ratio_matches_theory() -> None:
    """Chen et al. (1999): 1 + 2L/p + 2L²/p² = 2.5 for L = 2, p = 4 and random demand."""
    demand = np.random.default_rng(1).normal(1000, 50, 60_000).tolist()
    ratio = analyze_bullwhip(demand, 2, 4, 2)["amplification_ratios"][0]
    assert ratio == pytest.approx(2.5, rel=0.03)


@pytest.mark.parametrize("periods", [15, 16, 400])
def test_spectral_radius_does_not_depend_on_series_length(periods: int) -> None:
    demand = np.random.default_rng(1).normal(100, 10, periods).tolist()
    out = analyze_bullwhip(demand, 1, 4, 2)
    assert out["spectral_radius"] == pytest.approx(abs(out["ar1_rho"]), abs=1e-6)
    assert out["spectral_radius"] < 0.5


def test_constant_demand_is_not_an_error() -> None:
    out = analyze_bullwhip([100.0] * 8, 1, 4, 2)
    assert out["amplification_ratios"] == [1.0]
    assert out["spectral_radius"] == 0.0
