"""MEIO Guaranteed Service Model, solved exactly (Blueprint §4.3.2).

Formulation (GSM, Graves & Willems 2000). Stage i quotes an outgoing service
time s[i] and receives an incoming service time SI[i]:

    minimise    sum_i holding[i] * z * demand_std[i] * sqrt(NLT[i])
    subject to  NLT[i] = lead_time[i] + SI[i] - s[i] >= 0
                SI[i] >= s[p]   for every predecessor p of i
                s, SI >= 0;     s[i] = 0 for customer-facing stages

Why not a local search: the objective is concave, so every vertex of the
feasible polyhedron can be a local optimum. SLSQP with a few restarts reported
OPTIMAL for plans up to 123% too expensive (evaluation 2026-12-23, K3).

Exact method: a concave function that is bounded below on a pointed polyhedron
attains its minimum at a vertex. At a vertex every variable is linked by tight
constraints to a variable that is 0, and each link adds 0 or +/- one lead time.
Every service time in some optimal plan is therefore a signed sum of distinct
lead times. On that finite grid:

    * forest networks: dynamic programming over the tree (Graves & Willems);
    * networks with undirected cycles: enumerate the service time of the stages
      that close a cycle, then run the same dynamic program for each choice.

``OPTIMAL`` is returned only on these two paths. If the grid or the enumeration
exceeds its work limit, a coordinate search runs and the status is ``FEASIBLE``.

References:
    Graves, S. C., & Willems, S. P. (2000). Optimizing strategic safety stock
    placement in supply chains. Manufacturing & Service Operations Management.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import norm

#: Largest service-time grid for the exact method (each stage costs grid² steps).
_MAX_GRID = 1500
#: Limit on (enumerated choices x stages x grid²) for networks with cycles.
_MAX_WORK = 4e8
_DECIMALS = 9
_TOL = 1e-9


def _service_time_grid(lead_times: list[float], max_time: float) -> np.ndarray | None:
    """All signed sums of distinct lead times in [0, max_time]; None if too many."""
    sums = {0.0}
    for lead in lead_times:
        if lead <= 0:
            continue
        sums |= {round(v + d, _DECIMALS) for v in sums for d in (lead, -lead)}
        # Partial sums may be negative or large before later terms bring them back.
        if len(sums) > 4 * _MAX_GRID:
            return None
    grid = sorted(v for v in sums if -_TOL <= v <= max_time + _TOL)
    return np.array(grid) if len(grid) <= _MAX_GRID else None


def _longest_path_time(lead_times: list[float], preds: list[list[int]]) -> float:
    """Longest cumulative lead time: no useful service time is larger."""
    memo: dict[int, float] = {}

    def upto(i: int) -> float:
        if i not in memo:
            memo[i] = lead_times[i] + max((upto(p) for p in preds[i]), default=0.0)
        return memo[i]

    return max(upto(i) for i in range(len(lead_times)))


def _split_forest(
    preds: list[list[int]],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Split the arcs (p, i) into a spanning forest and the arcs closing a cycle."""
    parent = list(range(len(preds)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree, extra = [], []
    for i, ps in enumerate(preds):
        for p in ps:
            a, b = find(p), find(i)
            if a == b:
                extra.append((p, i))
            else:
                parent[a] = b
                tree.append((p, i))
    return tree, extra


class _ForestSolver:
    """Dynamic program over a forest; rows index SI, columns index s on the grid."""

    def __init__(
        self,
        grid: np.ndarray,
        weights: np.ndarray,
        lead_times: np.ndarray,
        preds: list[list[int]],
        ends: set[int],
        tree: list[tuple[int, int]],
    ) -> None:
        self.grid, self.n = grid, len(preds)
        self.adj: list[list[tuple[int, bool]]] = [[] for _ in range(self.n)]
        for p, i in tree:
            self.adj[i].append((p, True))  # p feeds i
            self.adj[p].append((i, False))  # i is fed by p
        self.base: list[np.ndarray] = []
        for i in range(self.n):
            nlt = lead_times[i] + grid[:, None] - grid[None, :]
            cost = np.where(nlt >= -_TOL, weights[i] * np.sqrt(np.maximum(nlt, 0.0)), np.inf)
            if not preds[i]:
                cost[1:, :] = np.inf  # raw-material stage: nothing to wait for
            if i in ends:
                cost[:, 1:] = np.inf  # customer-facing stage: immediate service
            self.base.append(cost)

    def solve(self, fixed_s: dict[int, int], min_si: dict[int, int]) -> tuple[float, list[int]]:
        """Best (cost, grid index of each s) with some s fixed and SI bounded below."""
        total, plan, seen = 0.0, [0] * self.n, [False] * self.n
        for root in range(self.n):
            if seen[root]:
                continue
            order: list[tuple[int, int, bool]] = []
            stack = [(root, -1, False)]
            while stack:
                node, par, feeds_parent = stack.pop()
                seen[node] = True
                order.append((node, par, feeds_parent))
                stack += [(m, node, feeds) for m, feeds in self.adj[node] if m != par]
            tables = {node: self._table(node, fixed_s, min_si) for node, _, _ in order}
            # Leaves first: fold each child into its parent.
            choice: dict[int, np.ndarray] = {}
            for node, par, feeds_parent in reversed(order[1:]):
                if feeds_parent:  # parent needs SI_parent >= s_node
                    best = tables[node].min(axis=0)
                    run = np.minimum.accumulate(best)
                    choice[node] = _prefix_argmin(best)
                    tables[par] += run[:, None]
                else:  # node needs SI_node >= s_parent
                    best = tables[node].min(axis=1)
                    run = np.minimum.accumulate(best[::-1])[::-1]
                    choice[node] = len(best) - 1 - _prefix_argmin(best[::-1])[::-1]
                    tables[par] += run[None, :]
            top = tables[root]
            si, s = np.unravel_index(int(np.argmin(top)), top.shape)
            if not np.isfinite(top[si, s]):
                return math.inf, plan
            total += float(top[si, s])
            picked = {root: (int(si), int(s))}
            plan[root] = int(s)
            for node, par, feeds_parent in order[1:]:
                if feeds_parent:
                    s_i = int(choice[node][picked[par][0]])
                    si_i = int(np.argmin(tables[node][:, s_i]))
                else:
                    si_i = int(choice[node][picked[par][1]])
                    s_i = int(np.argmin(tables[node][si_i, :]))
                picked[node] = (si_i, s_i)
                plan[node] = s_i
        return total, plan

    def _table(self, i: int, fixed_s: dict[int, int], min_si: dict[int, int]) -> np.ndarray:
        table = self.base[i].copy()
        if i in fixed_s:
            keep = fixed_s[i]
            table[:, :keep] = np.inf
            table[:, keep + 1 :] = np.inf
        table[: min_si.get(i, 0), :] = np.inf
        return table


def _prefix_argmin(values: np.ndarray) -> np.ndarray:
    """Index of the minimum of values[:k+1] for every k."""
    out = np.empty(len(values), dtype=int)
    best = 0
    for k, v in enumerate(values):
        if v < values[best]:
            best = k
        out[k] = best
    return out


def _exact(
    weights: np.ndarray, lead_times: np.ndarray, preds: list[list[int]], ends: set[int]
) -> list[float] | None:
    """Provably optimal service times, or None when the work limit is exceeded."""
    n = len(preds)
    grid = _service_time_grid(list(lead_times), _longest_path_time(list(lead_times), preds))
    if grid is None:
        return None
    tree, extra = _split_forest(preds)
    cut = sorted({p for p, _ in extra})
    if float(len(grid)) ** (len(cut) + 2) * n > _MAX_WORK:
        return None
    forest = _ForestSolver(grid, weights, lead_times, preds, ends, tree)
    best_cost, best_plan = math.inf, [0] * n
    for combo in itertools.product(range(len(grid)), repeat=len(cut)):
        fixed = dict(zip(cut, combo))
        min_si: dict[int, int] = {}
        for p, i in extra:
            min_si[i] = max(min_si.get(i, 0), fixed[p])
        cost, plan = forest.solve(fixed, min_si)
        if cost < best_cost - _TOL:
            best_cost, best_plan = cost, plan
    return [float(grid[k]) for k in best_plan]


def _net_lead_times(s: list[float], lead_times: np.ndarray, preds: list[list[int]]) -> np.ndarray:
    return np.array(
        [lead_times[i] + max((s[p] for p in preds[i]), default=0.0) - s[i] for i in range(len(s))]
    )


def _coordinate_search(
    weights: np.ndarray, lead_times: np.ndarray, preds: list[list[int]], ends: set[int]
) -> list[float]:
    """Good valid plan without a proof: change one stage at a time until no gain."""

    def cost(s: list[float]) -> float:
        nlt = _net_lead_times(s, lead_times, preds)
        if (nlt < -_TOL).any():
            return math.inf
        return float(weights @ np.sqrt(np.maximum(nlt, 0.0)))

    s = [0.0] * len(preds)
    best = cost(s)
    improved = True
    while improved:
        improved = False
        for i in range(len(s)):
            if i in ends:
                continue
            full = float(lead_times[i]) + max((s[p] for p in preds[i]), default=0.0)
            for option in {0.0, full, *(v for v in s if v <= full)}:
                trial = [*s[:i], option, *s[i + 1 :]]
                value = cost(trial)
                if value < best - _TOL:
                    s, best, improved = trial, value, True
    return s


def solve_meio_gsm(
    stages: list[dict],
    service_level: float,
) -> dict:
    """Optimise safety stocks across a multi-echelon inventory network.

    Args:
        stages: [{holding_cost, demand_std, lead_time, predecessors: [int]}]
        service_level: Target service level in [0.5, 1).

    Returns:
        {status, total_cost, total_ss_cost, service_times, safety_stocks}.
        ``total_cost`` repeats ``total_ss_cost`` under the name every costed
        solver uses; the approval gate reads it.
    """
    if not stages:
        return {
            "status": "OPTIMAL",
            "total_cost": 0.0,
            "total_ss_cost": 0.0,
            "service_times": [],
            "safety_stocks": [],
        }
    if not 0.5 <= float(service_level) < 1.0:
        raise ValueError(f"service_level must be in [0.5, 1), got {service_level}")

    n = len(stages)
    z = float(norm.ppf(float(service_level)))
    holding = np.array([float(s["holding_cost"]) for s in stages])
    demand_std = np.array([float(s["demand_std"]) for s in stages])
    lead_times = np.array([float(s["lead_time"]) for s in stages])
    preds = [sorted({int(p) for p in stage.get("predecessors", [])}) for stage in stages]
    fed_stages = {p for ps in preds for p in ps}
    ends = {i for i in range(n) if i not in fed_stages}
    weights = holding * z * demand_std

    service_times = _exact(weights, lead_times, preds, ends)
    status = "OPTIMAL"
    if service_times is None:
        service_times = _coordinate_search(weights, lead_times, preds, ends)
        status = "FEASIBLE"

    nlt = np.maximum(_net_lead_times(service_times, lead_times, preds), 0.0)
    SS_opt = z * demand_std * np.sqrt(nlt)
    total = round(float(holding @ SS_opt), 6)
    return {
        "status": status,
        "total_cost": total,
        "total_ss_cost": total,
        "service_times": [round(v, 6) for v in service_times],
        "safety_stocks": [round(float(v), 6) for v in SS_opt],
    }
