"""Vehicle Routing Problem via OR-Tools Routing (Blueprint §4.3.1).

Stage 4 implementation.

Formulation (CVRP):
    Minimise: Σ_v Σ_{(i,j) ∈ route_v} dist(i, j)
    Subject to:
        • Each customer visited exactly once.
        • Each route begins and ends at the depot.
        • Σ_{i ∈ route_v} demand[i] ≤ vehicle_capacity  for every vehicle v.

    Arc costs are Euclidean distances scaled to integers (×_SCALE) so
    OR-Tools can use its integer LP / branch-and-bound internally.
    Reported distances are divided back to float.

Two methods:
    * up to _EXACT_MAX_STOPS customers: dynamic programming over customer sets,
      which proves the plan optimal (status OPTIMAL) in well under a second;
    * above that: OR-Tools guided local search. That search never proves
      optimality and always uses its whole time limit, so the status is
      FEASIBLE and the limit comes from config.yaml (solvers.vrp_time_limit_sec).
"""

from __future__ import annotations

import math
from typing import Any

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

_SCALE: int = 10_000  # float → integer precision multiplier
_EXACT_MAX_STOPS: int = 9  # 3^n set splits per vehicle: about 20,000 at n = 9
_DEFAULT_TIME_LIMIT_S: int = 5


def _solve_exact(
    depot: int, dist: list[list[int]], demand: list[int], capacity: int, vehicles: int
) -> list[list[int]] | None:
    """Optimal routes (depot to depot node lists), or None when none exist.

    Held-Karp gives the shortest tour of every customer set that fits one
    vehicle; a second pass splits all customers over at most ``vehicles`` sets.
    """
    customers = [i for i in range(len(dist)) if i != depot]
    n, full = len(customers), (1 << len(customers)) - 1
    inf = math.inf
    path = [[inf] * n for _ in range(full + 1)]
    back = [[-1] * n for _ in range(full + 1)]
    for i, c in enumerate(customers):
        path[1 << i][i] = dist[depot][c]
    tour, last = [inf] * (full + 1), [-1] * (full + 1)
    for mask in range(1, full + 1):
        if sum(demand[customers[i]] for i in range(n) if mask >> i & 1) > capacity:
            continue
        for i in range(n):
            here = path[mask][i]
            if here == inf:
                continue
            if here + dist[customers[i]][depot] < tour[mask]:
                tour[mask], last[mask] = here + dist[customers[i]][depot], i
            for j in range(n):
                if not mask >> j & 1:
                    step = here + dist[customers[i]][customers[j]]
                    if step < path[mask | 1 << j][j]:
                        path[mask | 1 << j][j], back[mask | 1 << j][j] = step, i
    best = [0.0] + [inf] * full
    picks: list[list[int]] = []
    for _ in range(min(vehicles, n)):
        nxt, pick = best[:], [0] * (full + 1)
        for mask in range(1, full + 1):
            sub = mask
            while sub:
                if best[mask ^ sub] + tour[sub] < nxt[mask]:
                    nxt[mask], pick[mask] = best[mask ^ sub] + tour[sub], sub
                sub = (sub - 1) & mask
        best = nxt
        picks.append(pick)
    if best[full] == inf:
        return None
    routes, mask = [], full
    for pick in reversed(picks):
        sub = pick[mask]
        if not sub:
            continue
        mask ^= sub
        stops, node = [], last[sub]
        while node != -1:
            stops.append(customers[node])
            sub, node = sub ^ (1 << node), back[sub][node]
        routes.append([depot, *reversed(stops), depot])
    return routes


def _euclidean_dist_matrix(locations: list[dict]) -> list[list[int]]:
    """Return integer-scaled Euclidean distance matrix."""
    n = len(locations)
    return [
        [
            int(
                math.hypot(
                    locations[i]["x"] - locations[j]["x"],
                    locations[i]["y"] - locations[j]["y"],
                )
                * _SCALE
            )
            for j in range(n)
        ]
        for i in range(n)
    ]


def solve_vrp(
    depot: int,
    locations: list[dict],
    vehicle_capacity: int,
    num_vehicles: int,
    time_limit_sec: int = _DEFAULT_TIME_LIMIT_S,
) -> dict:
    """Solve CVRP minimising total Euclidean distance.

    Args:
        depot: Index of the depot in locations list.
        locations: [{id, x, y, demand}]
        vehicle_capacity: Max load per vehicle.
        num_vehicles: Fleet size.
        time_limit_sec: Search time for instances too large for the exact method.

    Returns:
        {status, total_distance, routes: [{vehicle, stops, distance}]}
    """
    if not locations:
        return {"status": "OPTIMAL", "total_distance": 0.0, "routes": []}

    n = len(locations)
    dist_matrix = _euclidean_dist_matrix(locations)

    if n - 1 <= _EXACT_MAX_STOPS:
        demand = [int(loc.get("demand", 0)) for loc in locations]
        exact = _solve_exact(depot, dist_matrix, demand, int(vehicle_capacity), int(num_vehicles))
        if exact is None:
            return {"status": "INFEASIBLE", "total_distance": 0.0, "routes": []}
        exact_routes: list[dict[str, Any]] = [
            {
                "vehicle": v,
                "stops": stops,
                "distance": round(
                    sum(dist_matrix[a][b] for a, b in zip(stops, stops[1:])) / _SCALE, 4
                ),
            }
            for v, stops in enumerate(exact)
        ]
        return {
            "status": "OPTIMAL",
            "total_distance": round(sum(r["distance"] for r in exact_routes), 4),
            "routes": exact_routes,
        }

    manager = pywrapcp.RoutingIndexManager(n, num_vehicles, depot)
    routing = pywrapcp.RoutingModel(manager)

    # --- Distance (cost) callback ---
    def distance_callback(from_index: int, to_index: int) -> int:
        return dist_matrix[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

    transit_cb_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    # --- Capacity dimension ---
    def demand_callback(from_index: int) -> int:
        node = manager.IndexToNode(from_index)
        return int(locations[node].get("demand", 0))

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_cb_idx,
        0,  # no slack
        [int(vehicle_capacity)] * num_vehicles,
        True,  # start cumul at zero
        "Capacity",
    )

    # --- Search parameters ---
    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_params.time_limit.seconds = max(1, int(time_limit_sec))

    solution = routing.SolveWithParameters(search_params)
    if solution is None:
        return {"status": "INFEASIBLE", "total_distance": 0.0, "routes": []}

    # --- Extract routes ---
    routes = []
    total_distance = 0.0

    for v in range(num_vehicles):
        index = routing.Start(v)
        stops: list[int] = []
        route_dist_scaled: int = 0

        while not routing.IsEnd(index):
            stops.append(manager.IndexToNode(index))
            next_index = solution.Value(routing.NextVar(index))
            route_dist_scaled += routing.GetArcCostForVehicle(index, next_index, v)
            index = next_index

        stops.append(manager.IndexToNode(index))  # end depot

        # Only include routes that visit at least one customer node
        if len(stops) > 2:
            route_dist = round(route_dist_scaled / _SCALE, 4)
            routes.append(
                {
                    "vehicle": v,
                    "stops": stops,
                    "distance": route_dist,
                }
            )
            total_distance += route_dist

    return {
        "status": "FEASIBLE",  # local search: a good plan, not a proven optimum
        "total_distance": round(total_distance, 4),
        "routes": routes,
    }
