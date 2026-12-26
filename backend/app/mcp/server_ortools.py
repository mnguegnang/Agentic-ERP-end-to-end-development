"""MCP server: mcp-solver-ortools (Blueprint §4.3.1).

Exposes solve_mcnf, solve_jsp, solve_vrp, solve_disruption. A plan above the
approval threshold is withheld: an MCP client has no manager to ask.
Stage 4 implementation.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from app.agents.approval import withhold_if_costly
from app.solvers.disruption import solve_disruption
from app.solvers.jsp import solve_jsp
from app.solvers.mcnf import solve_mcnf
from app.solvers.vrp import solve_vrp

mcp = FastMCP("mcp-solver-ortools")


@mcp.tool()
async def tool_solve_mcnf(nodes: list[str], arcs: list[dict], commodities: list[dict]) -> dict:
    """Min-cost network flow via OR-Tools GLOP."""
    return withhold_if_costly("mcnf_solve", solve_mcnf(nodes, arcs, commodities))


@mcp.tool()
async def tool_solve_jsp(jobs: list[dict], time_limit_sec: float = 30.0) -> dict:
    """Job-shop scheduling via CP-SAT."""
    return solve_jsp(jobs, time_limit_sec)


@mcp.tool()
async def tool_solve_vrp(
    depot: int, locations: list[dict], vehicle_capacity: int, num_vehicles: int
) -> dict:
    """Capacitated VRP via OR-Tools Routing."""
    return solve_vrp(depot, locations, vehicle_capacity, num_vehicles)


@mcp.tool()
async def tool_solve_disruption(
    affected_components: list[str], alt_suppliers: list[dict], demands: list[dict]
) -> dict:
    """Supply disruption re-allocation via CP-SAT MIP."""
    result = solve_disruption(affected_components, alt_suppliers, demands)
    return withhold_if_costly("disruption_resource", result)


if __name__ == "__main__":
    # Run standalone over stdio so external MCP clients (Claude Code,
    # inspector, other agents) can use these tools:  python -m app.mcp.server_ortools
    mcp.run()
