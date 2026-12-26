"""MCP server: mcp-solver-cvxpy (Blueprint §4.3.2).

Exposes solve_robust_minmax, solve_meio_gsm. A plan above the approval
threshold is withheld: an MCP client has no manager to ask.
Stage 4 implementation.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from app.agents.approval import withhold_if_costly
from app.solvers.meio_gsm import solve_meio_gsm
from app.solvers.robust_minmax import solve_robust_minmax

mcp = FastMCP("mcp-solver-cvxpy")


@mcp.tool()
async def tool_solve_robust_minmax(suppliers: list[dict], demand: float, omega: float) -> dict:
    """Robust min-max supplier allocation via CVXPY SOCP."""
    return withhold_if_costly("robust_allocate", solve_robust_minmax(suppliers, demand, omega))


@mcp.tool()
async def tool_solve_meio_gsm(stages: list[dict], service_level: float) -> dict:
    """MEIO guaranteed service model, solved exactly by dynamic programming."""
    return withhold_if_costly("meio_optimize", solve_meio_gsm(stages, service_level))


if __name__ == "__main__":
    # Run standalone over stdio so external MCP clients (Claude Code,
    # inspector, other agents) can use these tools:  python -m app.mcp.server_cvxpy
    mcp.run()
