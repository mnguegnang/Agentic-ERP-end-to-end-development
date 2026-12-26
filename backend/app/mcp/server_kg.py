"""MCP server: mcp-knowledge-graph (Blueprint §4.3.4).

Exposes traverse_supply_network, find_affected_products, get_supplier_alternatives.
All queries use whitelisted Cypher from kg/queries.py — no raw LLM Cypher executed.
"""

from __future__ import annotations

import logging

from mcp.server.fastmcp import FastMCP

from app.agents.kg_agent import best_match
from app.kg.client import execute_read
from app.kg.queries import QUERIES
from app.kg.schema import (
    ENTITY_INDEX,
    MAX_TRAVERSAL_DEPTH,
    active_relation_types,
    escape_lucene,
    validate_depth,
)

logger = logging.getLogger(__name__)

mcp = FastMCP("mcp-knowledge-graph")


@mcp.tool()
async def traverse_supply_network(
    seed_entity: str,
    relation_path: list[str],
    max_depth: int = MAX_TRAVERSAL_DEPTH,
) -> dict:
    """Traverse the Neo4j supply-chain KG from a seed entity.

    ``max_depth`` must be an integer in 1..4. ``relation_path`` is filtered to
    the relation types the graph has (app.kg.schema).
    """
    try:
        depth = validate_depth(max_depth)
    except ValueError as exc:
        return {"error": str(exc), "nodes": [], "edges": [], "paths": []}
    allowed = active_relation_types()
    safe_path = [r for r in relation_path if r in allowed] or ["PROVIDES"]
    candidates = await execute_read(
        QUERIES["resolve_entity"],
        index=ENTITY_INDEX,
        lucene=escape_lucene(seed_entity.strip()),
        term=seed_entity,
        limit=5,
    ) or await execute_read(QUERIES["resolve_entity_fallback"], term=seed_entity, limit=5)
    seed = best_match(seed_entity, candidates)
    if seed is None:
        return {
            "error": f"no node matches {seed_entity!r}",
            "seed_candidates": candidates,
            "nodes": [],
            "edges": [],
            "paths": [],
        }
    rows = await execute_read(
        QUERIES["traverse_supply_network"],
        seed_element_id=seed["element_id"],
        max_depth=depth,
        allowed_relations=safe_path,
        limit=50,
    )
    return {
        "seed": seed,
        "seed_candidates": candidates,
        "nodes": [],
        "edges": [],
        "paths": rows,
    }


@mcp.tool()
async def find_affected_products(supplier_id: int) -> dict:
    """Return products and components affected by a supplier disruption."""
    rows = await execute_read(
        QUERIES["find_affected_products"],
        supplier_id=supplier_id,
    )
    return {"results": rows, "affected_count": len(rows)}


@mcp.tool()
async def get_supplier_alternatives(component_id: int) -> dict:
    """Return alternative suppliers for a component, ordered by cost ASC."""
    rows = await execute_read(
        QUERIES["get_supplier_alternatives"],
        component_id=component_id,
    )
    return {"alternatives": rows}


if __name__ == "__main__":
    # Run standalone over stdio so external MCP clients (Claude Code,
    # inspector, other agents) can use these tools:  python -m app.mcp.server_kg
    mcp.run()
