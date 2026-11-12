"""KG relation whitelist, entity resolution and traversal depth (review 2026-11-12, items 1-2)."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from app.kg import schema
from app.kg.queries import QUERIES, SCHEMA_STATEMENTS

_SEED = Path(__file__).resolve().parents[2] / "scripts" / "seed_neo4j.py"


def _seeded_relation_types() -> set[str]:
    text = _SEED.read_text()
    return set(re.findall(r"-\[(?:\w+)?:([A-Z_]+)", text))


@pytest.fixture(autouse=True)
def _reset_active() -> None:
    schema.set_active_relation_types(schema.RELATION_TYPES)


# ── item 1: one schema module, matching what the seed creates ──────────────


def test_schema_matches_the_relations_the_seed_creates() -> None:
    assert _seeded_relation_types() == set(schema.RELATION_TYPES)
    assert "PROCESSED_AT" in schema.RELATION_TYPES
    assert not {"STORED_AT", "ALTERNATIVE_FOR", "MANAGED_BY", "DISRUPTS"} & schema.RELATION_TYPES


def test_agent_and_mcp_server_use_the_shared_whitelist() -> None:
    from app.agents import kg_agent
    from app.mcp import server_kg

    assert not hasattr(kg_agent, "_ALLOWED_RELATIONS")
    assert not hasattr(server_kg, "_ALLOWED_RELATIONS")
    prompt = kg_agent.relation_system_prompt()
    for rel in schema.RELATION_TYPES:
        assert rel in prompt
    for ghost in ("STORED_AT", "ALTERNATIVE_FOR", "MANAGED_BY", "DISRUPTS"):
        assert ghost not in prompt


@pytest.mark.parametrize(
    "query",
    [
        "Find alternative suppliers for TQ-Electronics",
        "Which warehouse stores this part?",
        "What does a disruption at Sun Components affect?",
        "Which work center processes component 5?",
        "Show the network",
    ],
)
def test_heuristic_paths_only_use_existing_relations(query: str) -> None:
    from app.agents.kg_agent import _heuristic_relations

    path = _heuristic_relations(query).relation_path
    assert path and set(path) <= schema.RELATION_TYPES


def test_live_types_narrow_but_never_widen_the_whitelist() -> None:
    active = schema.set_active_relation_types(["PROVIDES", "USED_IN", "EVIL_REL"])
    assert active == frozenset({"PROVIDES", "USED_IN"})
    # An unseeded database must not empty the whitelist.
    assert schema.set_active_relation_types([]) == schema.RELATION_TYPES


@pytest.mark.asyncio
async def test_sync_with_database_reads_db_relationship_types() -> None:
    rows = [{"relationshipType": "PROVIDES"}, {"relationshipType": "SHIPS_TO"}]
    mock = AsyncMock(return_value=rows)
    with patch("app.kg.schema.execute_read", new=mock):
        active = await schema.sync_with_database()
    assert active == frozenset({"PROVIDES", "SHIPS_TO"})
    assert "db.relationshipTypes()" in mock.call_args.args[0]


@pytest.mark.asyncio
async def test_llm_relation_outside_live_set_is_dropped() -> None:
    from app.agents import kg_agent
    from app.api.schemas import RelationSelectionResult

    schema.set_active_relation_types(["PROVIDES"])
    structured = AsyncMock()
    structured.ainvoke = AsyncMock(
        return_value=RelationSelectionResult(
            relation_path=["ALTERNATIVE_FOR", "SUPPLIED_BY"], reasoning="x"
        )
    )
    with (
        patch("app.agents.kg_agent._make_llm"),
        patch("app.agents.kg_agent.with_quota_fallback", return_value=structured),
    ):
        result = await kg_agent._select_relations("alternatives?", ["X"])
    assert set(result.relation_path) <= {"PROVIDES"}


# ── item 2: ranked entity resolution, validated depth ──────────────────────


def test_traversal_query_binds_seed_by_element_id_and_depth_by_parameter() -> None:
    cypher = QUERIES["traverse_supply_network"]
    assert "CONTAINS" not in cypher
    assert "LIMIT 1" not in cypher
    assert "elementId(s) = $seed_element_id" in cypher
    assert "$max_depth" in cypher


def test_entity_resolution_uses_a_ranked_fulltext_index() -> None:
    cypher = QUERIES["resolve_entity"]
    assert "db.index.fulltext.queryNodes" in cypher
    assert "ORDER BY" in cypher and "score DESC" in cypher
    assert "CREATE FULLTEXT INDEX" in SCHEMA_STATEMENTS["entity_index"]
    assert schema.ENTITY_INDEX in SCHEMA_STATEMENTS["entity_index"]


def test_fallback_resolution_is_deterministic() -> None:
    cypher = QUERIES["resolve_entity_fallback"]
    assert "ORDER BY" in cypher


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("TQ-Electronics GmbH", r"TQ\-Electronics GmbH"),
        ('a "b" (c) [d]: e*', r"a \"b\" \(c\) \[d\]\: e\*"),
        ("x && y || !z", r"x \&\& y \|\| \!z"),
    ],
)
def test_lucene_query_is_escaped(raw: str, expected: str) -> None:
    assert schema.escape_lucene(raw) == expected


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_valid_depths(depth: int) -> None:
    assert schema.validate_depth(depth) == depth


@pytest.mark.parametrize("depth", [0, -1, 5, 100, "3", 2.5, True])
def test_invalid_depths_are_rejected(depth: object) -> None:
    with pytest.raises(ValueError):
        schema.validate_depth(depth)


@pytest.mark.asyncio
async def test_resolver_prefers_ranked_fulltext_candidates() -> None:
    from app.agents.kg_agent import resolve_entity

    ranked = [
        {"element_id": "4:a:1", "name": "Electronics Hub", "label": "Supplier", "score": 2.1},
        {"element_id": "4:a:2", "name": "TQ-Electronics GmbH", "label": "Supplier", "score": 1.3},
    ]
    mock = AsyncMock(return_value=ranked)
    with patch("app.agents.kg_agent.execute_read", new=mock):
        candidates = await resolve_entity("Electronics")
    assert [c["element_id"] for c in candidates] == ["4:a:1", "4:a:2"]
    assert mock.call_args.args[0] == QUERIES["resolve_entity"]
    assert mock.call_args.kwargs["term"] == "Electronics"


@pytest.mark.asyncio
async def test_resolver_falls_back_when_index_is_missing() -> None:
    from app.agents.kg_agent import resolve_entity

    fallback = [{"element_id": "4:a:9", "name": "Sun Components", "label": "Supplier"}]
    mock = AsyncMock(side_effect=[[], fallback])
    with patch("app.agents.kg_agent.execute_read", new=mock):
        candidates = await resolve_entity("Sun")
    assert candidates == fallback
    assert mock.call_args_list[1].args[0] == QUERIES["resolve_entity_fallback"]


@pytest.mark.asyncio
async def test_mcp_traversal_passes_validated_depth() -> None:
    from app.mcp import server_kg

    resolved = [{"element_id": "4:a:1", "name": "S", "label": "Supplier", "score": 1.0}]
    mock = AsyncMock(side_effect=[resolved, [{"from_name": "S"}]])
    with patch("app.mcp.server_kg.execute_read", new=mock):
        out = await server_kg.traverse_supply_network("S", ["PROVIDES", "DROP"], max_depth=2)
    traverse_call = mock.call_args_list[-1]
    assert traverse_call.kwargs["max_depth"] == 2
    assert traverse_call.kwargs["allowed_relations"] == ["PROVIDES"]
    assert traverse_call.kwargs["seed_element_id"] == "4:a:1"
    assert out["paths"] == [{"from_name": "S"}]


@pytest.mark.asyncio
async def test_mcp_traversal_rejects_out_of_range_depth() -> None:
    from app.mcp import server_kg

    mock = AsyncMock()
    with patch("app.mcp.server_kg.execute_read", new=mock):
        out = await server_kg.traverse_supply_network("S", ["PROVIDES"], max_depth=50)
    assert "error" in out
    mock.assert_not_called()


def test_no_cypher_parameter_shadows_session_run_arguments() -> None:
    """Found live: ``AsyncSession.run(query, **params)`` already takes ``query``,
    so a ``$query`` parameter made every call fail with a TypeError."""
    import inspect

    from neo4j import AsyncSession

    reserved = set(inspect.signature(AsyncSession.run).parameters) - {"self", "kwargs"}
    for name, cypher in QUERIES.items():
        used = set(re.findall(r"\$(\w+)", cypher))
        assert not used & reserved, f"QUERIES[{name!r}] uses reserved {used & reserved}"
