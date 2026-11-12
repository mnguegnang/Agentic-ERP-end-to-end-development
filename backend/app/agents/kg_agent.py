"""KG Agent — Think-on-Graph Neo4j reasoning (Blueprint §4.5).

Three-step pipeline with one self-correction retry:
  1. Entity extraction  — LLM structured output → seed entities + types.
  2. Relation selection — LLM structured output → ordered relation path.
  3. KG traversal       — whitelisted Cypher via kg/client.execute_read().
  4. Path evaluation    — if subgraph empty, retry with PROVIDES fallback.
"""

from __future__ import annotations

import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.agents.graph_state import AgentState
from app.agents.llm_fallback import with_quota_fallback
from app.api.schemas import EntityExtractionResult, RelationSelectionResult
from app.config import get_settings
from app.kg.client import execute_read
from app.kg.queries import QUERIES
from app.kg.schema import (
    ENTITY_INDEX,
    MAX_TRAVERSAL_DEPTH,
    active_relation_types,
    escape_lucene,
    relation_menu,
)

logger = logging.getLogger(__name__)

_ENTITY_SYSTEM = """\
You are an entity extractor for a supply-chain knowledge graph.
Given a natural-language query, identify all named entities that correspond to
graph nodes (suppliers, components, products, warehouses, distribution centres).
Return entity names as they appear in the query and classify each type."""

_RELATION_SYSTEM = """\
You are a relation selector for a supply-chain knowledge graph.
Given a query and a list of seed entities, select an ordered list of up to 4
relation types to traverse (outgoing direction). Choose only from:
{menu}
Return the list that most directly answers the query."""


def relation_system_prompt() -> str:
    """Relation prompt listing only relations that exist (app.kg.schema)."""
    return _RELATION_SYSTEM.format(menu=relation_menu())


def _make_llm() -> ChatOpenAI:
    s = get_settings()
    return ChatOpenAI(
        model=s.llm_model,
        base_url=s.llm_base_url,
        api_key=s.github_token,  # type: ignore[arg-type]
        temperature=0.0,
        max_tokens=512,  # type: ignore[call-arg]
        **s.llm_request_kwargs,
    )


async def _extract_entities(query: str) -> EntityExtractionResult:
    """Step 1 — extract named entities from the user query."""
    try:
        llm = _make_llm()
        structured = with_quota_fallback(
            llm.with_structured_output(EntityExtractionResult),
            max_tokens=512,
            structured_schema=EntityExtractionResult,
        )
        result: EntityExtractionResult = await structured.ainvoke(  # type: ignore[assignment]
            [
                SystemMessage(_ENTITY_SYSTEM),
                HumanMessage(f"Query: {query}"),
            ]
        )
        if result.entities:
            return result
        # LLM returned empty — fall through to heuristic
        raise ValueError("LLM returned no entities")
    except Exception as exc:
        logger.warning("KG entity extraction failed (%s); using heuristic fallback", exc)
        return _heuristic_extract(query)


def _heuristic_extract(query: str) -> EntityExtractionResult:
    """Regex/keyword entity extraction when the LLM is unavailable.

    Matches capitalized proper-noun sequences (2+ tokens starting with a
    capital letter) that are likely company, product, or component names.
    Stops before common stop-words used in queries.
    """
    # Remove common stop-word phrases before extraction
    cleaned = re.sub(
        r"\b(show|me|the|for|of|in|all|relationships?|connections?|network|"
        r"supply chain|subgraph|graph|traverse|visuali[sz]e?|and|or|with|"
        r"across|from|to|about|using|how|what|who|where|why|when)\b",
        " ",
        query,
        flags=re.IGNORECASE,
    )
    # Match capitalized proper-noun sequences (1–5 words)
    pattern = r"(?:[A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+){0,4})"
    matches = re.findall(pattern, cleaned)
    # Deduplicate while preserving order; drop very short generic tokens
    seen: set[str] = set()
    entities: list[str] = []
    for m in matches:
        m = m.strip()
        if len(m) >= 3 and m not in seen:
            seen.add(m)
            entities.append(m)
    logger.info("Heuristic entity extraction from %r → %s", query, entities)
    return EntityExtractionResult(entities=entities, entity_types=["Supplier"] * len(entities))


def _heuristic_relations(query: str) -> RelationSelectionResult:
    """Keyword-based relation selection used when LLM is unavailable."""
    q = query.lower()
    # Only relations the graph actually has (app.kg.schema). The graph has no
    # ALTERNATIVE_FOR edge: alternatives are other suppliers PROVIDING the
    # same component, so start from what the seed provides.
    if any(kw in q for kw in ("alternative", "backup", "substitute")):
        path = ["PROVIDES", "USED_IN"]
    elif any(kw in q for kw in ("contract", "clause", "agreement")):
        path = ["BOUND_BY"]
    elif any(kw in q for kw in ("work center", "workcenter", "process", "machine")):
        path = ["PROCESSED_AT"]
    elif any(kw in q for kw in ("disruption", "disrupt", "affect", "impact")):
        path = ["PROVIDES", "USED_IN", "SHIPS_TO"]
    elif any(kw in q for kw in ("warehouse", "storage", "stored", "distribution")):
        path = ["SHIPS_TO"]
    elif any(kw in q for kw in ("ship", "deliver", "route")):
        path = ["SHIPS_TO"]
    elif any(kw in q for kw in ("component", "part", "material")):
        path = ["PROVIDES", "USED_IN"]
    else:
        # Default: full supply chain traversal
        path = ["SUPPLIED_BY", "PROVIDES", "USED_IN"]
    allowed = active_relation_types()
    path = [r for r in path if r in allowed] or sorted(allowed)[:1]
    return RelationSelectionResult(relation_path=path, reasoning="heuristic")


async def _select_relations(query: str, entities: list[str]) -> RelationSelectionResult:
    """Step 2 — choose relation path for KG traversal."""
    try:
        llm = _make_llm()
        structured = with_quota_fallback(
            llm.with_structured_output(RelationSelectionResult),
            max_tokens=512,
            structured_schema=RelationSelectionResult,
        )
        result: RelationSelectionResult = await structured.ainvoke(  # type: ignore[assignment]
            [
                SystemMessage(relation_system_prompt()),
                HumanMessage(f"Query: {query}\nEntities: {', '.join(entities)}"),
            ]
        )
        # Enforce whitelist: drop relation types the graph does not have
        allowed = active_relation_types()
        safe_path = [r for r in result.relation_path if r in allowed]
        if safe_path:
            return RelationSelectionResult(
                relation_path=safe_path,
                reasoning=result.reasoning,
            )
        raise ValueError("LLM returned no valid relations")
    except Exception as exc:
        logger.warning("KG relation selection failed (%s); using heuristic fallback", exc)
        return _heuristic_relations(query)


async def resolve_entity(name: str, limit: int = 5) -> list[dict]:
    """Ranked node candidates for ``name`` (exact match first, then score).

    Uses the ``entity_names`` full-text index; falls back to a deterministic
    substring match when the index is missing.
    """
    lucene = escape_lucene(name.strip())
    if not lucene:
        return []
    rows = await execute_read(
        QUERIES["resolve_entity"], index=ENTITY_INDEX, lucene=lucene, term=name, limit=limit
    )
    if rows:
        return rows
    return await execute_read(QUERIES["resolve_entity_fallback"], term=name, limit=limit)


async def _traverse(
    seed_element_id: str,
    relation_path: list[str],
    limit: int = 50,
    max_depth: int = MAX_TRAVERSAL_DEPTH,
) -> list[dict]:
    """Step 3 — execute whitelisted traversal Cypher from a resolved node."""
    return await execute_read(
        QUERIES["traverse_supply_network"],
        seed_element_id=seed_element_id,
        allowed_relations=relation_path,
        max_depth=max_depth,
        limit=limit,
    )


async def kg_agent_node(state: AgentState) -> AgentState:
    """Think-on-Graph: entity extract → relation select → traverse → self-correct."""
    _msgs = state.get("messages") or []
    _last = _msgs[-1] if _msgs else None
    query: str = (
        (
            _last.content
            if hasattr(_last, "content")  # LangChain message object
            else (_last.get("content", "") if isinstance(_last, dict) else "")
        )
        if _last
        else ""
    )

    # Step 1: entity extraction
    extraction = await _extract_entities(query)
    entities = extraction.entities

    if not entities:
        # No entities found — use first supplier as default seed for generic traversal queries
        logger.info("KG agent: no entities found; defaulting to TQ-Electronics seed")
        entities = ["TQ-Electronics GmbH"]

    # Step 2: relation selection
    relation_result = await _select_relations(query, entities)
    relation_path = relation_result.relation_path

    # Step 3: resolve each entity to ranked graph nodes, traverse from the best
    default_path = [
        r for r in ("PROVIDES", "SUPPLIED_BY", "USED_IN") if r in active_relation_types()
    ]
    seed_id = entities[0]
    candidates: list[dict] = []
    rows: list[dict] = []
    for entity in entities:
        candidates = await resolve_entity(entity)
        if not candidates:
            continue
        seed = candidates[0]
        seed_id = str(seed.get("name") or entity)
        rows = await _traverse(str(seed["element_id"]), relation_path)
        # Step 4: self-correction — empty path, retry with the default chain
        if not rows and default_path and default_path != relation_path:
            logger.info(
                "KG traversal returned 0 rows for seed=%r path=%r; retrying with %s",
                seed_id,
                relation_path,
                default_path,
            )
            rows = await _traverse(str(seed["element_id"]), default_path)
        if rows:
            break

    # Convert flat rows to vis-network compatible nodes/edges
    nodes_seen: dict[str, dict] = {}
    edges: list[dict] = []
    label_color = {
        "Supplier": "#1e3a5f",
        "Component": "#1a3a20",
        "Product": "#3a1a2f",
        "Warehouse": "#3a2a10",
        "Contract": "#2a1a3a",
    }
    for row in rows:
        from_name = str(row.get("from_name", "?"))
        to_name = str(row.get("to_name", "?"))
        from_label = row.get("from_label", "Node")
        to_label = row.get("to_label", "Node")
        rel_type = row.get("rel_type", "REL")

        if from_name not in nodes_seen:
            nodes_seen[from_name] = {
                "id": from_name,
                "label": from_name,
                "group": from_label,
                "title": f"{from_label}: {from_name}",
                "color": {
                    "background": label_color.get(from_label, "#1e293b"),
                    "border": "#3b82f6",
                },
            }
        if to_name not in nodes_seen:
            nodes_seen[to_name] = {
                "id": to_name,
                "label": to_name,
                "group": to_label,
                "title": f"{to_label}: {to_name}",
                "color": {
                    "background": label_color.get(to_label, "#1e293b"),
                    "border": "#3b82f6",
                },
            }
        edges.append(
            {
                "from": from_name,
                "to": to_name,
                "label": rel_type,
                "arrows": "to",
            }
        )

    subgraph: dict = {
        "nodes": list(nodes_seen.values()),
        "edges": edges,
        "paths": rows,
        "seed_entity": seed_id,
        # Other ranked matches, so an ambiguous name ("Electronics") is visible.
        "seed_candidates": [
            {k: c.get(k) for k in ("name", "label", "score")} for c in candidates[:5]
        ],
        "relation_path": relation_path,
    }

    return {
        **state,
        "kg_entities": entities,
        "kg_relation_path": relation_path,
        "kg_subgraph": subgraph,
    }
