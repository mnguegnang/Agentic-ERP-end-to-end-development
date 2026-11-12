"""Single source of truth for the supply-chain graph schema (review 2026-11-12).

``RELATION_TYPES`` is the security whitelist: exactly the relationship types
``backend/scripts/seed_neo4j.py`` creates (a unit test parses the seed script
to keep the two in sync). At start-up ``sync_with_database`` narrows it to the
types actually present (``CALL db.relationshipTypes()``), so the LLM is never
offered a relation with no edges. The live set can only narrow the whitelist,
never widen it.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable

from app.kg.client import execute_read
from app.kg.queries import SCHEMA_STATEMENTS

logger = logging.getLogger(__name__)

#: (relation, what it means) — the order is the order shown to the LLM.
RELATIONS: tuple[tuple[str, str], ...] = (
    ("SUPPLIED_BY", "(:Supplier)-[:SUPPLIED_BY]->(:Supplier) lower tier supplied by upper tier"),
    ("PROVIDES", "(:Supplier)-[:PROVIDES]->(:Component) supplier delivers a component"),
    ("USED_IN", "(:Component)-[:USED_IN]->(:Product) component is part of a product"),
    ("PROCESSED_AT", "(:Component)-[:PROCESSED_AT]->(:WorkCenter) manufacturing step"),
    ("SHIPS_TO", "(:Product)-[:SHIPS_TO]->(:DistributionCenter) outbound logistics"),
    ("BOUND_BY", "(:Supplier)-[:BOUND_BY]->(:Contract) supplier contract"),
)
RELATION_TYPES: frozenset[str] = frozenset(name for name, _ in RELATIONS)

NODE_LABELS: tuple[str, ...] = (
    "Supplier",
    "Component",
    "Product",
    "WorkCenter",
    "DistributionCenter",
    "Contract",
)

#: Full-text index over node names used for entity resolution.
ENTITY_INDEX = "entity_names"

MAX_TRAVERSAL_DEPTH = 4

_active: frozenset[str] = RELATION_TYPES


def active_relation_types() -> frozenset[str]:
    return _active


def set_active_relation_types(live: Iterable[str]) -> frozenset[str]:
    """Narrow the whitelist to ``live`` types. Empty result keeps the full set
    (an unseeded database must not leave the agent with no relations)."""
    global _active
    narrowed = RELATION_TYPES & set(live)
    _active = frozenset(narrowed) if narrowed else RELATION_TYPES
    return _active


async def sync_with_database() -> frozenset[str]:
    """Read ``db.relationshipTypes()`` and narrow the whitelist to it."""
    rows = await execute_read(SCHEMA_STATEMENTS["relationship_types"])
    live = {str(r.get("relationshipType")) for r in rows}
    unknown = live - RELATION_TYPES
    if unknown:
        logger.warning("KG has relation types outside the schema whitelist: %s", sorted(unknown))
    active = set_active_relation_types(live)
    logger.info("KG relation whitelist: %s", sorted(active))
    return active


def relation_menu(types: Iterable[str] | None = None) -> str:
    allowed = set(types if types is not None else _active)
    return "\n".join(f"  {name}: {desc}" for name, desc in RELATIONS if name in allowed)


def validate_depth(depth: object) -> int:
    """Return ``depth`` if it is an int in 1..MAX_TRAVERSAL_DEPTH, else raise."""
    if isinstance(depth, bool) or not isinstance(depth, int):
        raise ValueError(f"max_depth must be an integer, got {type(depth).__name__}")
    if not 1 <= depth <= MAX_TRAVERSAL_DEPTH:
        raise ValueError(f"max_depth must be between 1 and {MAX_TRAVERSAL_DEPTH}, got {depth}")
    return depth


_LUCENE_SPECIAL = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')


def escape_lucene(text: str) -> str:
    """Escape Lucene query syntax so a user string is searched literally."""
    return _LUCENE_SPECIAL.sub(lambda m: "".join("\\" + ch for ch in m.group(0)), text)
