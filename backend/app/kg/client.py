"""Neo4j async client (Blueprint §4.3.4).

Provides a lazily-initialised singleton driver and a safe read helper
that only executes whitelisted Cypher from kg/queries.py.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar

from neo4j import AsyncDriver, AsyncGraphDatabase

from app.config import get_settings

logger = logging.getLogger(__name__)

_driver: AsyncDriver | None = None

#: Whether this request's latest read failed, as opposed to finding nothing.
_READ_FAILED: ContextVar[bool] = ContextVar("kg_read_failed", default=False)


def last_read_failed() -> bool:
    """True when the latest ``execute_read`` of this task got no answer from Neo4j."""
    return _READ_FAILED.get()


async def get_driver() -> AsyncDriver:
    global _driver
    if _driver is None:
        s = get_settings()
        # Short, explicit waits: the driver defaults (30 s connect, 60 s pool
        # acquisition) turned a dead network into minutes per chat request.
        _driver = AsyncGraphDatabase.driver(
            s.neo4j_uri,
            auth=("neo4j", s.neo4j_password),
            connection_timeout=s.neo4j_connection_timeout_s,
            connection_acquisition_timeout=s.neo4j_acquisition_timeout_s,
        )
    return _driver


async def close_driver() -> None:
    global _driver
    if _driver:
        await _driver.close()
        _driver = None


async def execute_read(cypher: str, **params: object) -> list[dict]:
    """Execute a read-only Cypher query and return rows as plain dicts.

    Only whitelisted Cypher strings from kg/queries.py should be passed here.
    The helper does NOT accept raw LLM-generated Cypher — callers must look up
    the query template from ``app.kg.queries.QUERIES`` before calling this.

    Parameters
    ----------
    cypher:
        Parameterised Cypher string (from the whitelist).
    **params:
        Named parameters bound to the Cypher placeholders.

    Returns
    -------
    list[dict]
        Rows from ``result.data()``.  Empty list on failure; ``last_read_failed()``
        tells a failure from an empty result.
    """
    try:
        driver = await get_driver()
        async with driver.session() as session:
            result = await session.run(cypher, **params)  # type: ignore[arg-type]
            rows = await result.data()
        _READ_FAILED.set(False)
        return rows
    except Exception as exc:
        logger.warning("execute_read failed: %s", exc)
        _READ_FAILED.set(True)
        return []


async def execute_schema(statement: str) -> bool:
    """Run one fixed schema statement from ``kg.queries.SCHEMA_STATEMENTS``.

    Returns False (and logs) on failure; never raises.
    """
    try:
        driver = await get_driver()
        async with driver.session() as session:
            result = await session.run(statement)  # type: ignore[arg-type]
            await result.consume()
        return True
    except Exception as exc:
        logger.warning("execute_schema failed: %s", exc)
        return False


async def init_kg_schema() -> None:
    """Start-up: ensure the entity full-text index, then narrow the relation
    whitelist to ``db.relationshipTypes()``. Never raises."""
    from app.kg import schema
    from app.kg.queries import SCHEMA_STATEMENTS

    await execute_schema(SCHEMA_STATEMENTS["entity_index"])
    await schema.sync_with_database()
