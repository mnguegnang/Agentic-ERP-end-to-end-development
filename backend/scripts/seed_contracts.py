"""Generate synthetic contracts, chunk, embed (BGE), and store in pgvector.

Blueprint §2.1.3 | Stage 2.

Deviation from blueprint: contracts are stored as .txt files instead of .pdf
(fpdf2/reportlab not in project requirements). Embedding pipeline is identical.

Run after seed_adventureworks.py. Requires BGE-large-en-v1.5 (~1.3 GB download
on first run). Running it again embeds only contracts whose text or label changed
and replaces their passages.

Usage:
    python -m backend.scripts.seed_contracts
    python -m backend.scripts.seed_contracts --contextualize   # P7a, see below

--contextualize adds an LLM-written retrieval context to every chunk that has
none and re-embeds it (contextual retrieval). It SPENDS 1 LLM call per chunk
and works on an already-seeded database. Measure CRAG Recall@5 before and
after (tests/integration/test_crag_recall.py): keep it only if recall improves.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import asyncpg
import numpy as np
from app.config import get_settings
from app.db.contract_corpus import CORPUS, SupplyTerms
from app.db.contract_text import FM_VARIANTS, render, supply_agreement
from app.rag.chunker import split_contract
from app.rag.contract_context import indexed_text
from app.rag.embedder import _MODEL_NAME as EMBEDDING_MODEL
from app.rag.embedder import embed_batch
from pgvector.asyncpg import register_vector

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).parents[2]
_CONTRACTS_DIR = _REPO_ROOT / "data" / "contracts"
#: Embeddings of the unchanged corpus: computing them took 65 minutes on a busy laptop CPU.
_VECTOR_CACHE = _CONTRACTS_DIR / "embeddings.npz"

_FM_VARIANTS = FM_VARIANTS


def _generate_contract_text(
    contract_id: int,
    supplier_name: str,
    effective_date: str,
    expiry_date: str,
    account_number: str,
) -> str:
    """A supply agreement with the common terms; ``contract_id`` picks the force majeure clause."""
    return supply_agreement(
        number=f"SA-{contract_id:03d}",
        supplier_name=supplier_name,
        account_number=account_number,
        effective_date=effective_date,
        expiry_date=expiry_date,
        subject="components",
        terms=SupplyTerms(fm_variant=(contract_id - 1) % 5),
        manual_version=contract_id,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main(contextualize: bool = False) -> None:
    """Generate contract texts, chunk, embed (BGE), and insert into pgvector."""
    settings = get_settings()
    dsn = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")

    logger.info("Connecting to PostgreSQL…")
    conn: asyncpg.Connection = await asyncpg.connect(dsn)
    await register_vector(conn)

    try:
        await _seed(conn)
        if contextualize:
            from app.agents.llm_fallback import with_quota_fallback
            from app.agents.orchestrator import _make_llm
            from app.rag.contextualizer import contextualize_existing
            from app.rag.retriever import invalidate_bm25_cache

            llm = with_quota_fallback(_make_llm(max_tokens=200), max_tokens=200)
            n = await contextualize_existing(conn, llm, embed_batch)
            invalidate_bm25_cache()
            logger.info("✅ Contextual retrieval: %d chunks contextualized and re-embedded.", n)
    finally:
        await conn.close()


_CONTRACT_ROWS = """
SELECT c.contract_id, c.contract_number, c.contract_type, c.subject, c.supplier_id,
       c.effective_date, c.expiry_date, p.contract_number AS parent_number,
       v.name AS supplier_name, v.account_number
FROM supply_chain.contracts c
JOIN purchasing.vendor v ON v.business_entity_id = c.supplier_id
LEFT JOIN supply_chain.contracts p ON p.contract_id = c.parent_contract_id
WHERE c.contract_number IS NOT NULL
ORDER BY c.contract_id
"""


def load_vector_cache(path: Path = _VECTOR_CACHE) -> dict[str, np.ndarray]:
    """Stored embeddings by hash of the embedded text; empty when made with another model."""
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        if str(data["model"]) != EMBEDDING_MODEL:
            return {}
        return dict(zip(data["sha"].tolist(), data["vectors"]))


def save_vector_cache(vectors: Mapping[str, np.ndarray], path: Path = _VECTOR_CACHE) -> None:
    np.savez_compressed(
        path,
        model=EMBEDDING_MODEL,
        sha=np.array(list(vectors)),
        vectors=np.array(list(vectors.values()), dtype=np.float32),
    )


def _vectors_for(rows: list[dict[str, Any]], cache: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Embeddings of the passages; only texts that are not in the cache are computed."""
    new = [r for r in rows if r["sha"] not in cache]
    if new:
        computed = embed_batch([r["embedded"] for r in new])
        cache.update({r["sha"]: np.array(v, np.float32) for r, v in zip(new, computed)})
    return [cache[r["sha"]] for r in rows]


def passage_rows(contract: Mapping[str, Any], text: str) -> list[dict[str, Any]]:
    """The passages of one contract, with the text that is embedded and its hash."""
    rows = []
    for passage in split_contract(text):
        row = {
            **contract,
            "section": passage.section,
            "section_title": passage.title,
            "chunk_text": passage.text,
        }
        row["embedded"] = indexed_text(row)
        row["sha"] = hashlib.sha256(row["embedded"].encode()).hexdigest()
        rows.append(row)
    return rows


async def _seed(conn: asyncpg.Connection) -> None:
    """Write the contract texts and (re)embed every contract whose passages changed."""
    try:
        contracts = {r["contract_number"]: dict(r) for r in await conn.fetch(_CONTRACT_ROWS)}
    except asyncpg.exceptions.UndefinedColumnError:
        contracts = {}  # a database from before contract numbers existed
    if missing := [c.number for c in CORPUS if c.number not in contracts]:
        raise RuntimeError(
            f"{len(missing)} contracts are not in the database. Run seed_adventureworks.py first."
        )

    _CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)
    changed: list[tuple[int, list[dict[str, Any]]]] = []
    for spec in CORPUS:
        contract = contracts[spec.number]
        text = render(spec, contract["supplier_name"], contract["account_number"])
        (_CONTRACTS_DIR / spec.file_name).write_text(text, encoding="utf-8")
        rows = passage_rows(contract, text)
        stored = await conn.fetch(
            "SELECT embedded_sha256 FROM supply_chain.contract_embeddings "
            "WHERE contract_id = $1 ORDER BY chunk_index",
            contract["contract_id"],
        )
        if [r["embedded_sha256"] for r in stored] != [r["sha"] for r in rows]:
            changed.append((contract["contract_id"], rows))

    if not changed:
        logger.info("All %d contracts are up to date. Nothing to do.", len(CORPUS))
        return
    cache = load_vector_cache(_CONTRACTS_DIR / _VECTOR_CACHE.name)
    known = len(cache)
    logger.info(
        "Writing %d passages of %d contracts; %d of them must be embedded first (slow on a CPU).",
        sum(len(rows) for _, rows in changed),
        len(changed),
        sum(r["sha"] not in cache for _, rows in changed for r in rows),
    )
    for done, (contract_id, rows) in enumerate(changed, start=1):
        vectors = _vectors_for(rows, cache)
        async with conn.transaction():  # a contract is replaced completely or not at all
            await conn.execute(
                "DELETE FROM supply_chain.contract_embeddings WHERE contract_id = $1", contract_id
            )
            first: uuid.UUID | None = None
            for index, (row, vector) in enumerate(zip(rows, vectors)):
                chunk_id = uuid.uuid4()
                first = first or chunk_id
                await conn.execute(
                    """
                    INSERT INTO supply_chain.contract_embeddings
                        (id, contract_id, chunk_index, chunk_text, embedding,
                         section, section_title, embedded_sha256)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    """,
                    chunk_id,
                    contract_id,
                    index,
                    row["chunk_text"],
                    vector,
                    row["section"],
                    row["section_title"],
                    row["sha"],
                )
            await conn.execute(
                "UPDATE supply_chain.contracts SET embedding_id = $1 WHERE contract_id = $2",
                first,
                contract_id,
            )
        if done % 10 == 0 or done == len(changed):
            logger.info("%d of %d contracts written.", done, len(changed))
    if len(cache) > known:
        used = (
            {r["sha"] for _, rows in changed for r in rows}
            if len(changed) == len(CORPUS)
            else cache
        )
        save_vector_cache({k: cache[k] for k in used}, _CONTRACTS_DIR / _VECTOR_CACHE.name)
    logger.info("✅ Contracts seeded: %d documents.", len(CORPUS))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s — %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contextualize",
        action="store_true",
        help="add LLM retrieval context to every chunk (1 LLM call per chunk)",
    )
    asyncio.run(main(contextualize=parser.parse_args().contextualize))
