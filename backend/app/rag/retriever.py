"""Hybrid retrieval: pgvector dense + BM25 sparse + RRF fusion (Blueprint §4.4).

Pipeline:
    1. Embed query with the same BGE-large model used at index time.
    2. pgvector cosine search → top-K dense candidates.
    3. BM25Okapi sparse search over corpus loaded lazily from Postgres.
    4. Reciprocal Rank Fusion (k=60) to merge candidate lists.
    5. CrossEncoder re-rank to final top-K.
    6. Amendments that changed a retrieved section are added.
    7. LLM relevance evaluation of every passage (CRAG gate).

Steps 2-5 search only the contracts the question can be about
(``contract_context.search_groups``).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
from dataclasses import dataclass

import asyncpg
from pgvector.asyncpg import register_vector
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.config import get_settings
from app.observability.request_context import mark_degraded
from app.observability.spans import set_current_attribute, tool_span
from app.observability.spans import span as span_of
from app.rag.contract_context import (
    REGISTER_ID,
    add_amendments,
    asks_for_list,
    indexed_text,
    list_passages,
    named_suppliers,
    passage_label,
    search_groups,
    status_text,
    tokenize,
    without_names,
)
from app.rag.evaluator import (
    AMBIGUOUS,
    CORRECT,
    INCORRECT,
    evaluate_relevance,  # noqa: F401 — kept for callers/tests using the single-doc API
    evaluate_relevance_batch,
    rewrite_query,
)
from app.rag.reranker import _MODEL_NAME as _RERANKER_MODEL
from app.rag.reranker import rerank
from app.rag.topk import effective_top_k

logger = logging.getLogger(__name__)

# BGE-large-en-v1.5 (1024-dim) — same model used at indexing time (Blueprint §2.2)
_EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"
_embedder: SentenceTransformer | None = None

# ivfflat probe count for the pgvector search.  The contract index is built with
# lists=100; probing all of them makes the ANN search exhaustive (exact) and
# deterministic on this small corpus.  Raise the index's lists and lower this
# proportionally if the corpus grows large enough for approximate search to pay off.
_IVFFLAT_PROBES = 100

#: RRF smoothing constant (Cormack et al.), recorded on the crag.rrf span.
_RRF_K = 60


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(_EMBED_MODEL_NAME)
    return _embedder


def _doc_ids(docs: list[dict]) -> list[str]:
    return [str(d.get("id", d.get("chunk_id", "?"))) for d in docs]


def _ids_and_scores(docs: list[dict]) -> dict[str, list]:
    """Span payload for a search step: ids and scores, never chunk text."""
    return {"ids": _doc_ids(docs), "scores": [d.get("score") for d in docs]}


def _as_document(doc: dict) -> dict:
    chunk_id = doc.get("id", doc.get("chunk_id"))
    return {
        "page_content": doc.get("chunk_text", doc.get("content", "")),
        "metadata": {
            "doc_uri": f"contract:{doc.get('contract_id')}#chunk:{chunk_id}",
            "chunk_id": chunk_id,
        },
    }


@dataclass
class CRAGResult:
    documents: list[dict]
    evaluation: str  # "correct" | "ambiguous" | "incorrect"
    fallback: str | None = None


def reciprocal_rank_fusion(
    dense: list[dict],
    sparse: list[dict],
    k: int = 60,
) -> list[dict]:
    """Cormack et al. RRF with smoothing constant k=60 (Blueprint §2.3)."""
    scores: dict[str, float] = {}
    id_to_doc: dict[str, dict] = {}

    for rank, doc in enumerate(dense):
        doc_id = str(doc.get("id", rank))
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        id_to_doc[doc_id] = doc

    for rank, doc in enumerate(sparse):
        doc_id = str(doc.get("id", rank))
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        id_to_doc[doc_id] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [id_to_doc[doc_id] for doc_id, _ in ranked]


async def _pgvector_search(
    embedding: list[float],
    supplier_id: int | None,
    top_k: int,
    dsn: str,
    contract_ids: frozenset[int] | None = None,
) -> list[dict]:
    """Cosine similarity search via pgvector over supply_chain.contract_embeddings.

    ``supplier_id`` lives on supply_chain.contracts (not on the chunk rows), so
    supplier filtering joins through the contract_id foreign key.
    ``contract_ids`` restricts the search to these contracts.
    """
    try:
        # Strip asyncpg prefix if present (e.g. "postgresql+asyncpg://...")
        raw_dsn = dsn.replace("postgresql+asyncpg://", "postgresql://")
        conn = await asyncpg.connect(raw_dsn)
        await register_vector(conn)

        # The contract corpus is indexed with ivfflat(lists=100).  For a small
        # corpus that is far more lists than rows-per-list warrants, so the
        # default probes=1 samples a near-empty list and can return too few
        # (even zero) neighbours — especially once a JOIN reshapes the plan.
        # Probing every list makes the search exhaustive (i.e. exact) and
        # deterministic; on this corpus that is effectively free.
        await conn.execute(f"SET ivfflat.probes = {_IVFFLAT_PROBES}")

        rows = await conn.fetch(
            """
            SELECT ce.id::text AS id, ce.chunk_text, ce.contract_id, c.supplier_id,
                   1 - (ce.embedding <=> $1::vector) AS score
            FROM supply_chain.contract_embeddings ce
            JOIN supply_chain.contracts c ON ce.contract_id = c.contract_id
            WHERE ($2::int IS NULL OR c.supplier_id = $2)
              AND ($3::int[] IS NULL OR ce.contract_id = ANY($3))
            ORDER BY ce.embedding <=> $1::vector
            LIMIT $4
            """,
            embedding,
            supplier_id,
            None if contract_ids is None else sorted(contract_ids),
            top_k,
        )
        await conn.close()
        return [dict(r) for r in rows]
    except Exception as exc:
        logger.warning("pgvector search failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# BM25 corpus cache — the contract corpus changes on ingest, not per query, so
# rebuilding BM25Okapi (full-table SELECT + tokenise) on every request is pure
# waste.  Cache per supplier_id; the TTL bounds staleness after out-of-process
# re-ingest (seed scripts), and in-process ingestion can call
# invalidate_bm25_cache() for an immediate refresh.
# ---------------------------------------------------------------------------
_BM25_CACHE: dict[str, tuple[float, list[dict], BM25Okapi | None]] = {}
_BM25_CACHE_TTL_SECONDS = 600.0


def invalidate_bm25_cache() -> None:
    """Drop all cached BM25 corpora (call after (re)ingesting contracts)."""
    _BM25_CACHE.clear()


async def _load_bm25_corpus(
    supplier_id: int | None,
    dsn: str,
) -> tuple[list[dict], BM25Okapi | None]:
    """Return (meta_list, bm25_index) for the contract corpus, cached with TTL.

    On DB failure returns an empty corpus (and does not cache the failure).
    """
    cache_key = f"supplier:{supplier_id}"
    cached = _BM25_CACHE.get(cache_key)
    if cached is not None:
        built_at, meta, index = cached
        if time.monotonic() - built_at < _BM25_CACHE_TTL_SECONDS:
            return meta, index
        del _BM25_CACHE[cache_key]

    meta, index = await _build_bm25_corpus(supplier_id, dsn)
    if meta:
        _BM25_CACHE[cache_key] = (time.monotonic(), meta, index)
    return meta, index


_CORPUS_SQL = """
SELECT ce.id::text AS id, ce.chunk_text, ce.contract_id, ce.context_prefix, ce.section,
       ce.section_title, c.supplier_id, v.name AS supplier_name, c.contract_number,
       c.contract_type, c.subject, c.effective_date, c.expiry_date, c.terminated_on,
       p.contract_number AS parent_number
FROM supply_chain.contract_embeddings ce
JOIN supply_chain.contracts c ON ce.contract_id = c.contract_id
JOIN purchasing.vendor v ON v.business_entity_id = c.supplier_id
LEFT JOIN supply_chain.contracts p ON p.contract_id = c.parent_contract_id
{where}
ORDER BY ce.contract_id, ce.chunk_index
"""
_LEGACY_CORPUS_SQL = """
SELECT ce.id::text AS id, ce.chunk_text, ce.contract_id, c.supplier_id
FROM supply_chain.contract_embeddings ce
JOIN supply_chain.contracts c ON ce.contract_id = c.contract_id
{where}
"""


async def _build_bm25_corpus(
    supplier_id: int | None,
    dsn: str,
) -> tuple[list[dict], BM25Okapi | None]:
    """Load chunk_text from DB and build BM25Okapi corpus.

    Returns (meta_list, bm25_index).  On failure returns empty corpus.
    """
    try:
        raw_dsn = dsn.replace("postgresql+asyncpg://", "postgresql://")
        conn = await asyncpg.connect(raw_dsn)
        where = "WHERE c.supplier_id = $1" if supplier_id is not None else ""
        params = (supplier_id,) if supplier_id is not None else ()
        try:
            rows = await conn.fetch(_CORPUS_SQL.format(where=where), *params)
        except asyncpg.exceptions.UndefinedColumnError:
            # Database seeded before passages carried a contract number and a section.
            rows = await conn.fetch(_LEGACY_CORPUS_SQL.format(where=where), *params)
        await conn.close()
        meta = [
            {k: str(v) if isinstance(v, dt.date) else v for k, v in dict(r).items()} for r in rows
        ]
        if not meta:
            return [], None
        tokenised = [tokenize(indexed_text(r)) for r in meta]
        return meta, BM25Okapi(tokenised)
    except Exception as exc:
        logger.warning("BM25 corpus load failed: %s", exc)
        return [], None


# ---------------------------------------------------------------------------
# Supplier named in the question. Contracts have the same clauses, so without
# this filter the search returns the right clause of the wrong contract
# (evaluation 2026-12-23, K4).
# ---------------------------------------------------------------------------
_SUPPLIER_CACHE: tuple[float, dict[int, str]] | None = None


async def supplier_names() -> dict[int, str]:
    """Suppliers that have a contract, by id; cached, and empty when Postgres is down."""
    global _SUPPLIER_CACHE
    if _SUPPLIER_CACHE and time.monotonic() - _SUPPLIER_CACHE[0] < _BM25_CACHE_TTL_SECONDS:
        return _SUPPLIER_CACHE[1]
    try:
        dsn = get_settings().database_url.replace("postgresql+asyncpg://", "postgresql://")
        conn = await asyncpg.connect(dsn)
        try:
            rows = await conn.fetch(
                "SELECT DISTINCT c.supplier_id, v.name FROM supply_chain.contracts c "
                "JOIN purchasing.vendor v ON v.business_entity_id = c.supplier_id"
            )
        finally:
            await conn.close()
    except Exception as exc:
        logger.warning("supplier names unavailable, searching all contracts: %s", exc)
        return {}
    names = {int(r["supplier_id"]): str(r["name"]) for r in rows}
    if names:
        _SUPPLIER_CACHE = (time.monotonic(), names)
    return names


def named_supplier(query: str, names: dict[int, str]) -> int | None:
    """Id of the one supplier the question names.

    None when no supplier or more than one is named: a comparison needs both.
    """
    found = named_suppliers(query, names)
    return found.pop() if len(found) == 1 else None


def _bm25_search(
    query: str,
    meta: list[dict],
    bm25_index: BM25Okapi,
    top_k: int,
    contract_ids: frozenset[int] | None = None,
) -> list[dict]:
    """Return top-k BM25Okapi results sorted by descending score."""
    scores = bm25_index.get_scores(tokenize(query))
    allowed = (
        i
        for i in range(len(scores))
        if contract_ids is None or meta[i]["contract_id"] in contract_ids
    )
    ranked_indices = sorted(allowed, key=lambda i: scores[i], reverse=True)
    return [meta[i] for i in ranked_indices[:top_k]]


async def _hybrid_retrieve(
    query: str,
    supplier_id: int | None,
    top_k: int,
) -> list[dict] | None:
    """Embed → dense + sparse → RRF → rerank.  None signals an embedding error."""
    s = get_settings()

    # Embed the query
    try:
        embedder = _get_embedder()
        # CPU-bound model call: run it in a worker thread, not on the event loop
        # (Python asyncio guide, "Running Blocking Code").
        encoded = await asyncio.to_thread(embedder.encode, query, normalize_embeddings=True)
        query_vec: list[float] = encoded.tolist()
    except Exception as exc:
        logger.warning("Embedding failed: %s", exc)
        return None

    corpus, index = await _load_bm25_corpus(supplier_id, s.database_url)
    today = dt.date.today()
    groups = search_groups(query, corpus, today)
    # A comparison gets its share of passages per contract or supplier; one
    # ranking for all would let one side take every place.
    share = top_k if len(groups) == 1 else -(-top_k // len(groups))
    found: list[dict] = []
    for contract_ids in groups:
        focus = query
        if len(groups) > 1:
            focus = without_names(
                query, [r for g in groups for r in corpus if g and r["contract_id"] in g]
            )
        found += await _search_group(
            focus, query_vec, supplier_id, contract_ids, corpus, index, share
        )
    if asks_for_list(query):
        found = list_passages(query, found, corpus, today)
    return [
        (
            {**doc, "label": passage_label(doc), "status": status_text(doc, today)}
            if doc.get("contract_number")
            else doc
        )
        for doc in add_amendments(found, corpus, today)
    ]


async def _search_group(
    query: str,
    query_vec: list[float],
    supplier_id: int | None,
    contract_ids: frozenset[int] | None,
    corpus: list[dict],
    index: BM25Okapi | None,
    top_k: int,
) -> list[dict]:
    """Dense and keyword search in one set of contracts, fused and reranked."""
    s = get_settings()
    dense_k, sparse_k = effective_top_k(s.rag_config, top_k)

    with tool_span(
        "crag.dense_search",
        inputs={"vector_length": len(query_vec), "top_k": dense_k},
        attributes={"ivfflat.probes": _IVFFLAT_PROBES},
    ) as span:
        dense_results = await _pgvector_search(
            query_vec, supplier_id, dense_k, s.database_url, contract_ids
        )
        span.set_outputs(_ids_and_scores(dense_results))

    sparse_results: list[dict] = []
    if index is not None and corpus:
        with tool_span("crag.bm25_search", inputs={"top_k": sparse_k}) as span:
            sparse_results = await asyncio.to_thread(
                _bm25_search, query, corpus, index, sparse_k, contract_ids
            )
            span.set_outputs({"ids": _doc_ids(sparse_results)})

    with span_of(
        "crag.rrf",
        "TASK",
        inputs={"dense": len(dense_results), "sparse": len(sparse_results)},
        attributes={"rrf.k": _RRF_K},
    ) as span:
        fused = reciprocal_rank_fusion(dense_results, sparse_results, k=_RRF_K)
        span.set_outputs({"ids": _doc_ids(fused)})

    # The dense query returns only the passage; the contract fields come from the corpus.
    fields = {str(row.get("id")): row for row in corpus}
    fused = [{**fields.get(str(doc.get("id")), {}), **doc} for doc in fused]

    with span_of(
        "crag.rerank",
        "RERANKER",
        inputs={"candidate_ids": _doc_ids(fused)},
        attributes={"reranker.model": _RERANKER_MODEL},
    ) as span:
        reranked: list[dict] = await asyncio.to_thread(rerank, query, fused, top_k)
        span.set_outputs({"ids": _doc_ids(reranked)})
        return reranked


async def _evaluate_documents(query: str, reranked: list[dict]) -> CRAGResult | None:
    """Per-document CRAG gate: keep relevant chunks, or None if nothing survives.

    Unlike top-1 gating, one bad top hit no longer discards good chunks below
    it, and irrelevant chunks are dropped instead of riding along to synthesis.
    """
    with span_of("crag.relevance_gate", "EVALUATOR", inputs={"ids": _doc_ids(reranked)}) as span:
        labels = await evaluate_relevance_batch(query, reranked)
        span.set_outputs({doc_id: label for doc_id, label in zip(_doc_ids(reranked), labels)})
    kept = [
        doc
        for doc, label in zip(reranked, labels)
        if label != INCORRECT or doc.get("id") == REGISTER_ID
    ]
    if not kept:
        return None
    evaluation = CORRECT if CORRECT in labels else AMBIGUOUS
    return CRAGResult(documents=kept, evaluation=evaluation)


async def retrieve_and_evaluate(
    query: str,
    supplier_id: int | None = None,
    top_k: int = 5,
) -> CRAGResult:
    """Full CRAG pipeline (Blueprint §4.4): hybrid retrieval → per-document
    relevance gate → one corrective query-rewrite retry before giving up.

    Traced as a TOOL span (not RETRIEVER: MLflow's RAG judges score every
    RETRIEVER span, and ``synthesis_context`` must stay the only one); its
    outputs use the Document shape so the UI renders the kept chunks.
    """
    with tool_span("crag.retrieve", inputs={"query": query, "supplier_id": supplier_id}) as span:
        result = await _retrieve_and_evaluate(query, supplier_id, top_k)
        span.set_outputs([_as_document(doc) for doc in result.documents])
        span.set_attribute("crag.evaluation", result.evaluation)
        span.set_attribute("crag.fallback", result.fallback or "none")
        if result.fallback in ("embedding_error", "no_answer"):
            mark_degraded(f"crag_{result.fallback}")
        return result


async def _retrieve_and_evaluate(query: str, supplier_id: int | None, top_k: int) -> CRAGResult:
    reranked = await _hybrid_retrieve(query, supplier_id, top_k)
    if reranked is None:
        return CRAGResult(documents=[], evaluation=INCORRECT, fallback="embedding_error")
    if not reranked:
        return CRAGResult(documents=[], evaluation=INCORRECT, fallback="no_results")

    result = await _evaluate_documents(query, reranked)
    if result is not None:
        return result

    # Corrective action (CRAG): rewrite the query once and retry retrieval.
    rewritten = await rewrite_query(query)
    if rewritten:
        logger.info("CRAG corrective rewrite: %r → %r", query, rewritten)
        set_current_attribute("crag.rewritten_query", rewritten)
        reranked_retry = await _hybrid_retrieve(rewritten, supplier_id, top_k)
        if reranked_retry:
            # Relevance is judged against the user's original question.
            result = await _evaluate_documents(query, reranked_retry)
            if result is not None:
                return CRAGResult(
                    documents=result.documents,
                    evaluation=result.evaluation,
                    fallback="query_rewritten",
                )

    return CRAGResult(documents=[], evaluation=INCORRECT, fallback="no_answer")
