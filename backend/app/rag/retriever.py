"""Hybrid retrieval: pgvector dense + BM25 sparse + RRF fusion (Blueprint §4.4).

Pipeline:
    1. Embed query with the same BGE-large model used at index time.
    2. pgvector cosine search → top-K dense candidates.
    3. BM25Okapi sparse search over corpus loaded lazily from Postgres.
    4. Reciprocal Rank Fusion (k=60) to merge candidate lists.
    5. CrossEncoder re-rank to final top-K.
    6. LLM relevance evaluation on the best chunk (CRAG gate).
"""

from __future__ import annotations

import asyncio
import logging
import re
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
from app.rag.contextualizer import contextualized_text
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
) -> list[dict]:
    """Cosine similarity search via pgvector over supply_chain.contract_embeddings.

    ``supplier_id`` lives on supply_chain.contracts (not on the chunk rows), so
    supplier filtering joins through the contract_id foreign key.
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

        if supplier_id is not None:
            rows = await conn.fetch(
                """
                SELECT ce.id::text AS id, ce.chunk_text, ce.contract_id, c.supplier_id,
                       1 - (ce.embedding <=> $1::vector) AS score
                FROM supply_chain.contract_embeddings ce
                JOIN supply_chain.contracts c ON ce.contract_id = c.contract_id
                WHERE c.supplier_id = $2
                ORDER BY ce.embedding <=> $1::vector
                LIMIT $3
                """,
                embedding,
                supplier_id,
                top_k,
            )
        else:
            rows = await conn.fetch(
                """
                SELECT ce.id::text AS id, ce.chunk_text, ce.contract_id, c.supplier_id,
                       1 - (ce.embedding <=> $1::vector) AS score
                FROM supply_chain.contract_embeddings ce
                JOIN supply_chain.contracts c ON ce.contract_id = c.contract_id
                ORDER BY ce.embedding <=> $1::vector
                LIMIT $2
                """,
                embedding,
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
        base = (
            "SELECT ce.id::text AS id, ce.chunk_text, ce.contract_id, c.supplier_id{extra} "
            "FROM supply_chain.contract_embeddings ce "
            "JOIN supply_chain.contracts c ON ce.contract_id = c.contract_id "
        )
        try:
            rows = await conn.fetch(base.format(extra=", ce.context_prefix") + where, *params)
        except asyncpg.exceptions.UndefinedColumnError:
            # Database created before contextual retrieval: index the chunks alone.
            rows = await conn.fetch(base.format(extra="") + where, *params)
        await conn.close()
        meta = [dict(r) for r in rows]
        if not meta:
            return [], None
        tokenised = [
            contextualized_text(r["chunk_text"], r.get("context_prefix")).lower().split()
            for r in meta
        ]
        return meta, BM25Okapi(tokenised)
    except Exception as exc:
        logger.warning("BM25 corpus load failed: %s", exc)
        return [], None


# ---------------------------------------------------------------------------
# Supplier named in the question. Contracts share one template, and only the
# first passage of each names its supplier, so without this filter the search
# returns the right clause of the wrong contract (evaluation 2026-12-23, K4).
# ---------------------------------------------------------------------------
_SUPPLIER_CACHE: tuple[float, dict[int, str]] | None = None
_LEGAL_FORM = re.compile(
    r"[\s,]+(?:gmbh|ab|ag|kg|co|corp|corporation|inc|ltd|limited|llc|plc|sa|srl|bv|nv)\.?$",
    re.IGNORECASE,
)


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
    """Id of the one supplier the question names, with or without its legal form.

    None when no supplier or more than one is named: a comparison needs both.
    """

    def mentioned(name: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", query, re.IGNORECASE) is not None

    found = {sid for sid, name in names.items() if mentioned(name)}
    if not found:
        found = {sid for sid, name in names.items() if mentioned(_LEGAL_FORM.sub("", name))}
    return found.pop() if len(found) == 1 else None


def _bm25_search(
    query: str,
    meta: list[dict],
    bm25_index: BM25Okapi,
    top_k: int,
) -> list[dict]:
    """Return top-k BM25Okapi results sorted by descending score."""
    tokens = query.lower().split()
    scores = bm25_index.get_scores(tokens)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [meta[i] for i in ranked_indices[:top_k]]


async def _hybrid_retrieve(
    query: str,
    supplier_id: int | None,
    top_k: int,
) -> list[dict] | None:
    """Embed → dense + sparse → RRF → rerank.  None signals an embedding error."""
    s = get_settings()
    rag_cfg = s.rag_config
    dense_k, sparse_k = effective_top_k(rag_cfg, top_k)

    # 1. Embed query
    try:
        embedder = _get_embedder()
        # CPU-bound model call: run it in a worker thread, not on the event loop
        # (Python asyncio guide, "Running Blocking Code").
        encoded = await asyncio.to_thread(embedder.encode, query, normalize_embeddings=True)
        query_vec: list[float] = encoded.tolist()
    except Exception as exc:
        logger.warning("Embedding failed: %s", exc)
        return None

    # 2. Dense (pgvector) + sparse-corpus load in parallel via asyncio.gather
    async def _dense() -> list[dict]:
        with tool_span(
            "crag.dense_search",
            inputs={"vector_length": len(query_vec), "top_k": dense_k},
            attributes={"ivfflat.probes": _IVFFLAT_PROBES},
        ) as span:
            found = await _pgvector_search(query_vec, supplier_id, dense_k, s.database_url)
            span.set_outputs(_ids_and_scores(found))
            return found

    dense_task = _dense()
    corpus_task = _load_bm25_corpus(supplier_id, s.database_url)
    dense_results, (bm25_meta, bm25_index) = await asyncio.gather(dense_task, corpus_task)

    # 3. BM25 sparse search
    sparse_results: list[dict] = []
    if bm25_index is not None and bm25_meta:
        with tool_span("crag.bm25_search", inputs={"top_k": sparse_k}) as span:
            sparse_results = await asyncio.to_thread(
                _bm25_search, query, bm25_meta, bm25_index, sparse_k
            )
            span.set_outputs({"ids": _doc_ids(sparse_results)})

    # 4. RRF fusion
    with span_of(
        "crag.rrf",
        "TASK",
        inputs={"dense": len(dense_results), "sparse": len(sparse_results)},
        attributes={"rrf.k": _RRF_K},
    ) as span:
        fused = reciprocal_rank_fusion(dense_results, sparse_results, k=_RRF_K)
        span.set_outputs({"ids": _doc_ids(fused)})

    # The dense query does not return the context prefix; the reranker reads it.
    prefixes = {str(m.get("id")): m.get("context_prefix") for m in bm25_meta}
    fused = [
        (
            {**doc, "context_prefix": prefixes[str(doc.get("id"))]}
            if prefixes.get(str(doc.get("id")))
            else doc
        )
        for doc in fused
    ]

    # 5. CrossEncoder re-rank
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
    kept = [doc for doc, label in zip(reranked, labels) if label != INCORRECT]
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
