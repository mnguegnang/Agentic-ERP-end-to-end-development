"""Redis semantic cache (Blueprint §4.8), scoped per (tenant, role).

Two-level lookup, checked *before* the LangGraph traversal:

  1. Exact match  — SHA-256 of the normalised query, under a scope prefix.
  2. Semantic match — one KNN query on a Redis Query Engine FLAT vector index,
     pre-filtered by the (tenant, role) TAG fields. Threshold is deliberately
     high: a false cache hit is worse than a miss.

Why scoped: an answer computed under one user's rights must never be served to
another tenant or role. Why FLAT + pre-filter: Redis recommends FLAT "when you
have small datasets (< 1M vectors) or when perfect search accuracy is more
important than search latency", and a filter clause in front of KNN restricts
the candidates to the caller's scope (redis.io, "Vectors" → "FLAT index",
"KNN vector search" — hybrid queries need DIALECT >= 2). This replaces a SCAN
over up to 512 keys per lookup.

The vector index needs the Query Engine (Redis Open Source 8+, or Redis Stack).
Without it the semantic level is disabled with one warning and the exact level
keeps working.

Embeddings come from an injected ``embed_fn`` so unit tests don't need
sentence-transformers; production reuses the BGE model CRAG already loads.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import redis.asyncio as redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from app.observability.request_context import update_trace
from app.observability.spans import set_current_attribute

logger = logging.getLogger(__name__)

_RESP_PREFIX = "cache:resp:"
_VEC_PREFIX = "cache:vec:"
_INDEX_NAME = "idx:semcache"

#: Cosine threshold for treating two queries as duplicates.
_DEFAULT_SIMILARITY_THRESHOLD = 0.95

#: Nearest neighbours fetched per lookup; the lexical guard may reject some.
_DEFAULT_KNN = 5

_TAG_SPECIAL = re.compile(r"([^A-Za-z0-9_])")


def escape_tag(value: str) -> str:
    """Backslash-escape every non-alphanumeric character for a TAG query.

    redis.io, "Tag fields" → "Handle special characters": tag values may hold
    punctuation, but it must be escaped in queries.
    """
    return _TAG_SPECIAL.sub(r"\\\1", value)


def _record_level(level: str) -> None:
    """Note which cache level answered, on the lookup span and the trace (WP4)."""
    set_current_attribute("cache.level", level)
    update_trace(metadata={"cache.level": level})


@dataclass(frozen=True)
class CacheScope:
    """Who an answer was computed for. Entries never cross scopes."""

    tenant: str = "public"
    role: str = "anonymous"

    @classmethod
    def from_claims(cls, claims: Mapping[str, object] | None) -> CacheScope:
        if not claims:
            return PUBLIC_SCOPE
        return cls(
            tenant=str(claims.get("tenant") or "default"),
            role=str(claims.get("role") or "anonymous"),
        )

    @property
    def key(self) -> str:
        raw = f"{self.tenant}\x00{self.role}".encode()
        return hashlib.sha256(raw).hexdigest()[:16]


PUBLIC_SCOPE = CacheScope()

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_CODE_RE = re.compile(r"\b[A-Za-z0-9]+-[A-Za-z0-9-]+\b")
#: Words that reverse or bound a question. Embeddings barely see them: "expiring
#: before June" and "expiring after June" have a cosine of 0.989 (BGE-large).
_POLARITY_RE = re.compile(
    r"\b(?:not|no|never|cannot|without|with|except|excluding|including|before|after|until|since"
    r"|above|below|over|under|more|less|fewer|most|least|at least|at most|minimum|maximum"
    r"|min|max|highest|lowest|cheapest|earliest|latest|first|last|increase|decrease"
    r"|upstream|downstream)\b|n['’]t\b",
    re.IGNORECASE,
)


def _discriminating_tokens(text: str) -> tuple[tuple[str, ...], frozenset[str], tuple[str, ...]]:
    """Return (numbers in order, entity-code set, sorted polarity words) for ``text``.

    The order of the numbers counts: "machine 1 for 3 hours" is not "3 for 1".
    """
    numbers = tuple(_NUMBER_RE.findall(text))
    codes = frozenset(m.lower() for m in _CODE_RE.findall(text))
    polarity = tuple(sorted(m.lower() for m in _POLARITY_RE.findall(text)))
    return numbers, codes, polarity


def _tokens_compatible(a: str, b: str) -> bool:
    """True when two queries share the same numbers, entity codes and polarity words."""
    return _discriminating_tokens(a) == _discriminating_tokens(b)


class SemanticCache:
    def __init__(
        self,
        redis_client: redis.Redis,
        ttl: int = 3600,
        embed_fn: Callable[[str], list[float]] | None = None,
        similarity_threshold: float = _DEFAULT_SIMILARITY_THRESHOLD,
        knn: int = _DEFAULT_KNN,
    ) -> None:
        self.redis = redis_client
        self.ttl = ttl
        self.embed_fn = embed_fn
        self.similarity_threshold = similarity_threshold
        self.knn = knn
        # None = not checked yet; False = Query Engine missing (exact level only).
        self._vector_ready: bool | None = None

    @staticmethod
    def _digest(query: str) -> str:
        normalized = query.strip().lower()
        return hashlib.sha256(normalized.encode()).hexdigest()

    async def _embed(self, query: str) -> np.ndarray | None:
        if self.embed_fn is None:
            return None
        # encode() is CPU-bound — keep it off the event loop.
        vec = await asyncio.to_thread(self.embed_fn, query)
        return np.asarray(vec, dtype=np.float32)

    async def _ensure_index(self, dim: int) -> bool:
        """Create the FLAT index once. False when the Query Engine is absent."""
        if self._vector_ready is not None:
            return self._vector_ready
        search = self.redis.ft(_INDEX_NAME)
        try:
            await search.info()
            self._vector_ready = True
        except ResponseError as exc:
            if "unknown command" in str(exc).lower():
                return self._disable_vectors(exc)
            try:
                await search.create_index(
                    [
                        TagField("tenant"),
                        TagField("role"),
                        VectorField(
                            "v",
                            "FLAT",
                            {"TYPE": "FLOAT32", "DIM": dim, "DISTANCE_METRIC": "COSINE"},
                        ),
                    ],
                    definition=IndexDefinition(prefix=[_VEC_PREFIX], index_type=IndexType.HASH),
                )
                self._vector_ready = True
            except ResponseError as create_exc:
                if "already exists" in str(create_exc).lower():
                    self._vector_ready = True
                else:
                    return self._disable_vectors(create_exc)
        return bool(self._vector_ready)

    def _disable_vectors(self, exc: Exception) -> bool:
        logger.warning(
            "semantic cache: Redis Query Engine unavailable (%s); "
            "exact-match caching only. Use Redis 8+ or Redis Stack.",
            exc,
        )
        self._vector_ready = False
        return False

    async def get(self, query: str, scope: CacheScope = PUBLIC_SCOPE) -> dict | None:
        """Return a cached response for ``query`` within ``scope``, or None.

        Any Redis/embedding failure degrades to a cache miss.
        """
        try:
            digest = self._digest(query)
            data = await self.redis.get(f"{_RESP_PREFIX}{scope.key}:{digest}")
            if data:
                _record_level("exact")
                return json.loads(data)
            return await self._semantic_get(query, scope)
        except Exception as exc:
            logger.warning("semantic cache get failed: %s", exc)
            return None

    async def _semantic_get(self, query: str, scope: CacheScope) -> dict | None:
        if self._vector_ready is False:
            return None
        query_vec = await self._embed(query)
        if query_vec is None or not await self._ensure_index(len(query_vec)):
            return None

        knn = (
            Query(
                f"(@tenant:{{{escape_tag(scope.tenant)}}} @role:{{{escape_tag(scope.role)}}})"
                f"=>[KNN {self.knn} @v $vec AS dist]"
            )
            .sort_by("dist")
            .return_fields("q", "digest", "dist")
            .dialect(2)
        )
        result = await self.redis.ft(_INDEX_NAME).search(
            knn, query_params={"vec": query_vec.tobytes()}
        )
        for doc in result.docs:
            cosine = 1.0 - float(doc.dist)
            if cosine < self.similarity_threshold:
                break  # sorted by distance: the rest are further away
            cached_query = _text(getattr(doc, "q", ""))
            # Lexical guard: a high cosine is not enough — the discriminating
            # tokens (numbers, codes, polarity) must match, or a parametric query
            # would be answered from a different parameter's cached result.
            if not (cached_query and _tokens_compatible(query, cached_query)):
                continue
            data = await self.redis.get(f"{_RESP_PREFIX}{scope.key}:{_text(doc.digest)}")
            if data:
                logger.info("semantic cache hit (cosine=%.3f)", cosine)
                _record_level("semantic")
                return json.loads(data)
        return None

    async def set(self, query: str, result: dict, scope: CacheScope = PUBLIC_SCOPE) -> None:
        """Cache ``result`` for ``scope`` under the exact digest and the embedding.

        Failures are logged and swallowed — caching must never break the chat.
        """
        try:
            digest = self._digest(query)
            await self.redis.setex(
                f"{_RESP_PREFIX}{scope.key}:{digest}", self.ttl, json.dumps(result)
            )
            if self._vector_ready is False:
                return
            query_vec = await self._embed(query)
            if query_vec is None or not await self._ensure_index(len(query_vec)):
                return
            key = f"{_VEC_PREFIX}{scope.key}:{digest}"
            await self.redis.hset(  # type: ignore[misc]
                key,
                mapping={
                    "v": query_vec.tobytes(),
                    "q": query,
                    "digest": digest,
                    "tenant": scope.tenant,
                    "role": scope.role,
                },
            )
            await self.redis.expire(key, self.ttl)
        except Exception as exc:
            logger.warning("semantic cache set failed: %s", exc)


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


# ---------------------------------------------------------------------------
# Process-wide instance used by the chat route
# ---------------------------------------------------------------------------

_CACHE: SemanticCache | None = None


def _production_embed(query: str) -> list[float]:
    """Embed with the same BGE model CRAG retrieval uses (loaded lazily once)."""
    from app.rag.retriever import _get_embedder

    return _get_embedder().encode(query, normalize_embeddings=True).tolist()


def get_semantic_cache() -> SemanticCache:
    global _CACHE
    if _CACHE is None:
        from app.config import get_settings

        s = get_settings()
        _CACHE = SemanticCache(
            redis_client=redis.from_url(s.redis_url, **s.redis_client_kwargs),
            ttl=s.cache_ttl,
            embed_fn=_production_embed,
        )
    return _CACHE
