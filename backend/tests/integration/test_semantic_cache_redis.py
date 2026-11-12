"""Scoped semantic cache against a real Redis Query Engine (Redis 8+).

Run:  docker run -d --rm -p 6390:6379 redis:8.2-alpine
      REDIS_QE_URL=redis://localhost:6390 pytest backend/tests/integration/test_semantic_cache_redis.py
Skipped when REDIS_QE_URL is unset.
"""

from __future__ import annotations

import os
import uuid

import pytest
import redis.asyncio as redis
from app.cache import semantic_cache as sc
from app.cache.semantic_cache import CacheScope, SemanticCache

URL = os.environ.get("REDIS_QE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="REDIS_QE_URL not set")

_VECS = {
    "route 500 units to berlin": [1.0, 0.0, 0.0],
    "send 500 units to berlin": [0.999, 0.0447, 0.0],
    "route 1000 units to berlin": [0.9995, 0.0316, 0.0],
    "what is the bullwhip effect?": [0.0, 1.0, 0.0],
}


@pytest.fixture
async def cache(monkeypatch: pytest.MonkeyPatch):
    # A private index/prefix per test run so parallel runs never collide.
    tag = uuid.uuid4().hex[:8]
    monkeypatch.setattr(sc, "_INDEX_NAME", f"idx:semcache:test:{tag}")
    monkeypatch.setattr(sc, "_VEC_PREFIX", f"test:{tag}:vec:")
    monkeypatch.setattr(sc, "_RESP_PREFIX", f"test:{tag}:resp:")
    client = redis.from_url(URL)
    yield SemanticCache(client, ttl=60, embed_fn=lambda q: _VECS[q.strip().lower()])
    await client.ft(sc._INDEX_NAME).dropindex(delete_documents=True)
    async for key in client.scan_iter(match=f"test:{tag}:*"):
        await client.delete(key)
    await client.aclose()


A = CacheScope("acme-eu:prod", "analyst")
B = CacheScope("acme-eu:prod", "viewer")


@pytest.mark.asyncio
async def test_real_redis_semantic_hit_is_scoped(cache: SemanticCache) -> None:
    await cache.set("route 500 units to berlin", {"content": "for A"}, scope=A)
    await cache.set("what is the bullwhip effect?", {"content": "bullwhip"}, scope=A)
    assert await cache.get("send 500 units to berlin", scope=A) == {"content": "for A"}
    assert await cache.get("send 500 units to berlin", scope=B) is None
    assert await cache.get("route 1000 units to berlin", scope=A) is None  # lexical guard


@pytest.mark.asyncio
async def test_real_redis_index_is_flat_with_tags(cache: SemanticCache) -> None:
    await cache.set("route 500 units to berlin", {"content": "x"}, scope=A)
    info = await cache.redis.ft(sc._INDEX_NAME).info()
    text = str(info)
    assert "FLAT" in text and "COSINE" in text and "TAG" in text


@pytest.mark.asyncio
async def test_other_scopes_cannot_crowd_out_the_nearest_neighbour(cache: SemanticCache) -> None:
    """Without the tag pre-filter, KNN 1 returns B's closer entry and A misses."""
    cache.knn = 1
    await cache.set("route 500 units to berlin", {"content": "for A"}, scope=A)
    await cache.set("send 500 units to berlin", {"content": "for B"}, scope=B)
    assert await cache.get("send 500 units to berlin", scope=A) == {"content": "for A"}
