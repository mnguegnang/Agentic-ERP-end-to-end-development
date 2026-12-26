"""Unit tests for the scoped two-level semantic cache (exact + FLAT vector KNN).

An in-memory fake stands in for Redis and its Query Engine (``FT.*``) so no
service is needed. The same code path is checked against a real Redis 8 in
``tests/integration/test_semantic_cache_redis.py``.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
from app.cache.semantic_cache import PUBLIC_SCOPE, CacheScope, SemanticCache, escape_tag
from redis.exceptions import ResponseError


class _Doc:
    def __init__(self, key: str, **fields: object) -> None:
        self.id = key
        for k, v in fields.items():
            setattr(self, k, v)


class _Result:
    def __init__(self, docs: list[_Doc]) -> None:
        self.docs = docs
        self.total = len(docs)


def _unescape(value: str) -> str:
    return re.sub(r"\\(.)", r"\1", value)


class FakeSearch:
    """Implements the subset of redis-py AsyncSearch the cache uses."""

    def __init__(self, owner: FakeRedis) -> None:
        self.owner = owner

    async def info(self) -> dict:
        if not self.owner.index_created:
            raise ResponseError("Unknown index name")
        return {"num_docs": len(self.owner.hashes)}

    async def create_index(self, fields: list, definition: object = None) -> str:
        self.owner.index_created = True
        self.owner.index_fields = fields
        return "OK"

    async def search(self, query: object, query_params: dict | None = None) -> _Result:
        self.owner.searches += 1
        text = query.query_string()  # type: ignore[attr-defined]
        m = re.match(r"\(@tenant:\{(.+?)\} @role:\{(.+?)\}\)=>\[KNN (\d+) @v \$vec AS dist\]", text)
        assert m, text
        tenant, role, k = _unescape(m.group(1)), _unescape(m.group(2)), int(m.group(3))
        vec = np.frombuffer(query_params["vec"], dtype=np.float32)  # type: ignore[index]
        hits = []
        for key, h in self.owner.hashes.items():
            if h["tenant"] != tenant or h["role"] != role:
                continue
            other = np.frombuffer(h["v"], dtype=np.float32)
            cos = float(np.dot(vec, other) / (np.linalg.norm(vec) * np.linalg.norm(other)))
            hits.append(_Doc(key, q=h["q"], digest=h["digest"], dist=str(1.0 - cos)))
        hits.sort(key=lambda d: float(d.dist))
        return _Result(hits[:k])


class FakeRedis:
    def __init__(self, query_engine: bool = True) -> None:
        self.store: dict[str, str] = {}
        self.hashes: dict[str, dict] = {}
        self.index_created = False
        self.index_fields: list = []
        self.query_engine = query_engine
        self.searches = 0

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self.store[key] = value

    async def hset(self, key: str, mapping: dict) -> None:
        self.hashes[key] = dict(mapping)

    async def expire(self, key: str, ttl: int) -> None:
        return None

    def ft(self, index_name: str) -> FakeSearch:
        if not self.query_engine:
            raise_on = FakeSearch(self)

            async def _unknown(*_a: object, **_k: object) -> None:
                raise ResponseError("unknown command 'FT.INFO'")

            raise_on.info = _unknown  # type: ignore[method-assign]
            raise_on.create_index = _unknown  # type: ignore[method-assign,assignment]
            raise_on.search = _unknown  # type: ignore[method-assign,assignment]
            return raise_on
        return FakeSearch(self)

    async def scan_iter(self, *a: object, **k: object):  # the old linear scan
        raise AssertionError("semantic lookup must not SCAN keys")
        yield  # pragma: no cover


class BrokenRedis(FakeRedis):
    async def get(self, key: str) -> str | None:
        raise ConnectionError("redis down")

    async def setex(self, key: str, ttl: int, value: str) -> None:
        raise ConnectionError("redis down")


_EMBEDDINGS = {
    "route 500 units to berlin": [1.0, 0.0],
    "send 500 units to berlin": [0.999, 0.0447],
    "what is the bullwhip effect?": [0.0, 1.0],
    "route 1000 units to berlin": [0.9995, 0.0316],
    "graph for tq-electronics": [1.0, 0.0],
    "network for tq-electronics": [0.999, 0.0447],
    "graph for sha-electronics": [0.9995, 0.0316],
}


def _toy_embed(query: str) -> list[float]:
    return _EMBEDDINGS[query.strip().lower()]


@pytest.fixture
def cache() -> SemanticCache:
    return SemanticCache(FakeRedis(), ttl=60, embed_fn=_toy_embed)


ANALYST_A = CacheScope(tenant="acme", role="analyst")
VIEWER_A = CacheScope(tenant="acme", role="viewer")
ANALYST_B = CacheScope(tenant="globex", role="analyst")


@pytest.mark.asyncio
async def test_exact_hit_ignores_case_and_whitespace(cache: SemanticCache) -> None:
    await cache.set("Route 500 units to Berlin", {"content": "answer"})
    assert await cache.get("  route 500 units to berlin ") == {"content": "answer"}


@pytest.mark.asyncio
async def test_semantic_hit_on_paraphrase(cache: SemanticCache) -> None:
    await cache.set("route 500 units to berlin", {"content": "answer"})
    assert await cache.get("send 500 units to berlin") == {"content": "answer"}


@pytest.mark.asyncio
async def test_miss_on_unrelated_query(cache: SemanticCache) -> None:
    await cache.set("route 500 units to berlin", {"content": "answer"})
    assert await cache.get("what is the bullwhip effect?") is None


@pytest.mark.asyncio
async def test_lexical_guard_rejects_different_number(cache: SemanticCache) -> None:
    await cache.set("route 500 units to berlin", {"content": "answer-for-500"})
    assert await cache.get("route 1000 units to berlin") is None


@pytest.mark.asyncio
async def test_lexical_guard_rejects_different_entity_code(cache: SemanticCache) -> None:
    await cache.set("graph for tq-electronics", {"content": "answer-tq"})
    assert await cache.get("graph for sha-electronics") is None


@pytest.mark.asyncio
async def test_lexical_guard_allows_paraphrase_same_entity(cache: SemanticCache) -> None:
    await cache.set("graph for tq-electronics", {"content": "answer-tq"})
    assert await cache.get("network for tq-electronics") == {"content": "answer-tq"}


@pytest.mark.asyncio
async def test_exact_match_works_without_embedder() -> None:
    cache = SemanticCache(FakeRedis(), ttl=60, embed_fn=None)
    await cache.set("route 500 units to berlin", {"content": "answer"})
    assert await cache.get("route 500 units to berlin") == {"content": "answer"}
    assert await cache.get("send 500 units to berlin") is None


@pytest.mark.asyncio
async def test_redis_failure_degrades_to_miss() -> None:
    cache = SemanticCache(BrokenRedis(), ttl=60, embed_fn=_toy_embed)
    await cache.set("route 500 units to berlin", {"content": "answer"})
    assert await cache.get("route 500 units to berlin") is None


@pytest.mark.asyncio
async def test_stored_payload_is_json_roundtripped(cache: SemanticCache) -> None:
    payload = {"content": "answer", "solver_result": {"total_cost": 42.0}}
    await cache.set("route 500 units to berlin", payload)
    fake: FakeRedis = cache.redis  # type: ignore[assignment]
    stored_keys = [k for k in fake.store if k.startswith("cache:resp:")]
    assert len(stored_keys) == 1
    assert json.loads(fake.store[stored_keys[0]]) == payload


# ── scope: an answer computed under one (tenant, role) never serves another ──


@pytest.mark.asyncio
@pytest.mark.parametrize("other", [VIEWER_A, ANALYST_B, PUBLIC_SCOPE])
async def test_exact_entry_is_invisible_to_other_scopes(
    cache: SemanticCache, other: CacheScope
) -> None:
    await cache.set("route 500 units to berlin", {"content": "secret"}, scope=ANALYST_A)
    assert await cache.get("route 500 units to berlin", scope=ANALYST_A) == {"content": "secret"}
    assert await cache.get("route 500 units to berlin", scope=other) is None


@pytest.mark.asyncio
async def test_semantic_entry_is_invisible_to_other_scopes(cache: SemanticCache) -> None:
    await cache.set("route 500 units to berlin", {"content": "secret"}, scope=ANALYST_A)
    assert await cache.get("send 500 units to berlin", scope=ANALYST_A) == {"content": "secret"}
    assert await cache.get("send 500 units to berlin", scope=ANALYST_B) is None


@pytest.mark.asyncio
async def test_tenant_with_tag_special_characters_is_isolated(cache: SemanticCache) -> None:
    tricky = CacheScope(tenant="acme-eu:prod", role="analyst")
    wildcard = CacheScope(tenant="acme*", role="analyst")
    await cache.set("route 500 units to berlin", {"content": "eu"}, scope=tricky)
    assert await cache.get("send 500 units to berlin", scope=tricky) == {"content": "eu"}
    assert await cache.get("send 500 units to berlin", scope=wildcard) is None


# ── index: FLAT vector index with tag pre-filter, created once ─────────────


@pytest.mark.asyncio
async def test_flat_index_created_once_with_scope_tags(cache: SemanticCache) -> None:
    await cache.set("route 500 units to berlin", {"content": "a"})
    await cache.set("what is the bullwhip effect?", {"content": "b"})
    fake: FakeRedis = cache.redis  # type: ignore[assignment]
    names = {f.name for f in fake.index_fields}
    assert {"tenant", "role", "v"} <= names
    vector = next(f for f in fake.index_fields if f.name == "v")
    assert "FLAT" in vector.args and "COSINE" in vector.args and "2" in map(str, vector.args)


@pytest.mark.asyncio
async def test_lookup_is_one_knn_query_not_a_scan(cache: SemanticCache) -> None:
    for q in ("route 500 units to berlin", "what is the bullwhip effect?"):
        await cache.set(q, {"content": q})
    fake: FakeRedis = cache.redis  # type: ignore[assignment]
    before = fake.searches
    await cache.get("send 500 units to berlin")
    assert fake.searches - before == 1


@pytest.mark.asyncio
async def test_without_query_engine_semantic_level_is_disabled_exact_still_works() -> None:
    cache = SemanticCache(FakeRedis(query_engine=False), ttl=60, embed_fn=_toy_embed)
    await cache.set("route 500 units to berlin", {"content": "answer"})
    assert await cache.get("route 500 units to berlin") == {"content": "answer"}
    assert await cache.get("send 500 units to berlin") is None


@pytest.mark.parametrize(
    ("raw", "escaped"),
    [("acme", "acme"), ("acme-eu:prod", r"acme\-eu\:prod"), ("a b*", r"a\ b\*")],
)
def test_escape_tag(raw: str, escaped: str) -> None:
    assert escape_tag(raw) == escaped


def test_scope_from_claims() -> None:
    assert CacheScope.from_claims(None) == PUBLIC_SCOPE
    assert CacheScope.from_claims({"role": "analyst"}) == CacheScope("default", "analyst")
    assert CacheScope.from_claims({"role": "viewer", "tenant": "acme"}) == CacheScope(
        "acme", "viewer"
    )


@pytest.mark.asyncio
async def test_hit_level_is_recorded_for_tracing(cache: SemanticCache) -> None:
    """MLflow blueprint WP4: the lookup span and trace say which level answered."""
    from unittest.mock import patch

    await cache.set("route 500 units to berlin", {"content": "answer"})
    with (
        patch("app.cache.semantic_cache.set_current_attribute") as attr,
        patch("app.cache.semantic_cache.update_trace") as trace,
    ):
        await cache.get("Route 500 units to Berlin")
        await cache.get("send 500 units to berlin")
    assert [c.args for c in attr.call_args_list] == [
        ("cache.level", "exact"),
        ("cache.level", "semantic"),
    ]
    assert [c.kwargs for c in trace.call_args_list] == [
        {"metadata": {"cache.level": "exact"}},
        {"metadata": {"cache.level": "semantic"}},
    ]
