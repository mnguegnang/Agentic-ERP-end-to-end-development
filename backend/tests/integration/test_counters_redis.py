"""Password-attempt and spend counters against a real Redis.

Skipped unless REDIS_QE_URL points at a Redis (CI sets it):
    REDIS_QE_URL=redis://localhost:6390 pytest backend/tests/integration/test_counters_redis.py
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from unittest.mock import patch

import pytest
import redis.asyncio as aioredis
from app.security import counters

URL = os.environ.get("REDIS_QE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="REDIS_QE_URL is not set")


async def _connected() -> AsyncIterator[aioredis.Redis]:
    client = aioredis.from_url(URL, decode_responses=True)
    with patch.object(counters, "_get_redis", return_value=client):
        yield client
    await client.aclose()


@pytest.mark.asyncio
async def test_attempts_are_counted_and_the_window_is_not_extended() -> None:
    async for client in _connected():
        key = f"t-{uuid.uuid4()}"
        assert [await counters.register_attempt(key, 2) for _ in range(3)] == [1, 2, 3]
        await asyncio.sleep(1.2)
        assert await counters.register_attempt(key, 2) == 4
        assert await client.ttl(f"auth:attempts:{key}") <= 1  # later guesses do not renew it
        await asyncio.sleep(1.2)
        assert await counters.register_attempt(key, 2) == 1
        await counters.clear_attempts(key)
        assert await counters.register_attempt(key, 2) == 1
        assert not counters._local_attempts


@pytest.mark.asyncio
async def test_spend_is_summed_per_user_removed_and_expired() -> None:
    async for _ in _connected():
        user, other = f"t-{uuid.uuid4()}", f"t-{uuid.uuid4()}"
        totals = await asyncio.gather(
            *(counters.add_spend(user, str(i), 4_000.5, 2) for i in range(3))
        )
        assert max(totals) == pytest.approx(12_001.5)
        assert await counters.add_spend(other, "1", 7, 2) == 7
        await counters.remove_spend(user, "2", 4_000.5)
        assert await counters.add_spend(user, "3", 1, 2) == pytest.approx(8_002)
        await asyncio.sleep(1.2)
        # The window slides: the key stays alive, yet the old amounts drop out.
        assert await counters.add_spend(user, "4", 5, 2) == pytest.approx(8_007)
        await asyncio.sleep(1.2)
        assert await counters.add_spend(user, "5", 1, 2) == 6
        assert not counters._local_spend
