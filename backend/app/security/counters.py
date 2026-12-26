"""Shared counters in Redis: failed password attempts and released plan costs.

If Redis is unreachable, both fall back to memory in this process. The limits
then hold per process and reset on restart, which is weaker but never "off".
"""

from __future__ import annotations

import logging
import time

import redis.asyncio as aioredis
from redis.exceptions import RedisError

from app.config import get_settings

logger = logging.getLogger(__name__)

_REDIS: aioredis.Redis | None = None  # type: ignore[type-arg]
_UNREACHABLE = (RedisError, OSError)

_local_attempts: dict[str, tuple[int, float]] = {}
_local_spend: dict[str, dict[str, tuple[float, float]]] = {}


def _get_redis() -> aioredis.Redis:  # type: ignore[type-arg]
    global _REDIS
    if _REDIS is None:
        s = get_settings()
        _REDIS = aioredis.from_url(s.redis_url, decode_responses=True, **s.redis_client_kwargs)
    return _REDIS


def reset_local() -> None:
    """Forget the in-process counters (tests)."""
    _local_attempts.clear()
    _local_spend.clear()


# ---------------------------------------------------------------------------
# Password attempts
# ---------------------------------------------------------------------------


async def register_attempt(key: str, window_s: int) -> int:
    """Count one attempt and return the number made in the current window.

    Counting before the password is checked keeps parallel guesses inside the
    limit. A correct password clears the count (``clear_attempts``).
    """
    name = f"auth:attempts:{key}"
    try:
        async with _get_redis().pipeline(transaction=True) as pipe:
            pipe.incr(name)
            pipe.expire(name, window_s, nx=True)
            count, _ = await pipe.execute()
        return int(count)
    except _UNREACHABLE as exc:
        logger.warning("attempt counter: Redis unavailable, counting in memory: %s", exc)
    now = time.time()
    count, expires = _local_attempts.get(key, (0, now + window_s))
    if now >= expires:
        count, expires = 0, now + window_s
    _local_attempts[key] = (count + 1, expires)
    return count + 1


async def clear_attempts(key: str) -> None:
    _local_attempts.pop(key, None)
    try:
        await _get_redis().delete(f"auth:attempts:{key}")
    except _UNREACHABLE as exc:
        logger.warning("attempt counter: could not clear in Redis: %s", exc)


# ---------------------------------------------------------------------------
# Cost of plans released without a manager, per user, in a sliding window
# ---------------------------------------------------------------------------


async def add_spend(user_key: str, entry_id: str, cost: float, window_s: int) -> float:
    """Record a plan's cost and return the user's total in the window, included.

    The entry is written before the total is read, in one transaction, so two
    simultaneous requests cannot both miss the other's amount.
    """
    now = time.time()
    name = f"approval:spend:{user_key}"
    try:
        async with _get_redis().pipeline(transaction=True) as pipe:
            pipe.zadd(name, {f"{entry_id}|{cost!r}": now})
            pipe.zremrangebyscore(name, "-inf", now - window_s)
            pipe.zrange(name, 0, -1)
            pipe.expire(name, window_s)
            members = (await pipe.execute())[2]
        return sum(float(m.rsplit("|", 1)[1]) for m in members)
    except _UNREACHABLE as exc:
        logger.warning("spend ledger: Redis unavailable, using memory: %s", exc)
    entries = _local_spend.setdefault(user_key, {})
    entries[entry_id] = (cost, now)
    for key in [k for k, (_, at) in entries.items() if at <= now - window_s]:
        del entries[key]
    return sum(c for c, _ in entries.values())


async def remove_spend(user_key: str, entry_id: str, cost: float) -> None:
    """Take a plan back out: it is held for a manager, so it was not released."""
    _local_spend.get(user_key, {}).pop(entry_id, None)
    try:
        await _get_redis().zrem(f"approval:spend:{user_key}", f"{entry_id}|{cost!r}")
    except _UNREACHABLE as exc:
        logger.warning("spend ledger: could not remove entry in Redis: %s", exc)
