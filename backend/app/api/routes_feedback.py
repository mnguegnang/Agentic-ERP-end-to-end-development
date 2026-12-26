"""POST /api/feedback — end-user thumbs on an answer's MLflow trace (blueprint WP9).

Body ``{trace_id, rating: "up"|"down", comment?}``; optional ``?token=`` JWT
like ``/ws/chat`` (the assessment's source is the verified ``tenant:role``,
never a raw token or an email). 202 when logged or when MLflow rejected the
trace id (logged as a WARNING, never a 500); 204 when MLflow is disabled;
429 past ``RATE_LIMIT_PER_HOUR`` posts per scope.
"""

from __future__ import annotations

import logging
from typing import Literal

import redis.asyncio as aioredis
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field

from app.cache.semantic_cache import PUBLIC_SCOPE, CacheScope
from app.config import get_settings
from app.observability import feedback, spans
from app.observability.request_context import scope_user
from app.security.jwt_auth import decode_access_token

logger = logging.getLogger(__name__)
router = APIRouter()

RATE_LIMIT_PER_HOUR = 30
#: MLflow 3.18 trace ids: "tr-<hex>" (v3) or "trace:/<location>/<id>" (v4).
_TRACE_ID = r"^(tr-[0-9a-f]{8,64}|trace:/[A-Za-z0-9._:/-]{1,200})$"

_REDIS: aioredis.Redis | None = None  # type: ignore[type-arg]


def _get_redis() -> aioredis.Redis:  # type: ignore[type-arg]
    global _REDIS
    if _REDIS is None:
        s = get_settings()
        _REDIS = aioredis.from_url(s.redis_url, decode_responses=True, **s.redis_client_kwargs)
    return _REDIS


class FeedbackIn(BaseModel):
    trace_id: str = Field(..., pattern=_TRACE_ID)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)


def _scope(token: str | None) -> CacheScope:
    if not token:
        return PUBLIC_SCOPE
    try:
        return CacheScope.from_claims(decode_access_token(token))
    except Exception as exc:
        raise HTTPException(status_code=401, detail="invalid token") from exc


async def _within_limit(scope: CacheScope) -> bool:
    key = f"feedback-rate:{scope.key}"
    try:
        redis = _get_redis()
        count = int(await redis.incr(key))
        if count == 1:
            await redis.expire(key, 3600)
        return count <= RATE_LIMIT_PER_HOUR
    except Exception as exc:  # Redis down: feedback is low-risk, let it through
        logger.warning("feedback rate limiter unavailable: %s", exc)
        return True


@router.post("/api/feedback", tags=["feedback"], status_code=202)
async def post_feedback(
    body: FeedbackIn, response: Response, token: str | None = Query(default=None)
) -> dict:
    scope = _scope(token)
    if not spans.enabled():
        response.status_code = 204
        return {}
    if not await _within_limit(scope):
        raise HTTPException(status_code=429, detail="feedback rate limit reached")
    logged = await feedback.alog_user_feedback(
        trace_id=body.trace_id,
        up=body.rating == "up",
        comment=body.comment,
        source_id=scope_user(scope.tenant, scope.role),
    )
    return {"logged": logged}
