"""Human judgments as MLflow assessments (MLflow blueprint WP9).

* ``log_user_feedback``: thumbs up/down from the chat UI → ``user_rating``.
* ``log_manager_decision``: the HiTL approve/reject → ``manager_approval`` on
  the paused request's trace, so every decision becomes a labelled example.

Both are no-ops when MLflow is disabled and never raise: a trace that was
sampled out or not yet flushed is logged as a WARNING, not an error.
"""

from __future__ import annotations

import asyncio
import logging

from app.observability import spans
from app.security.sanitizer import scrub_pii

logger = logging.getLogger(__name__)


def _log(trace_id: str, name: str, value: bool, source_id: str, rationale: str | None) -> bool:
    if not spans.enabled():
        return False
    try:
        import mlflow
        from mlflow.entities import AssessmentSource

        mlflow.log_feedback(
            trace_id=trace_id,
            name=name,
            value=value,
            rationale=rationale,
            source=AssessmentSource(source_type="HUMAN", source_id=source_id),
        )
        return True
    except Exception as exc:
        logger.warning("could not log %s on trace %s: %s", name, trace_id, exc)
        return False


def log_user_feedback(trace_id: str, up: bool, comment: str | None, source_id: str) -> bool:
    rationale = scrub_pii(comment) if comment else None
    return _log(trace_id, "user_rating", up, source_id, rationale)


def log_manager_decision(
    trace_id: str | None, approved: bool, approved_by: str | None, reason: str | None
) -> bool:
    if not trace_id:
        return False
    return _log(
        trace_id,
        "manager_approval",
        approved,
        approved_by or "manager",
        scrub_pii(reason) if reason else None,
    )


# Async entry points for request handlers. For a trace that is no longer active
# (every feedback or approval arrives after its request finished),
# ``mlflow.log_feedback`` is a synchronous REST call to the tracking store
# (mlflow/tracing/client.py, ``store.create_assessment``) with this project's
# 5 s timeout and 2 retries. Called directly from an ``async def`` route it
# would freeze every WebSocket for that long, so it runs in a worker thread.


async def alog_user_feedback(trace_id: str, up: bool, comment: str | None, source_id: str) -> bool:
    if not spans.enabled():
        return False
    return await asyncio.to_thread(
        log_user_feedback, trace_id=trace_id, up=up, comment=comment, source_id=source_id
    )


async def alog_manager_decision(
    trace_id: str | None, approved: bool, approved_by: str | None, reason: str | None
) -> bool:
    if not (trace_id and spans.enabled()):
        return False
    return await asyncio.to_thread(
        log_manager_decision,
        trace_id=trace_id,
        approved=approved,
        approved_by=approved_by,
        reason=reason,
    )
