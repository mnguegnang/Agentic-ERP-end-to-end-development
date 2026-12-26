import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.api.routes_approve import router as approve_router
from app.api.routes_chat import router as chat_router
from app.api.routes_feedback import router as feedback_router
from app.api.routes_health import router as health_router
from app.api.routes_login import router as login_router
from app.config import get_settings
from app.kg.client import init_kg_schema
from app.observability.mlflow_setup import flush_traces, init_mlflow_tracing
from app.security import log_redaction
from app.security.jwt_auth import check_secret

logger = logging.getLogger(__name__)


def _log_mlflow_init_failure(task: asyncio.Task[bool]) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning("MLflow tracing could not be enabled: %s", task.exception())


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Refuse to serve with a token secret that is published in the repository.
    check_secret(get_settings().jwt_secret_key)
    log_redaction.install()
    # Opt-in (MLFLOW_TRACKING_URI). Runs off the event loop and is not awaited,
    # so a slow or absent tracking server never delays or blocks startup.
    mlflow_init = asyncio.create_task(asyncio.to_thread(init_mlflow_tracing))
    mlflow_init.add_done_callback(_log_mlflow_init_failure)
    # KG schema sync (entity index + live relation types): also not awaited, so
    # an unreachable Neo4j cannot delay start-up; the static whitelist applies
    # until it finishes.
    kg_init = asyncio.create_task(init_kg_schema())
    yield
    kg_init.cancel()
    # Export traces still queued by async logging (bounded; MLflow blueprint WP5).
    await flush_traces(timeout_s=5.0)


app = FastAPI(
    title="Agentic ERP Supply Chain Copilot",
    description=(
        "Multi-agent LLM + deterministic OR solvers for supply-chain decision intelligence."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://erp.131-189-252-158.nip.io",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, tags=["health"])
app.include_router(login_router)
app.include_router(chat_router, tags=["chat"])
app.include_router(approve_router)
app.include_router(feedback_router)


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")
