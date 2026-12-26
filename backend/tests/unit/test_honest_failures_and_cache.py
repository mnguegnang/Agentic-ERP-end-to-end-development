"""An outage is never presented as a fact, and a cached answer never replaces
a control or answers a different question (review 2026-12-26).
"""

from __future__ import annotations

import logging
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from app.agents import contract_agent, kg_agent, orchestrator
from app.api import routes_chat
from app.api.schemas import (
    EntityExtractionResult,
    IntentClassification,
    RelationSelectionResult,
    SolveMcnfInput,
)
from app.cache.semantic_cache import _tokens_compatible
from app.kg import client as kg_client
from app.rag import retriever
from app.security.jwt_auth import create_access_token
from app.security.log_redaction import RedactTokens
from fastapi import FastAPI
from starlette.testclient import TestClient


def _intent(name: str) -> AsyncMock:
    return AsyncMock(
        return_value=IntentClassification(
            intent=name, intent_confidence=0.95, ddd_context="visibility", reasoning="t"
        )
    )


def _capture(answer: str = "ok") -> tuple[MagicMock, list[str]]:
    seen: list[str] = []

    async def ainvoke(messages: list) -> MagicMock:
        seen.append(str(messages[-1].content))
        return MagicMock(content=answer)

    return MagicMock(ainvoke=ainvoke), seen


# ── cache ──────────────────────────────────────────────────────────────────


class _MemoryCache:
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], dict] = {}

    async def get(self, query: str, scope: Any) -> dict | None:
        return self.data.get((scope.key, query))

    async def set(self, query: str, value: dict, scope: Any) -> None:
        self.data[(scope.key, query)] = value


def test_cache_does_not_bypass_the_running_total() -> None:
    """A plan of 8,000 served from the cache was never added to the user's total."""
    params = SolveMcnfInput.model_validate(
        {
            "nodes": ["A", "B"],
            "arcs": [{"from": "A", "to": "B", "capacity": 9000, "cost_per_unit": 2}],
            "commodities": [{"source": "A", "sink": "B", "demand": 4000}],
        }
    )
    llm, _ = _capture("Plan ready.")
    app = FastAPI()
    app.include_router(routes_chat.router)
    orchestrator._GRAPH = None

    def ask(user: str, text: str) -> bool:
        token = create_access_token(user, "analyst", "acme")
        with TestClient(app).websocket_connect(f"/ws/chat?token={token}") as ws:
            ws.send_json({"role": "user", "content": text})
            held = bool(ws.receive_json()["human_approval_required"])
            time.sleep(0.05)  # the answer is cached after it is sent
            return held

    with (
        patch.object(routes_chat, "get_semantic_cache", return_value=_MemoryCache()),
        patch.object(orchestrator, "llm_classify_intent", new=_intent("mcnf_solve")),
        patch.object(orchestrator, "_make_llm", return_value=llm),
        patch.object(orchestrator, "_extract_mcnf_params", new=AsyncMock(return_value=params)),
        patch.object(orchestrator, "_get_redis", side_effect=ConnectionError("no Redis")),
    ):
        assert ask("bob", "bob's order, unit cost 2") is False  # bob: 8,000
        assert ask("alice", "alice's order, unit cost 2") is False  # alice: 8,000
        assert ask("bob", "alice's order, unit cost 2") is True  # bob: 16,000


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Show contracts expiring before June", "Show contracts expiring after June"),
        (
            "Can we terminate the contract with cause?",
            "Can we terminate the contract without cause?",
        ),
        ("Which suppliers can deliver?", "Which suppliers can't deliver?"),
        ("Machine 1 for 3 hours, machine 2 for 5", "Machine 1 for 5 hours, machine 2 for 3"),
    ],
)
def test_opposite_questions_do_not_share_an_answer(a: str, b: str) -> None:
    assert not _tokens_compatible(a, b)


def test_paraphrase_still_shares_an_answer() -> None:
    assert _tokens_compatible("What are the payment terms?", "Tell me the payment terms")


# ── knowledge graph ────────────────────────────────────────────────────────


async def _ask_graph(entities: list[str], **extra: Any) -> tuple[Any, str]:
    llm, seen = _capture()
    orchestrator._GRAPH = None
    extraction = EntityExtractionResult(entities=entities, entity_types=["Supplier"])
    relations = RelationSelectionResult(relation_path=["PROVIDES"], reasoning="t")
    with (
        patch.object(orchestrator, "llm_classify_intent", new=_intent("kg_query")),
        patch.object(orchestrator, "_make_llm", return_value=llm),
        patch.object(kg_agent, "_extract_entities", new=AsyncMock(return_value=extraction)),
        patch.object(kg_agent, "_select_relations", new=AsyncMock(return_value=relations)),
        patch.object(extra.pop("target"), extra.pop("attribute"), new=extra.pop("new")),
    ):
        return await orchestrator.run_orchestrator("q"), seen[-1]


@pytest.mark.asyncio
async def test_unreachable_graph_is_not_reported_as_a_missing_supplier() -> None:
    down = AsyncMock(side_effect=OSError("neo4j down"))
    answer, context = await _ask_graph(
        ["TQ-Electronics GmbH"], target=kg_client, attribute="get_driver", new=down
    )
    assert "no entry named" not in context
    assert "could not be reached" in context
    assert answer.error == "kg_unavailable"
    assert not routes_chat._is_cacheable(answer)


async def _two_suppliers(cypher: str, **params: Any) -> list[dict]:
    if "seed_element_id" not in params:
        name = params["term"]
        return [{"element_id": name, "name": name, "label": "Supplier", "score": 1.0}]
    seed = params["seed_element_id"]
    return [{"from_name": seed, "rel_type": "PROVIDES", "to_name": f"part of {seed}"}]


@pytest.mark.asyncio
async def test_every_named_entity_is_looked_up() -> None:
    answer, context = await _ask_graph(
        ["Alpha Steel", "Beta Plastics"],
        target=kg_agent,
        attribute="execute_read",
        new=_two_suppliers,
    )
    assert "part of Alpha Steel" in context
    assert "part of Beta Plastics" in context
    assert answer.kg_subgraph["seed_entity"] == "Alpha Steel"


# ── contracts ──────────────────────────────────────────────────────────────


async def _ask_contract(*patches: Any) -> tuple[Any, list[str]]:
    llm, seen = _capture("Payment terms are usually net thirty days.")
    orchestrator._GRAPH = None
    with (
        patch.object(orchestrator, "llm_classify_intent", new=_intent("contract_query")),
        patch.object(orchestrator, "_make_llm", return_value=llm),
    ):
        for p in patches:
            p.start()
        try:
            return await orchestrator.run_orchestrator("What are the payment terms?"), seen
        finally:
            for p in patches:
                p.stop()


@pytest.mark.asyncio
async def test_unreachable_contract_store_gives_no_contract_terms() -> None:
    embedder = MagicMock()
    embedder.encode.return_value.tolist.return_value = [0.0] * 1024
    retriever.invalidate_bm25_cache()
    answer, prompts = await _ask_contract(
        patch.object(retriever, "_SUPPLIER_CACHE", None),
        patch.object(retriever, "_get_embedder", return_value=embedder),
        patch.object(
            retriever.asyncpg, "connect", new=AsyncMock(side_effect=OSError("postgres down"))
        ),
    )
    assert prompts == []  # the model was not asked to answer without a source
    assert "could not be searched" in answer.content
    assert answer.error == "contract_search_unavailable"
    assert not routes_chat._is_cacheable(answer)


@pytest.mark.asyncio
async def test_no_relevant_passage_is_said_plainly() -> None:
    nothing = retriever.CRAGResult(documents=[], evaluation="incorrect", fallback="no_answer")
    answer, prompts = await _ask_contract(
        patch.object(contract_agent, "supplier_names", new=AsyncMock(return_value={})),
        patch.object(contract_agent, "retrieve_and_evaluate", new=AsyncMock(return_value=nothing)),
    )
    assert prompts == []
    assert "found no contract passage" in answer.content
    assert answer.error is None


# ── logs ───────────────────────────────────────────────────────────────────


def test_login_token_is_masked_in_the_access_log() -> None:
    record = logging.LogRecord(
        "uvicorn.error",
        logging.INFO,
        __file__,
        1,
        '%s - "WebSocket %s" [accepted]',
        ("127.0.0.1", "/ws/chat?token=abc.def.ghi"),
        None,
    )
    assert RedactTokens().filter(record) is True
    assert "abc.def.ghi" not in record.getMessage()
    assert "/ws/chat?token=" in record.getMessage()
