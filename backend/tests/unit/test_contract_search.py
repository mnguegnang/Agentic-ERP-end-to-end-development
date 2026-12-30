"""Contract search on the project's own contracts (keyword search, filter, reranker)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from app.agents import contract_agent
from app.rag import reranker, retriever
from app.rag.chunker import split_contract
from app.rag.contract_context import tokenize
from app.rag.retriever import CRAGResult, named_supplier
from rank_bm25 import BM25Okapi

_CONTRACTS = Path(__file__).parents[3] / "data" / "contracts"
_NAMES = {1: "TQ-Electronics GmbH", 2: "Pacific Metals Ltd", 3: "Pacific Metals Europe Ltd"}


@pytest.mark.parametrize(
    ("question", "supplier"),
    [
        ("What are the payment terms for TQ-Electronics GmbH?", 1),
        ("payment terms of tq-electronics", 1),
        ("When does the Pacific Metals Europe Ltd contract expire?", 3),
        ("Compare TQ-Electronics GmbH and Pacific Metals Ltd", None),
        ("What are our usual payment terms?", None),
        ("Does TQ-ElectronicsX deliver?", None),
    ],
)
def test_named_supplier(question: str, supplier: int | None) -> None:
    assert named_supplier(question, _NAMES) == supplier


@pytest.mark.asyncio
async def test_agent_searches_only_the_named_suppliers_contracts() -> None:
    search = AsyncMock(
        return_value=CRAGResult(
            documents=[{"chunk_text": "x", "supplier_id": 1}], evaluation="correct"
        )
    )
    with (
        patch.object(contract_agent, "supplier_names", new=AsyncMock(return_value=_NAMES)),
        patch.object(contract_agent, "retrieve_and_evaluate", new=search),
    ):
        state = await contract_agent.contract_agent_node(
            {"messages": [{"role": "user", "content": "Payment terms for TQ-Electronics?"}]}  # type: ignore[typeddict-item]
        )
    assert search.await_args.kwargs["supplier_id"] == 1
    assert state["rag_documents"][0]["supplier_name"] == "TQ-Electronics GmbH"


def test_keyword_search_ranks_the_matching_passage_first() -> None:
    passages = split_contract((_CONTRACTS / "contract_01.txt").read_text(encoding="utf-8"))
    chunks = [p.text for p in passages]
    meta = [{"id": str(i), "chunk_text": c} for i, c in enumerate(chunks)]
    index = BM25Okapi([tokenize(c) for c in chunks])
    hits = retriever._bm25_search("force majeure event", meta, index, top_k=1)
    assert "FORCE MAJEURE" in hits[0]["chunk_text"]


def _word_overlap_model() -> MagicMock:
    model = MagicMock()
    model.predict.side_effect = lambda pairs: [
        len(set(q.lower().split()) & set(d.lower().split())) for q, d in pairs
    ]
    return model


def test_reranker_returns_the_best_passages_and_reads_the_context() -> None:
    docs = [
        {"id": "off", "chunk_text": "holiday calendar"},
        {"id": "plain", "chunk_text": "payment due"},
        {"id": "ctx", "chunk_text": "payment due", "context_prefix": "terms for acme"},
    ]
    with patch.object(reranker, "get_reranker", return_value=_word_overlap_model()):
        ranked = reranker.rerank("payment terms for acme", docs, 2)
    assert [d["id"] for d in ranked] == ["ctx", "plain"]


@pytest.mark.asyncio
async def test_irrelevant_passages_are_dropped() -> None:
    labels = AsyncMock(return_value=["incorrect", "correct"])
    with patch.object(retriever, "evaluate_relevance_batch", new=labels):
        result = await retriever._evaluate_documents("q", [{"id": "a"}, {"id": "b"}])
    assert result is not None
    assert [d["id"] for d in result.documents] == ["b"]
