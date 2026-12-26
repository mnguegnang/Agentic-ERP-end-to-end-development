"""Span coverage of deterministic work and end-to-end redaction (blueprint WP4, A2, A4).

Real temp MLflow store. The CRAG pipeline runs for real down to its I/O
(embedder, pgvector, BM25 corpus, reranker model and LLM relevance labels are
faked), so the CRAG spans are opened by production code, not by the fakes.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

mlflow = pytest.importorskip("mlflow")

from app.observability import redaction  # noqa: E402
from app.rag import retriever  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from tests.integration.test_mlflow_request_traces import _ask, _cache  # noqa: E402
from tests.integration.test_mlflow_trace_contract import (  # noqa: E402
    _llm,
    _patched,
    _traces,
)

pytestmark = pytest.mark.mlflow

_DOCS = [
    {
        "id": "11",
        "chunk_text": "Late delivery penalty: 2% per week.",
        "contract_id": 7,
        "supplier_id": 3,
        "score": 0.9,
    },
    {
        "id": "12",
        "chunk_text": "Force majeure excludes strikes.",
        "contract_id": 7,
        "supplier_id": 3,
        "score": 0.8,
    },
]


def _crag_io() -> list[Any]:
    """Fake only the I/O under retrieve_and_evaluate; keep its control flow real."""
    embedder = MagicMock()
    embedder.encode.return_value = np.ones(4, dtype=np.float32)
    meta = [dict(d) for d in _DOCS]
    index = BM25Okapi([d["chunk_text"].lower().split() for d in meta])
    return [
        patch(
            "app.agents.contract_agent.retrieve_and_evaluate", new=retriever.retrieve_and_evaluate
        ),
        patch.object(retriever, "_get_embedder", return_value=embedder),
        patch.object(
            retriever, "_pgvector_search", new=AsyncMock(return_value=[dict(d) for d in _DOCS])
        ),
        patch.object(retriever, "_load_bm25_corpus", new=AsyncMock(return_value=(meta, index))),
        patch.object(retriever, "rerank", side_effect=lambda q, docs, k: docs[:k]),
        patch.object(
            retriever,
            "evaluate_relevance_batch",
            new=AsyncMock(return_value=["correct", "incorrect"]),
        ),
    ]


def _names(trace: Any) -> dict[str, Any]:
    return {s.name: s for s in trace.data.spans}


def _assert_one_retriever_and_unique_llm(trace: Any) -> None:
    retrievers = [s.name for s in trace.data.spans if s.span_type == "RETRIEVER"]
    assert retrievers == ["synthesis_context"], retrievers
    llm = [s.span_id for s in trace.data.spans if s.span_type in ("CHAT_MODEL", "LLM")]
    assert len(llm) == len(set(llm)) >= 1


@pytest.mark.asyncio
async def test_contract_path_spans(tracing: str) -> None:
    with _patched(_llm("contract_query")):
        stack = [p.start() for p in _crag_io()]
        try:
            await _ask("What is the late delivery penalty?", "req-crag")
        finally:
            patch.stopall()
    assert stack

    (trace,) = _traces(tracing)
    spans = _names(trace)
    expected = {
        "semantic_cache.lookup": "TOOL",
        "crag.retrieve": "TOOL",
        "crag.dense_search": "TOOL",
        "crag.bm25_search": "TOOL",
        "crag.rrf": "TASK",
        "crag.rerank": "RERANKER",
        "crag.relevance_gate": "EVALUATOR",
    }
    for name, span_type in expected.items():
        assert name in spans, f"{name} missing: {sorted(spans)}"
        assert spans[name].span_type == span_type, name
    for child in (
        "crag.dense_search",
        "crag.bm25_search",
        "crag.rrf",
        "crag.rerank",
        "crag.relevance_gate",
    ):
        assert _ancestor_names(trace, spans[child]) >= {"crag.retrieve"}, child

    kept = spans["crag.retrieve"].outputs
    assert [d["metadata"]["doc_uri"] for d in kept] == ["contract:7#chunk:11"]
    assert kept[0]["page_content"] == _DOCS[0]["chunk_text"]
    assert spans["crag.retrieve"].attributes["crag.evaluation"] == "correct"
    assert spans["crag.relevance_gate"].outputs == {"11": "correct", "12": "incorrect"}
    assert "chunk_text" not in json.dumps(spans["crag.dense_search"].outputs)
    assert spans["semantic_cache.lookup"].outputs == {"hit": False}
    _assert_one_retriever_and_unique_llm(trace)


@pytest.mark.asyncio
async def test_kg_path_spans(tracing: str) -> None:
    rows = [{"name": "Component X", "label": "Component", "score": 3.2, "element_id": "4:x:1"}]
    traversal = [{"start": "Gear", "relation": "SUPPLIED_BY", "end": "Acme", "depth": 1}]
    with (
        _patched(_llm("kg_query")),
        patch("app.agents.kg_agent.execute_read", new=AsyncMock(side_effect=[rows, traversal] * 4)),
    ):
        await _ask("Who supplies gears?", "req-kg")

    (trace,) = _traces(tracing)
    spans = _names(trace)
    assert spans["kg.resolve_entity"].span_type == "TOOL"
    assert spans["kg.resolve_entity"].inputs == {"name": "Component X"}
    assert spans["kg.traverse"].span_type == "TOOL"
    assert spans["kg.traverse"].outputs["row_count"] == 1
    _assert_one_retriever_and_unique_llm(trace)


@pytest.mark.asyncio
async def test_solver_span_is_capped(tracing: str) -> None:
    big = {"status": "OPTIMAL", "total_cost": 250.0, "flows": list(range(500))}

    def solve_mcnf(**kwargs: Any) -> dict:  # a real function, as in production
        return big

    with _patched(_llm("mcnf_solve")), patch("app.agents.orchestrator.solve_mcnf", new=solve_mcnf):
        await _ask("Route 50 units at unit cost 5 and least cost.", "req-s")

    (trace,) = _traces(tracing)
    spans = {s.name: s for s in trace.data.spans if s.name.startswith("solver.")}
    assert list(spans) == ["solver.solve_mcnf"], list(spans)
    span = spans["solver.solve_mcnf"]
    assert span.span_type == "TOOL"
    assert span.attributes["solver.status"] == "OPTIMAL"
    assert span.outputs["status"] == "OPTIMAL"
    assert span.outputs["total_cost"] == 250.0
    assert len(span.outputs["flows"]) == 20
    assert span.outputs["flows_omitted"] == 480


@pytest.mark.asyncio
async def test_cache_hit_records_level(tracing: str) -> None:
    cached = {"role": "assistant", "content": "cached", "intent": "kg_query"}
    await _ask("Who supplies gears?", "req-hit", cache=_cache(hit=cached))
    (trace,) = _traces(tracing)
    assert _names(trace)["semantic_cache.lookup"].outputs == {"hit": True}


@pytest.mark.asyncio
async def test_secrets_and_pii_never_persist(tracing: str) -> None:
    secret = "fake-runtime-secret-for-trace-test"  # noqa: S105
    redaction.set_secrets([secret])
    try:
        with _patched(_llm("kg_query")):
            await _ask(f"Mail buyer@acme.com, SSN 123-45-6789, key {secret}", "req-pii")
    finally:
        redaction.set_secrets([])

    (trace,) = _traces(tracing)
    dumped = json.dumps([s.to_dict() for s in trace.data.spans], default=str)
    for leaked in ("buyer@acme.com", "123-45-6789", secret):
        assert leaked not in dumped, leaked


def _ancestor_names(trace: Any, span: Any) -> set[str]:
    by_id = {s.span_id: s for s in trace.data.spans}
    out: set[str] = set()
    parent = span.parent_id
    while parent in by_id:
        out.add(by_id[parent].name)
        parent = by_id[parent].parent_id
    return out
