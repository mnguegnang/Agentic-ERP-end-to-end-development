"""P7a: contextual chunk enrichment for dense and BM25 indexing (no LLM, no DB)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import asyncpg
import pytest
from app.rag import retriever
from app.rag.contextualizer import contextualize_chunk, contextualized_text

# ── what gets indexed ───────────────────────────────────────────────────────


def test_indexed_text_prepends_the_context() -> None:
    assert contextualized_text("Net 30 days.", "Payment terms of supplier 2.") == (
        "Payment terms of supplier 2.\n\nNet 30 days."
    )
    assert contextualized_text("Net 30 days.", None) == "Net 30 days."


@pytest.mark.asyncio
async def test_context_prompt_contains_document_and_chunk() -> None:
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="  Supplier 2 payment section. "))
    out = await contextualize_chunk(llm, document="FULL CONTRACT TEXT", chunk="Net 30 days.")
    assert out == "Supplier 2 payment section."
    prompt = llm.ainvoke.await_args.args[0][-1].content
    assert "FULL CONTRACT TEXT" in prompt and "Net 30 days." in prompt


# ── BM25 indexes the context too, but the chunk shown to users is unchanged ─


def _conn(*fetch_results: object) -> MagicMock:
    conn = MagicMock()
    conn.fetch = AsyncMock(side_effect=list(fetch_results))
    conn.close = AsyncMock()
    return conn


@pytest.mark.asyncio
async def test_bm25_tokens_include_context_prefix() -> None:
    def row(i: str, text: str, context: str | None) -> dict:
        return {
            "id": i,
            "chunk_text": text,
            "contract_id": 1,
            "supplier_id": 2,
            "context_prefix": context,
        }

    # 3 documents: with 2, a term in 1 of them has BM25 idf log(1.5/1.5) = 0 and
    # every score ties. The match is listed last so a tie cannot pass the test.
    rows = [
        row("1", "Liability is capped at the contract value", None),
        row("2", "Warranty lasts twelve months", None),
        row("3", "Net 30 days from invoice", "Payment terms of supplier Contoso"),
    ]
    with patch("app.rag.retriever.asyncpg.connect", AsyncMock(return_value=_conn(rows))):
        meta, index = await retriever._build_bm25_corpus(None, "postgresql://x")
    assert meta[2]["chunk_text"] == "Net 30 days from invoice"  # display text unchanged
    scores = index.get_scores(["contoso"])
    assert scores[2] > 0 and scores[0] == scores[1] == 0  # found only via the prefix
    assert retriever._bm25_search("contoso", meta, index, top_k=1)[0]["id"] == "3"


@pytest.mark.asyncio
async def test_bm25_falls_back_when_column_is_missing() -> None:
    legacy = [{"id": "1", "chunk_text": "Net 30 days.", "contract_id": 1, "supplier_id": 2}]
    conn = _conn(asyncpg.exceptions.UndefinedColumnError("context_prefix"), legacy)
    with patch("app.rag.retriever.asyncpg.connect", AsyncMock(return_value=conn)):
        meta, index = await retriever._build_bm25_corpus(None, "postgresql://x")
    assert index is not None and meta[0]["chunk_text"] == "Net 30 days."
    assert conn.fetch.await_count == 2


# ── the seeding pass upgrades existing chunks in place ──────────────────────


@pytest.mark.asyncio
async def test_contextualize_existing_updates_prefix_and_embedding(tmp_path) -> None:
    from app.rag.contextualizer import contextualize_existing

    doc = tmp_path / "c1.txt"
    doc.write_text("FULL CONTRACT 1")
    conn = MagicMock()
    conn.fetch = AsyncMock(
        return_value=[{"id": "u1", "chunk_text": "Net 30 days.", "contract_pdf_path": str(doc)}]
    )
    conn.execute = AsyncMock()
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="Payment terms of contract 1."))
    embed = MagicMock(return_value=[[0.1] * 4])

    n = await contextualize_existing(conn, llm, embed)

    assert n == 1
    embed.assert_called_once_with(["Payment terms of contract 1.\n\nNet 30 days."])
    sql, prefix, vector, chunk_id = conn.execute.await_args.args
    assert "context_prefix" in sql and prefix == "Payment terms of contract 1."
    assert chunk_id == "u1" and list(vector) == pytest.approx([0.1] * 4)
