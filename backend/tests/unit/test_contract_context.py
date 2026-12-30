"""Which contracts a question is about, and what a passage is labelled with."""

from __future__ import annotations

import datetime as dt
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from app.rag import evaluator, retriever
from app.rag.contract_context import (
    REGISTER_ID,
    add_amendments,
    asks_for_list,
    indexed_text,
    list_passages,
    named_suppliers,
    passage_label,
    search_groups,
    status_text,
    tokenize,
    without_names,
)
from rank_bm25 import BM25Okapi

_TODAY = dt.date(2026, 12, 26)
_NAMES = {1: "TQ-Electronics GmbH", 2: "Pacific Metals Ltd", 3: "Pacific Metals Europe Ltd"}


def _row(cid: int, number: str, supplier: int = 1, section: str = "4", **kw: object) -> dict:
    return {
        "id": f"{number}/{section}",
        "contract_id": cid,
        "contract_number": number,
        "contract_type": "supply",
        "subject": "bearings",
        "supplier_id": supplier,
        "supplier_name": _NAMES[supplier],
        "effective_date": "2024-01-01",
        "expiry_date": "2028-12-31",
        "terminated_on": None,
        "parent_number": None,
        "section": section,
        "section_title": "Payment terms",
        "chunk_text": f"text of {number}",
        **kw,
    }


_OLD = _row(1, "SA-001", effective_date="2021-01-01", expiry_date="2023-12-31")
_NOW = _row(2, "SA-002")
_ENDED = _row(3, "SA-003", terminated_on="2025-05-01")
_NEXT = _row(4, "SA-004", effective_date="2028-01-01", expiry_date="2030-12-31")
_OTHER = _row(5, "SA-005", supplier=2)
_A1 = _row(6, "SA-002-A1", parent_number="SA-002", effective_date="2025-01-01")
_A2 = _row(7, "SA-002-A2", parent_number="SA-002", effective_date="2026-01-01")
_CORPUS = [_OLD, _NOW, _ENDED, _NEXT, _OTHER, _A1, _A2]


def test_tokens_ignore_punctuation_and_keep_decimals() -> None:
    assert tokenize("Contract No. 0021, SA-022: 1.5% (USD 1,000)") == [
        *("contract", "no", "0021", "sa", "022", "1.5", "usd", "1,000"),
    ]


def test_label_names_contract_supplier_dates_and_section() -> None:
    assert passage_label(_NOW) == (
        "Contract SA-002 with TQ-Electronics GmbH (supplier 1), supply agreement, subject "
        "bearings, dated 2024-01-01 to 2028-12-31. Section 4: Payment terms."
    )
    assert passage_label(_A1).startswith("Amendment SA-002-A1 to contract SA-002 with TQ-")
    assert passage_label({"chunk_text": "x"}) == ""
    assert indexed_text({**_NOW, "context_prefix": "ctx"}) == (
        f"{passage_label(_NOW)}\n\nctx\n\ntext of SA-002"
    )


@pytest.mark.parametrize(
    ("row", "status"),
    [
        (_NOW, "In force."),
        (_OLD, "Not in force: expired on 2023-12-31."),
        (_ENDED, "Not in force: terminated on 2025-05-01."),
        (_NEXT, "Not in force yet: starts on 2028-01-01."),
        (
            {**_A1, "superseded_by": "SA-002-A2"},
            "No longer applies: replaced by amendment SA-002-A2.",
        ),
        (
            {**_NOW, "superseded_by": "SA-002-A2"},
            "In force, but this section was changed by amendment SA-002-A2, which prevails.",
        ),
        ({"chunk_text": "x"}, ""),
    ],
)
def test_status(row: dict, status: str) -> None:
    assert status_text(row, _TODAY) == status


@pytest.mark.parametrize(
    ("query", "ids"),
    [
        ("payment terms for supplier 2?", {2}),
        ("payment terms for supplier #3", {3}),
        ("supplier 99", set()),
        ("Compare tq-electronics with Pacific Metals Ltd", {1, 2}),
        ("Compare Pacific Metals Ltd and Pacific Metals Europe Ltd", {2, 3}),
        ("Pacific Metals Europe contract", {3}),
    ],
)
def test_named_suppliers(query: str, ids: set[int]) -> None:
    assert named_suppliers(query, _NAMES) == ids


@pytest.mark.parametrize(
    ("query", "groups"),
    [
        ("What are the payment terms?", [{2, 5, 6, 7}]),
        ("What was the payment term in 2022?", [{1, 2, 3, 4, 5, 6, 7}]),
        ("Which contracts are expired?", [{1, 2, 3, 4, 5, 6, 7}]),
        ("Payment terms of contract SA-002?", [{2, 6, 7}]),
        ("payment terms of sa-001?", [{1}]),
        ("What does SA-002-A1 change?", [{6}]),
        ("Compare SA-001 with SA-005", [{1}, {5}]),
        ("Payment terms of TQ-Electronics?", [{2, 6, 7}]),
        ("Compare TQ-Electronics and Pacific Metals Ltd", [{2, 6, 7}, {5}]),
        ("Payment terms of SA-999?", [{2, 5, 6, 7}]),
    ],
)
def test_search_groups(query: str, groups: list[set[int]]) -> None:
    assert search_groups(query, _CORPUS, _TODAY) == groups


def test_type_and_subject_narrow_the_search() -> None:
    nda = _row(8, "NDA-001", contract_type="nda", subject="confidential information")
    seals = _row(9, "SA-009", subject="seals")
    corpus = [_NOW, nda, seals]
    assert search_groups("our NDA with TQ-Electronics", corpus, _TODAY) == [{8}]
    assert search_groups("our agreement for seals", corpus, _TODAY) == [{9}]
    assert search_groups("our quality agreement for tires", corpus, _TODAY) == [{2, 8, 9}]


def test_names_are_removed_from_one_side_of_a_comparison() -> None:
    query = "Compare SA-002 with TQ-Electronics GmbH and pacific metals for bearings: notice?"
    assert without_names(query, _CORPUS) == "Compare with and for : notice?"


@pytest.mark.parametrize(
    ("query", "is_list"),
    [
        ("Which of our supply agreements are expired?", True),
        ("How many contracts contain a warranty clause?", True),
        ("Do we have any agreements that ran out?", True),
        ("What is the payment term in our agreement with X?", False),
        ("Which law governs contract SA-002?", False),
    ],
)
def test_asks_for_list(query: str, is_list: bool) -> None:
    assert asks_for_list(query) is is_list


def test_register_lists_every_contract_with_its_status_and_clause() -> None:
    corpus = [
        *_CORPUS,
        _row(2, "SA-002", section="13", section_title="Warranty"),
        _row(10, "SA-010", section="13", section_title="Warranty"),
    ]
    register, *clauses = list_passages("which TQ-Electronics contracts?", [_NOW], corpus, _TODAY)
    text = register["chunk_text"]
    assert register["id"] == REGISTER_ID and "SA-005" not in text
    line = "SA-001, supply agreement, TQ-Electronics GmbH, bearings, 2021-01-01 to 2023-12-31. "
    assert line + "Not in force: expired on 2023-12-31." in text
    assert "Contracts in force: 4." in text and "Contracts not in force: 3." in text
    assert (
        'Contracts not in force with a section "Payment terms": 3 (SA-001, SA-003, SA-004)' in text
    )
    assert [c["contract_number"] for c in clauses[:3]] == ["SA-002", "SA-002-A1", "SA-002-A2"]
    assert len(clauses) == 6 and all(c["section"] == "4" for c in clauses)


def test_register_is_skipped_for_data_without_contract_numbers() -> None:
    plain = [{"id": "1", "contract_id": 1, "chunk_text": "x"}]
    assert list_passages("which contracts?", plain, plain, _TODAY) == plain


def test_search_groups_never_ends_up_empty() -> None:
    assert search_groups("payment terms?", [_OLD], _TODAY) == [{1}]
    assert search_groups("payment terms?", [{"id": "1", "contract_id": 1}], _TODAY) == [None]
    four = [_row(i, f"SA-00{i}") for i in range(1, 5)]
    assert search_groups("SA-001 SA-002 SA-003 SA-004", four, _TODAY) == [{1, 2, 3, 4}]


def test_the_latest_amendment_is_added_to_the_clause_it_changed() -> None:
    out = add_amendments([_NOW], _CORPUS, _TODAY)
    assert [(d["contract_number"], d.get("superseded_by")) for d in out] == [
        ("SA-002", "SA-002-A2"),
        ("SA-002-A2", None),
    ]


def test_amendments_leave_other_passages_alone() -> None:
    warranty = _row(2, "SA-002", section="13")
    assert add_amendments([warranty, _OTHER], _CORPUS, _TODAY) == [warranty, _OTHER]
    # Already retrieved: marked, not repeated. Not in effect yet: ignored.
    both = add_amendments([_A2, _A1], _CORPUS, _TODAY)
    assert [(d["contract_number"], d.get("superseded_by")) for d in both] == [
        ("SA-002-A2", None),
        ("SA-002-A1", "SA-002-A2"),
    ]
    assert add_amendments([_NOW], _CORPUS, dt.date(2024, 6, 1)) == [_NOW]


# ── the search uses all of it ──────────────────────────────────────────────


@pytest.fixture
def search() -> object:
    """``_hybrid_retrieve`` on ``_CORPUS``, with an embedding search that finds nothing."""
    index = BM25Okapi([tokenize(indexed_text(r)) for r in _CORPUS])
    dense = AsyncMock(return_value=[])
    encoded = MagicMock(tolist=MagicMock(return_value=[0.0]))
    with (
        patch.object(
            retriever, "_get_embedder", return_value=MagicMock(encode=lambda *a, **k: encoded)
        ),
        patch.object(retriever, "_load_bm25_corpus", AsyncMock(return_value=(_CORPUS, index))),
        patch.object(retriever, "_pgvector_search", dense),
        patch.object(retriever, "rerank", side_effect=lambda q, docs, k: docs[:k]),
        patch.object(retriever, "get_settings", return_value=MagicMock(rag_config={})),
    ):
        yield dense


@pytest.mark.asyncio
async def test_expired_contracts_are_not_searched(search: AsyncMock) -> None:
    docs = await retriever._hybrid_retrieve("payment terms of TQ-Electronics", None, 5)
    assert {d["contract_number"] for d in docs or []} == {"SA-002", "SA-002-A1", "SA-002-A2"}
    assert search.await_args.args[-1] == {2, 6, 7}
    assert docs and docs[0]["label"].startswith(("Contract SA-002", "Amendment SA-002"))


@pytest.mark.asyncio
async def test_a_comparison_gets_passages_of_both_sides(search: AsyncMock) -> None:
    docs = await retriever._hybrid_retrieve("Compare SA-001 with SA-005", None, 1)
    assert [d["contract_number"] for d in docs or []] == ["SA-001", "SA-005"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "searched"),
    [
        ("Compare SA-001 with SA-005: notice period?", "Compare with : notice period?"),
        ("Notice period of SA-001?", "Notice period of SA-001?"),
    ],
)
async def test_only_a_comparison_is_searched_without_the_names(
    search: AsyncMock, query: str, searched: str
) -> None:
    with patch.object(retriever, "rerank", side_effect=lambda q, docs, k: docs[:k]) as rerank:
        await retriever._hybrid_retrieve(query, None, 1)
    assert {call.args[0] for call in rerank.call_args_list} == {searched}


@pytest.mark.asyncio
async def test_the_search_returns_a_changed_clause_with_its_amendment(search: AsyncMock) -> None:
    with patch.object(retriever, "rerank", return_value=[dict(_NOW)]):
        docs = await retriever._hybrid_retrieve("payment terms of SA-002", None, 1)
    assert [d["contract_number"] for d in docs or []] == ["SA-002", "SA-002-A2"]
    assert docs and "which prevails" in docs[0]["status"] and docs[1]["status"] == "In force."


@pytest.mark.asyncio
async def test_a_list_question_gets_the_register_and_keeps_it(search: AsyncMock) -> None:
    query = "Which agreements with TQ-Electronics have ended?"
    docs = await retriever._hybrid_retrieve(query, 1, 5)
    assert docs and docs[0]["id"] == REGISTER_ID and "SA-003" in docs[0]["chunk_text"]
    labels = AsyncMock(return_value=["incorrect"] * len(docs))
    with patch.object(retriever, "evaluate_relevance_batch", labels):
        result = await retriever._evaluate_documents(query, docs)
    assert result is not None and [d["id"] for d in result.documents] == [REGISTER_ID]


def test_the_relevance_check_reads_the_label_and_status() -> None:
    doc = {"chunk_text": "Net 30.", "label": "Contract SA-002.", "status": "In force."}
    assert evaluator._with_source(doc) == "(Contract SA-002. In force.) Net 30."
    assert evaluator._with_source({"chunk_text": "Net 30."}) == "Net 30."
