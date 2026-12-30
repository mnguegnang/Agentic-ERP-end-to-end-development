"""What reaches the answering model: contract passages, graph facts, honest claims.

Evaluation 2026-12-23: with perfect retrieval, only 100 of 380 contract answers
and 41 of 54 graph answers were in the prompt (K5, K6).
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from app.agents import kg_agent, orchestrator
from app.agents.answer_checks import contradictions
from app.rag.chunker import split_contract

_CONTRACTS = sorted((Path(__file__).parents[3] / "data" / "contracts").glob("*.txt"))

#: One phrase per contract section that a user would ask for.
_FACTS = {
    "payment terms": r"Invoices fall due fifteen \(15\) days after they are issued",
    "liability exceptions": r"gross negligence or wilful misconduct",
    "termination notice": r"without cause shall give sixty \(60\) days written notice",
    "force majeure": r"SECTION 18 — FORCE MAJEURE",
    "audits": r"up to two \(2\) times per calendar year",
}


async def _prompt(**state: object) -> str:
    """Text sent to the synthesis model for ``state``."""
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="ok"))
    with (
        patch.object(orchestrator, "_make_llm", return_value=llm),
        patch.object(orchestrator, "with_quota_fallback", side_effect=lambda x, **_: x),
    ):
        await orchestrator.synthesize_response(
            {"messages": [{"role": "user", "content": "q"}], **state}  # type: ignore[typeddict-item]
        )
    return str(llm.ainvoke.call_args_list[0].args[0][-1].content)


@pytest.mark.asyncio
@pytest.mark.parametrize("fact", sorted(_FACTS))
async def test_contract_fact_reaches_the_model_whatever_its_rank(fact: str) -> None:
    chunks = [p.text for p in split_contract(_CONTRACTS[0].read_text(encoding="utf-8"))]
    answer, *_ = [c for c in chunks if re.search(_FACTS[fact], c)]
    others = [c for c in chunks if c != answer]
    docs = [{"chunk_text": c, "supplier_name": "TQ"} for c in [others[0], answer]]
    prompt = await _prompt(rag_documents=docs, rag_evaluation="correct")
    assert re.search(_FACTS[fact], prompt)
    assert "supplier TQ" in prompt


@pytest.mark.asyncio
async def test_personal_data_in_a_passage_is_masked() -> None:
    docs = [{"chunk_text": "Contact jane.doe@example.com about invoices."}]
    prompt = await _prompt(rag_documents=docs, rag_evaluation="correct")
    assert "jane.doe" not in prompt
    assert "about invoices" in prompt


@pytest.mark.asyncio
async def test_every_graph_fact_is_sent_with_its_relation() -> None:
    paths = [
        {
            "from_label": "Supplier",
            "from_name": f"S{i}",
            "rel_type": "PROVIDES",
            "to_label": "Component",
            "to_name": "Gear",
        }
        for i in range(12)
    ]
    prompt = await _prompt(kg_subgraph={"nodes": [{"id": "Gear"}], "paths": paths})
    for i in range(12):
        assert f"Supplier S{i} PROVIDES Component Gear" in prompt


@pytest.mark.parametrize(
    ("asked", "name", "same"),
    [
        ("ZZ-Nonexistent Ltd", "Pacific Metals Ltd", False),
        ("Component X", "Gear", False),
        ("TQ-Electronics", "TQ-Electronics GmbH", True),
        ("bearings", "Ball Bearing 6204", True),
    ],
)
def test_entity_match_needs_every_significant_word(asked: str, name: str, same: bool) -> None:
    assert kg_agent.matches_entity(asked, name) is same


def _kg_patches(candidates: list[dict], traverse: AsyncMock, entity: str) -> list:
    return [
        patch.object(
            kg_agent,
            "_extract_entities",
            new=AsyncMock(return_value=MagicMock(entities=[entity])),
        ),
        patch.object(
            kg_agent,
            "_select_relations",
            new=AsyncMock(return_value=MagicMock(relation_path=["PROVIDES"])),
        ),
        patch.object(kg_agent, "resolve_entity", new=AsyncMock(return_value=candidates)),
        patch.object(kg_agent, "_traverse", new=traverse),
    ]


async def _run_kg(candidates: list[dict], entity: str) -> tuple[dict, AsyncMock]:
    traverse = AsyncMock(return_value=[{"from_name": "a", "to_name": "b", "rel_type": "PROVIDES"}])
    patches = _kg_patches(candidates, traverse, entity)
    for p in patches:
        p.start()
    try:
        state = await kg_agent.kg_agent_node(
            {"messages": [{"role": "user", "content": "q"}]}  # type: ignore[typeddict-item]
        )
    finally:
        for p in patches:
            p.stop()
    return state["kg_subgraph"] or {}, traverse


@pytest.mark.asyncio
async def test_unknown_entity_is_reported_not_replaced() -> None:
    sub, traverse = await _run_kg(
        [{"name": "Pacific Metals Ltd", "element_id": "1"}], "ZZ-Nonexistent Ltd"
    )
    traverse.assert_not_awaited()
    assert "no entry named 'ZZ-Nonexistent Ltd'" in kg_agent.kg_context(sub)
    assert "Pacific Metals Ltd" in kg_agent.kg_context(sub)


@pytest.mark.asyncio
async def test_traversal_starts_from_the_best_ranked_match() -> None:
    candidates = [
        {"name": "Gear Box", "element_id": "best"},
        {"name": "Gear Box Spare Kit", "element_id": "worse"},
    ]
    _, traverse = await _run_kg(candidates, "Gear Box")
    assert traverse.await_args_list[0].args[0] == "best"


_OUT = {"status": "OPTIMAL", "total_cost": 1000.0, "flows": [{"flow": 250.0}]}


@pytest.mark.parametrize(
    ("answer", "wrong"),
    [
        ("The total cost is $1,000.00.", False),
        ("**Total cost:** $1.0k for 250 units.", False),
        ("The total cost is $250.00.", True),  # a real figure of another field
        ("No plan exists. The total cost would be $1,000.", True),
        ("The problem is infeasible.", True),
    ],
)
def test_claims_against_the_solver_result_are_found(answer: str, wrong: bool) -> None:
    assert bool(contradictions(answer, _OUT)) is wrong


def test_infeasible_claim_is_right_when_there_is_no_plan() -> None:
    assert contradictions("The problem is infeasible.", {"status": "INFEASIBLE"}) == []
