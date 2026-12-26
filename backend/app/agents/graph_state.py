from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """LangGraph shared state schema (Blueprint §2.2)."""

    messages: Annotated[Sequence[dict], add_messages]
    intent: str | None  # mcnf_solve | jsp_schedule | contract_query | ...
    intent_confidence: float  # 0.0–1.0; <0.7 triggers clarification
    ddd_context: str | None  # "visibility" | "inventory" | "compliance"
    solver_input: dict | None  # MCP-validated solver parameters
    solver_output: dict | None  # raw OR solver result
    kg_subgraph: dict | None  # Neo4j traversal result {nodes, edges, paths}
    kg_entities: list[str] | None  # entities extracted by KG agent (Stage 4)
    kg_relation_path: list[str] | None  # KG traversal relation path (Stage 4)
    rag_documents: list[dict] | None  # retrieved + reranked contract chunks
    rag_evaluation: str | None  # "correct" | "ambiguous" | "incorrect"
    human_approval_required: bool  # True → WebSocket approval request to frontend
    approval_reason: str | None  # why the plan is held, shown to the user
    principal: dict | None  # caller {subject, role, tenant}; None = trusted in-process call
    decision_id: str | None  # UUID stored in Redis for pending HiTL decisions
    approval_status: str | None  # "approved" | "rejected" | None (set on graph resume)
    final_response: str | None  # synthesized final answer for user (Stage 4)
    error: str | None
    classifier_degraded: bool  # LLM classifier failed; keyword fallback was used
    answer_check: dict | None  # numeric grounding check of the synthesized answer
