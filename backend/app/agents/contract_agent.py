"""Contract Agent — CRAG retrieval pipeline (Blueprint §4.4).

Calls the hybrid pgvector + BM25 + RRF + CrossEncoder + LLM evaluator pipeline
and sets ``rag_documents`` / ``rag_evaluation`` on the shared LangGraph state.
"""

from __future__ import annotations

import logging

from app.agents.graph_state import AgentState
from app.config import get_settings  # noqa: F401 — imported so tests can patch it
from app.rag.retriever import named_supplier, retrieve_and_evaluate, supplier_names

logger = logging.getLogger(__name__)

#: ``error`` marker: the contracts were not searched, which is not "nothing found".
SEARCH_UNAVAILABLE = "contract_search_unavailable"

#: Both searches always return their nearest passages, so an empty result means
#: that the store is unreachable or was never seeded.
_NOT_SEARCHED = frozenset({"embedding_error", "no_results"})


async def contract_agent_node(state: AgentState) -> AgentState:
    """Invoke CRAG pipeline: hybrid retrieval → rerank → evaluate."""
    # Extract query from the latest human message in the state
    messages = state.get("messages") or []
    msg = messages[-1] if messages else None
    query: str = (
        (
            msg.content
            if hasattr(msg, "content")
            else (msg.get("content", "") if isinstance(msg, dict) else "")
        )
        if msg
        else ""
    )

    if not query:
        logger.warning("contract_agent: empty query in state messages")
        return {**state, "rag_documents": [], "rag_evaluation": "incorrect"}

    try:
        names = await supplier_names()
        result = await retrieve_and_evaluate(
            query, supplier_id=named_supplier(query, names), top_k=5
        )
        documents = [
            (
                {**doc, "supplier_name": names[doc["supplier_id"]]}
                if doc.get("supplier_id") in names
                else doc
            )
            for doc in result.documents
        ]
        return {
            **state,
            "rag_documents": documents,
            "rag_evaluation": result.evaluation,
            "error": (
                SEARCH_UNAVAILABLE if result.fallback in _NOT_SEARCHED else state.get("error")
            ),
        }
    except Exception as exc:
        logger.exception("contract_agent retrieve_and_evaluate failed: %s", exc)
        return {
            **state,
            "rag_documents": [],
            "rag_evaluation": "incorrect",
            "error": SEARCH_UNAVAILABLE,
        }
