"""Deterministic replies for the help node and for degraded (LLM-down) answers.

Nothing here calls an LLM: these are the answers the copilot gives when it
cannot or should not run the analysis pipeline, so they must stay correct even
during a quota exhaustion or provider outage.
"""

from __future__ import annotations

import json
from typing import Any

CAPABILITIES = (
    "I am a supply-chain copilot connected to an ERP database, a supplier knowledge "
    "graph and a contract library. I can:\n"
    "- explore supplier, component and product relationships in the knowledge graph\n"
    "- answer questions about contract terms (payment terms, liability, force majeure)\n"
    "- route flows through a network at minimum cost (network flow)\n"
    "- plan vehicle routes and schedule jobs on machines\n"
    "- size safety stock across inventory echelons and measure the bullwhip effect\n"
    "- allocate demand across suppliers under cost uncertainty or after a disruption"
)

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "Which suppliers provide bearings for the assembly line?",
    "What are the payment terms in our contracts?",
    "Route 500 units from factory (node A) to customer (node B). "
    "Arc capacity 1000, cost_per_unit=2.",
    "Plan routes from depot (0,0) to stops at (2,3) demand 40, (5,1) demand 30 "
    "and (4,6) demand 20 with 2 vehicles of capacity 60.",
    "Analyse the bullwhip effect for weekly demand 100, 120, 90, 130, 110, 140.",
    "Allocate 400 units across supplier 1 (cost 10 ± 2, capacity 300) and "
    "supplier 2 (cost 12 ± 1, capacity 300).",
)


def _examples() -> str:
    return "\n".join(f"- {q}" for q in EXAMPLE_QUESTIONS)


def help_reply() -> str:
    """Answer to a question about the assistant itself, or an off-topic request."""
    return (
        f"{CAPABILITIES}\n\n"
        "Questions outside supply chain and ERP data are out of my scope.\n\n"
        f"Here are some questions you can ask:\n{_examples()}"
    )


def clarify_reply(confidence: float) -> str:
    """Answer when the classifier is unsure what the user wants."""
    return (
        f"I am not sure what you are asking (confidence {confidence:.0%}). "
        "Could you rephrase it with the entity names, quantities or contract terms "
        f"involved?\n\nFor example:\n{_examples()}"
    )


def classifier_outage_reply() -> str:
    """Answer when the LLM classifier failed and keyword rules did not match."""
    return (
        "The language model that interprets questions is unavailable right now "
        "(rate limit or provider outage), and the backup keyword matcher could not "
        "place your question. Please try again in a few minutes, or use explicit "
        "terms such as 'contract', 'payment terms', 'route', 'vehicle', 'schedule' "
        f"or 'bullwhip'.\n\nFor example:\n{_examples()}"
    )


def forbidden_reply(role: str) -> str:
    """Answer when the caller's role may not use the tool the question needs."""
    return (
        f"Your role ({role or 'unknown'}) does not include the tool this question needs, "
        "so nothing was calculated. Ask an administrator for the analyst role if you "
        "need to run planning calculations."
    )


def no_contract_passage_reply(searched: bool) -> str:
    """Answer to a contract question without a source: no terms are stated."""
    if not searched:
        return (
            "The contract library could not be searched right now, so I cannot answer from "
            "the contracts. Please try again in a few minutes."
        )
    return (
        "I found no contract passage that answers this question, so I will not guess. "
        "Naming the supplier and the clause (for example payment terms, liability or "
        "termination) usually helps."
    )


_SOLVER_KEY_FIELDS = (
    "status",
    "total_cost",
    "total_distance",
    "makespan",
    "total_ss_cost",
    "price_of_robustness",
    "spectral_radius",
)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int | float):
        if isinstance(value, float) and not value.is_integer():
            return f"{value:,.2f}"
        return f"{value:,.0f}"
    return str(value)


def render_solver_result(solver_out: dict) -> str:
    """Plain rendering of a solver result: key fields first, then the full JSON.

    Every number shown comes straight from ``solver_out``, so this rendering is
    the safe fallback whenever a generated answer cannot be trusted.
    """
    lines = [f"- {k}: {_fmt(solver_out[k])}" for k in _SOLVER_KEY_FIELDS if k in solver_out]
    full = json.dumps(solver_out, indent=2, default=str)
    return "\n".join(lines) + f"\n\nFull solver output:\n```json\n{full}\n```"


def synthesis_outage_reply(state: dict) -> str:
    """Answer when the synthesis LLM failed: say so, then show the raw results."""
    parts = [
        "I could not write a full answer because the language model is unavailable "
        "right now (rate limit or provider outage). Here are the raw results:"
    ]
    solver_out = state.get("solver_output") or {}
    if solver_out and solver_out.get("status") != "no_solver_needed":
        parts.append(render_solver_result(solver_out))
    kg_sub = state.get("kg_subgraph") or {}
    if kg_sub.get("paths"):
        facts = [
            f"- {r.get('from_name')} {r.get('rel_type')} {r.get('to_name')}"
            for r in kg_sub["paths"][:10]
        ]
        parts.append("Knowledge-graph facts found:\n" + "\n".join(facts))
    elif kg_sub.get("nodes"):
        names = [str(n.get("label") or n.get("id")) for n in kg_sub["nodes"][:10]]
        parts.append("Knowledge-graph entities found: " + ", ".join(names))
    parts += [str(note) for note in kg_sub.get("notes") or []]
    rag_docs = state.get("rag_documents") or []
    if rag_docs and state.get("rag_evaluation") in ("correct", "ambiguous"):
        excerpt = rag_docs[0].get("chunk_text", "")
        parts.append("Most relevant contract excerpt:\n> " + excerpt)
    if len(parts) == 1:
        parts.append("No results were produced. Please try again in a few minutes.")
    return "\n\n".join(parts)
