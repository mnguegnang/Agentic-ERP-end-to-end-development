"""Contextual chunk enrichment for retrieval (P7a).

A chunk such as "Payment is due net 30 days" does not say which supplier or
contract it belongs to, so neither its embedding nor its BM25 tokens can match
"payment terms for supplier 2". Following the contextual retrieval method
(Anthropic, "Introducing Contextual Retrieval", 2024), an LLM writes a short
context for each chunk from the full document; the context is prepended to
the chunk for embedding and BM25 indexing only.

``chunk_text`` itself is never changed: synthesis and the sources panel keep
showing the original contract wording, so LLM-written context never enters
the evidence an answer is grounded on.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage

from app.prompts import get_prompt
from app.rag.contract_context import indexed_text

logger = logging.getLogger(__name__)

_SYSTEM = "You write short retrieval context for passages of supplier contracts."
_PROMPT = """\
<document>
{document}
</document>

Here is a passage from the document above:
<passage>
{chunk}
</passage>

In 1 or 2 sentences, state which supplier, contract and section this passage
belongs to and what it covers, so that the passage can be found by search.
Answer with the context only."""


def contextualized_text(chunk: str, context: str | None) -> str:
    """Text used for embedding and BM25: context first, then the chunk."""
    return f"{context}\n\n{chunk}" if context else chunk


async def contextualize_chunk(llm: Any, document: str, chunk: str) -> str:
    response = await llm.ainvoke(
        [
            SystemMessage(get_prompt("erp.contextualize.system")),
            HumanMessage(get_prompt("erp.contextualize.user", document=document, chunk=chunk)),
        ]
    )
    return str(response.content).strip()


async def contextualize_existing(
    conn: Any,
    llm: Any,
    embed: Callable[[list[str]], list[list[float]]],
) -> int:
    """Add a context to every chunk that has none and re-embed it in place.

    Costs 1 LLM call per chunk. Returns the number of chunks updated.
    """
    rows = await conn.fetch("""
        SELECT ce.id, ce.chunk_text, ce.section, ce.section_title, c.contract_pdf_path,
               c.contract_number, c.contract_type, c.subject, c.supplier_id,
               c.effective_date, c.expiry_date, p.contract_number AS parent_number,
               v.name AS supplier_name
        FROM supply_chain.contract_embeddings ce
        JOIN supply_chain.contracts c ON c.contract_id = ce.contract_id
        JOIN purchasing.vendor v ON v.business_entity_id = c.supplier_id
        LEFT JOIN supply_chain.contracts p ON p.contract_id = c.parent_contract_id
        WHERE ce.context_prefix IS NULL
        ORDER BY ce.contract_id, ce.chunk_index
        """)
    documents: dict[str, str] = {}
    updated = 0
    for row in rows:
        path = row["contract_pdf_path"]
        if path not in documents:
            documents[path] = Path(path).read_text(encoding="utf-8")
        context = await contextualize_chunk(llm, documents[path], row["chunk_text"])
        vector = embed([indexed_text({**row, "context_prefix": context})])[0]
        await conn.execute(
            "UPDATE supply_chain.contract_embeddings "
            "SET context_prefix = $1, embedding = $2 WHERE id = $3",
            context,
            np.array(vector, dtype=np.float32),
            row["id"],
        )
        updated += 1
        logger.info("contextualized chunk %s (%d/%d)", row["id"], updated, len(rows))
    return updated
