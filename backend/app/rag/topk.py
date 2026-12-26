"""Effective retrieval depths, shared by the retriever and version tracking.

Pure function so MLflow version params (blueprint WP6) record what the code
really uses. Note blueprint finding F10: ``config.yaml`` names the keys
``dense_top_k``/``bm25_top_k``, but the retriever reads ``top_k_dense``/
``top_k_sparse``, so today both fall back to ``2 * top_k``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def effective_top_k(rag_cfg: Mapping[str, Any], top_k: int) -> tuple[int, int]:
    """(dense_k, sparse_k) as ``_hybrid_retrieve`` computes them."""
    dense_k = int(rag_cfg.get("top_k_dense", top_k * 2))
    sparse_k = int(rag_cfg.get("top_k_sparse", top_k * 2))
    return dense_k, sparse_k
