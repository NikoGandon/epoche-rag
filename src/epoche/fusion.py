"""Reciprocal Rank Fusion (RRF) for combining heterogeneous ranked lists."""

from __future__ import annotations

from collections.abc import Sequence

from epoche.schemas import ScoredDocument


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[ScoredDocument]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[ScoredDocument]:
    """Fuse multiple ranked lists with Reciprocal Rank Fusion.

    For each document ``d`` appearing at 1-based rank ``r_i(d)`` in list ``i``::

        RRF(d) = sum_i 1 / (k + r_i(d))

    Args:
        ranked_lists: Ranked candidate lists (e.g. dense top-100 and BM25 top-100).
        k: Smoothing constant (default 60). Must be >= 1.
        top_k: Optional maximum number of fused documents to return.

    Returns:
        Fused documents sorted by descending RRF score (with deterministic tie-breaking
        on ``doc_id``), preserving ``title`` and ``text`` metadata.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    scores: dict[str, float] = {}
    docs_by_id: dict[str, ScoredDocument] = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            scores[doc.doc_id] = scores.get(doc.doc_id, 0.0) + 1.0 / (k + rank)
            docs_by_id.setdefault(doc.doc_id, doc)

    sorted_ids = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
    if top_k is not None:
        sorted_ids = sorted_ids[:top_k]

    return [
        ScoredDocument(
            doc_id=doc_id,
            score=scores[doc_id],
            title=docs_by_id[doc_id].title,
            text=docs_by_id[doc_id].text,
        )
        for doc_id in sorted_ids
    ]
