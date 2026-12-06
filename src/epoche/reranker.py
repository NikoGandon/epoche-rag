"""Injectable reranker protocol and Sentence-Transformers CrossEncoder reranker."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from epoche.embeddings import resolve_device
from epoche.schemas import ScoredDocument


@runtime_checkable
class Reranker(Protocol):
    """Protocol for cross-encoder rerankers (injectable with fakes in tests and CI)."""

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        """Score ``(query, passage)`` pairs and return one float score per passage."""
        ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredDocument],
        *,
        top_k: int | None = None,
    ) -> list[ScoredDocument]:
        """Rerank candidate passages for ``query`` in descending score order."""
        ...

    def rerank_with_timing(
        self,
        query: str,
        candidates: Sequence[ScoredDocument],
        *,
        top_k: int | None = None,
    ) -> tuple[list[ScoredDocument], float]:
        """Rerank candidate passages and return ``(reranked_docs, elapsed_ms)``."""
        ...


def _format_candidate_text(doc: ScoredDocument) -> str:
    if doc.title and doc.text:
        return f"{doc.title}\n{doc.text}"
    return doc.title or doc.text


def rerank_candidates(
    reranker: Reranker,
    query: str,
    candidates: Sequence[ScoredDocument],
    *,
    top_k: int | None = None,
) -> list[ScoredDocument]:
    """Shared sorting and metadata-preservation helper for rerankers."""
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not candidates:
        return []

    passages = [_format_candidate_text(doc) for doc in candidates]
    scores = reranker.score_pairs(query, passages)
    if len(scores) != len(candidates):
        raise ValueError(
            f"Reranker returned {len(scores)} scores for {len(candidates)} candidates"
        )

    scored = [
        ScoredDocument(
            doc_id=doc.doc_id,
            score=float(score),
            title=doc.title,
            text=doc.text,
        )
        for doc, score in zip(candidates, scores, strict=True)
    ]
    scored.sort(key=lambda d: (-d.score, d.doc_id))
    return scored[:top_k] if top_k is not None else scored


class CrossEncoderReranker:
    """Cross-encoder reranker backed by sentence-transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str | None = None,
        revision: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self._model_name = model_name
        self._device = resolve_device(device)
        self._revision = revision
        self._batch_size = batch_size
        self._model = CrossEncoder(
            model_name,
            device=self._device,
            revision=revision,
            max_length=max_length,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def revision(self) -> str | None:
        """Pinned Hugging Face commit SHA, or ``None`` when unpinned."""
        return self._revision

    @property
    def device(self) -> str:
        return self._device

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Score arbitrary ``(query, passage)`` pairs in batches (for fast offline eval)."""
        if not pairs:
            return []
        raw_scores = self._model.predict(
            list(pairs),
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in raw_scores]

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return self.predict_pairs([(query, passage) for passage in passages])

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredDocument],
        *,
        top_k: int | None = None,
    ) -> list[ScoredDocument]:
        return rerank_candidates(self, query, candidates, top_k=top_k)

    def rerank_with_timing(
        self,
        query: str,
        candidates: Sequence[ScoredDocument],
        *,
        top_k: int | None = None,
    ) -> tuple[list[ScoredDocument], float]:
        t0 = time.perf_counter()
        reranked = self.rerank(query, candidates, top_k=top_k)
        return reranked, (time.perf_counter() - t0) * 1000.0
