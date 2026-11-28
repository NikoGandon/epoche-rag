"""Unit tests for the injectable Reranker protocol and rerank_candidates helper."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from epoche.reranker import Reranker, rerank_candidates
from epoche.schemas import ScoredDocument


class FakeReranker:
    """Deterministic keyword-overlap reranker satisfying the Reranker protocol."""

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        q_terms = set(query.lower().split())
        return [float(len(q_terms & set(p.lower().split()))) for p in passages]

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
        return self.rerank(query, candidates, top_k=top_k), 0.1


def test_fake_reranker_satisfies_protocol_and_reorders() -> None:
    reranker = FakeReranker()
    assert isinstance(reranker, Reranker)

    candidates = [
        ScoredDocument(doc_id="d1", score=0.03, title="Unrelated", text="stars planets"),
        ScoredDocument(doc_id="d2", score=0.02, title="Aspirin", text="reduces fever"),
        ScoredDocument(
            doc_id="d3",
            score=0.01,
            title="Aspirin study",
            text="aspirin reduces fever",
        ),
    ]

    reranked, elapsed_ms = reranker.rerank_with_timing("aspirin reduces fever", candidates)
    assert elapsed_ms >= 0.0
    # d2 and d3 both match all 3 terms (score=3.0) -> tie-break on doc_id ("d2" < "d3")
    assert [d.doc_id for d in reranked] == ["d2", "d3", "d1"]
    assert reranked[0].score == pytest.approx(3.0)
    assert reranked[2].score == pytest.approx(0.0)
    assert reranked[0].title == "Aspirin"

    top2 = reranker.rerank("aspirin reduces fever", candidates, top_k=2)
    assert [d.doc_id for d in top2] == ["d2", "d3"]

    assert reranker.rerank("anything", []) == []

    with pytest.raises(ValueError):
        reranker.rerank("aspirin", candidates, top_k=0)
