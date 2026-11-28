"""Unit tests for Reciprocal Rank Fusion (src/epoche/fusion.py)."""

from __future__ import annotations

import pytest

from epoche.fusion import reciprocal_rank_fusion
from epoche.schemas import ScoredDocument


def test_rrf_exact_scores_and_ordering() -> None:
    dense = [
        ScoredDocument(doc_id="d1", score=0.95, title="T1", text="Body 1"),
        ScoredDocument(doc_id="d2", score=0.80, title="T2", text="Body 2"),
        ScoredDocument(doc_id="d3", score=0.70, title="T3", text="Body 3"),
    ]
    bm25 = [
        ScoredDocument(doc_id="d2", score=12.4, title="T2", text="Body 2"),
        ScoredDocument(doc_id="d4", score=9.1, title="T4", text="Body 4"),
        ScoredDocument(doc_id="d1", score=7.3, title="T1", text="Body 1"),
    ]

    fused = reciprocal_rank_fusion([dense, bm25], k=60)

    # Expected 1-based ranks with k=60:
    # d2: 1/(60+2) + 1/(60+1) = 1/62 + 1/61
    # d1: 1/(60+1) + 1/(60+3) = 1/61 + 1/63
    # d4: 1/(60+2)            = 1/62
    # d3: 1/(60+3)            = 1/63
    assert [d.doc_id for d in fused] == ["d2", "d1", "d4", "d3"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61 + 1 / 63)
    assert fused[2].score == pytest.approx(1 / 62)
    assert fused[3].score == pytest.approx(1 / 63)

    # Metadata preserved
    assert fused[0].title == "T2"
    assert fused[0].text == "Body 2"
    assert fused[2].title == "T4"


def test_rrf_deterministic_tie_breaking() -> None:
    list_a = [ScoredDocument(doc_id="doc_b", score=1.0)]
    list_b = [ScoredDocument(doc_id="doc_a", score=1.0)]

    fused = reciprocal_rank_fusion([list_a, list_b], k=60)
    assert [d.doc_id for d in fused] == ["doc_a", "doc_b"]
    assert fused[0].score == pytest.approx(fused[1].score)


def test_rrf_top_k_and_empty_inputs() -> None:
    list_a = [
        ScoredDocument(doc_id="d1", score=0.9),
        ScoredDocument(doc_id="d2", score=0.8),
        ScoredDocument(doc_id="d3", score=0.7),
    ]
    fused = reciprocal_rank_fusion([list_a], k=60, top_k=2)
    assert [d.doc_id for d in fused] == ["d1", "d2"]

    assert reciprocal_rank_fusion([], k=60) == []
    assert reciprocal_rank_fusion([[], []], k=60) == []


def test_rrf_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=-5)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=60, top_k=0)
