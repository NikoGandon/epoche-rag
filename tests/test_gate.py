"""Unit tests for the abstention gate (src/epoche/gate.py)."""

from __future__ import annotations

import math

import pytest

from epoche.gate import calibrate_threshold, decide
from epoche.schemas import DecisionStatus, ScoredDocument


def test_decide_answerable_abstained_and_boundary() -> None:
    docs = [
        ScoredDocument(doc_id="d1", score=0.42),
        ScoredDocument(doc_id="d2", score=0.85),
        ScoredDocument(doc_id="d3", score=0.10),
    ]

    # Picks max score even if input is unsorted
    d_above = decide(docs, threshold=0.80)
    assert d_above.status == DecisionStatus.ANSWERABLE
    assert d_above.score == pytest.approx(0.85)
    assert d_above.threshold == pytest.approx(0.80)

    # Boundary: score == threshold -> ANSWERABLE
    d_eq = decide(docs, threshold=0.85)
    assert d_eq.status == DecisionStatus.ANSWERABLE
    assert d_eq.score == pytest.approx(0.85)

    # Below threshold -> ABSTAINED
    d_below = decide(docs, threshold=0.86)
    assert d_below.status == DecisionStatus.ABSTAINED
    assert d_below.score == pytest.approx(0.85)

    # Empty candidates -> ABSTAINED with -inf
    d_empty = decide([], threshold=-10.0)
    assert d_empty.status == DecisionStatus.ABSTAINED
    assert math.isinf(d_empty.score) and d_empty.score < 0


def test_calibrate_threshold_meets_false_answer_budget() -> None:
    # 20 unanswerable training queries, budget = 5% -> at most 1 false answer allowed
    scores = [float(i) / 10.0 for i in range(1, 21)]  # 0.1 .. 2.0
    tau = calibrate_threshold(scores, max_false_answer_rate=0.05)

    false_answers = sum(1 for s in scores if s >= tau)
    assert false_answers / len(scores) <= 0.05
    # With distinct scores and budget=1/20, tau should allow exactly 1 false answer (s=2.0)
    assert tau == pytest.approx(2.0)


def test_calibrate_threshold_handles_ties_and_small_samples() -> None:
    # Ties at the top: 20 scores, top 2 are both 1.0 -> tau=1.0 would give 2/20 = 10% > 5%
    scores = [0.1] * 18 + [1.0, 1.0]
    tau = calibrate_threshold(scores, max_false_answer_rate=0.05)
    false_answers = sum(1 for s in scores if s >= tau)
    assert false_answers / len(scores) <= 0.05
    assert tau > 1.0

    # Small sample where 5% allows 0 false answers (N=10 -> floor(0.5) = 0)
    small = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    tau_small = calibrate_threshold(small, max_false_answer_rate=0.05)
    assert sum(1 for s in small if s >= tau_small) == 0


def test_calibrate_threshold_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        calibrate_threshold([], max_false_answer_rate=0.05)
    with pytest.raises(ValueError):
        calibrate_threshold([0.1, 0.2], max_false_answer_rate=-0.01)
    with pytest.raises(ValueError):
        calibrate_threshold([0.1, 0.2], max_false_answer_rate=1.0)
