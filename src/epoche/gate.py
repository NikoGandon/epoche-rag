"""Non-LLM calibrated abstention gate."""

from __future__ import annotations

import math
from collections.abc import Sequence

from epoche.schemas import DecisionStatus, GateDecision, ScoredDocument


def decide(
    results: Sequence[ScoredDocument],
    *,
    threshold: float,
) -> GateDecision:
    """Decide whether to answer or abstain based on the top candidate score.

    Rule:
        - If ``results`` is empty -> ``ABSTAINED`` with ``score = float("-inf")``.
        - Otherwise ``top_score = max(doc.score for doc in results)``.
        - ``top_score >= threshold`` -> ``ANSWERABLE``, else ``ABSTAINED``.
    """
    if not results:
        return GateDecision(
            status=DecisionStatus.ABSTAINED,
            score=float("-inf"),
            threshold=threshold,
        )

    top_score = max(doc.score for doc in results)
    status = DecisionStatus.ANSWERABLE if top_score >= threshold else DecisionStatus.ABSTAINED
    return GateDecision(status=status, score=top_score, threshold=threshold)


def calibrate_threshold(
    unanswerable_scores: Sequence[float],
    *,
    max_false_answer_rate: float = 0.05,
) -> float:
    """Select the smallest threshold τ achieving <= ``max_false_answer_rate`` on train.

    Given gate scores on unanswerable training queries, find the smallest τ among
    observed scores such that the fraction of queries with ``score >= τ`` is at most
    ``max_false_answer_rate``. If even the highest score exceeds the budget (e.g. ties
    or very small sample), return the next float above ``max(unanswerable_scores)``.
    """
    if not unanswerable_scores:
        raise ValueError("unanswerable_scores must not be empty")
    if not (0.0 <= max_false_answer_rate < 1.0):
        raise ValueError(
            f"max_false_answer_rate must be in [0, 1), got {max_false_answer_rate}"
        )

    n = len(unanswerable_scores)
    for candidate in sorted(set(unanswerable_scores)):
        false_answers = sum(1 for s in unanswerable_scores if s >= candidate)
        if false_answers / n <= max_false_answer_rate:
            return float(candidate)

    return math.nextafter(float(max(unanswerable_scores)), math.inf)
