"""IR and abstention metrics plus percentile bootstrap confidence intervals."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence

from pydantic import Field

from epoche.schemas import StrictModel


class ConfidenceInterval(StrictModel):
    """Point estimate and bootstrap confidence interval."""

    estimate: float
    lower: float
    upper: float
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    n_resamples: int = Field(ge=1)


class AbstentionOutcome(StrictModel):
    """Per-query outcome used to compute Experiment B abstention metrics."""

    query_id: str = Field(min_length=1)
    is_answerable: bool
    answered: bool
    has_relevant_in_top_k: bool


class AbstentionSummary(StrictModel):
    """Aggregated abstention metrics for Experiment B."""

    false_answer_rate: float = Field(ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)
    supported_answer_rate: float = Field(ge=0.0, le=1.0)
    abstention_f1: float = Field(ge=0.0, le=1.0)


def ndcg_at_k(
    qrels: Mapping[str, Mapping[str, int]],
    run: Mapping[str, Sequence[str]],
    *,
    k: int = 10,
) -> float:
    """Compute mean nDCG@k (linear gain, trec_eval convention) across queries in ``qrels``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not qrels:
        return 0.0

    total = 0.0
    for qid, rels in qrels.items():
        ranked = run.get(qid, ())[:k]
        dcg = sum(
            rels[doc_id] / math.log2(rank + 1)
            for rank, doc_id in enumerate(ranked, start=1)
            if rels.get(doc_id, 0) > 0
        )
        ideal_rels = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
        idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
        total += dcg / idcg if idcg > 0.0 else 0.0
    return total / len(qrels)


def mrr_at_k(
    qrels: Mapping[str, Mapping[str, int]],
    run: Mapping[str, Sequence[str]],
    *,
    k: int = 10,
) -> float:
    """Compute mean Reciprocal Rank @k across queries present in ``qrels``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not qrels:
        return 0.0

    total = 0.0
    for qid, rels in qrels.items():
        for rank, doc_id in enumerate(run.get(qid, ())[:k], start=1):
            if rels.get(doc_id, 0) > 0:
                total += 1.0 / rank
                break
    return total / len(qrels)


def recall_at_k(
    qrels: Mapping[str, Mapping[str, int]],
    run: Mapping[str, Sequence[str]],
    *,
    k: int = 5,
) -> float:
    """Compute mean Recall@k across queries present in ``qrels``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not qrels:
        return 0.0

    total = 0.0
    for qid, rels in qrels.items():
        relevant = {doc_id for doc_id, r in rels.items() if r > 0}
        if not relevant:
            continue
        retrieved = set(run.get(qid, ())[:k])
        total += len(relevant & retrieved) / len(relevant)
    return total / len(qrels)


def abstention_metrics(outcomes: Sequence[AbstentionOutcome]) -> AbstentionSummary:
    """Compute false answer rate, coverage, supported answer rate, and abstention F1."""
    answerable = [o for o in outcomes if o.is_answerable]
    unanswerable = [o for o in outcomes if not o.is_answerable]

    false_answers = sum(1 for o in unanswerable if o.answered)
    answered_ok = sum(1 for o in answerable if o.answered)
    supported = sum(1 for o in answerable if o.answered and o.has_relevant_in_top_k)

    tp = sum(1 for o in unanswerable if not o.answered)
    fp = sum(1 for o in answerable if not o.answered)
    fn = false_answers
    f1_denom = 2 * tp + fp + fn

    return AbstentionSummary(
        false_answer_rate=false_answers / len(unanswerable) if unanswerable else 0.0,
        coverage=answered_ok / len(answerable) if answerable else 0.0,
        supported_answer_rate=supported / len(answerable) if answerable else 0.0,
        abstention_f1=(2 * tp) / f1_denom if f1_denom > 0 else 0.0,
    )


def bootstrap_ci[T](
    items: Sequence[T],
    metric_fn: Callable[[Sequence[T]], float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a percentile bootstrap confidence interval for ``metric_fn(items)``."""
    if not items:
        raise ValueError("items must not be empty")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    estimate = metric_fn(items)
    rng = random.Random(seed)
    n = len(items)
    samples = sorted(metric_fn(rng.choices(items, k=n)) for _ in range(n_resamples))

    alpha = 1.0 - confidence
    lo_idx = int((alpha / 2.0) * (n_resamples - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n_resamples - 1))
    return ConfidenceInterval(
        estimate=estimate,
        lower=samples[lo_idx],
        upper=samples[hi_idx],
        confidence=confidence,
        n_resamples=n_resamples,
    )


def cluster_bootstrap_ci[T](
    clusters: Sequence[Sequence[T]],
    metric_fn: Callable[[Sequence[T]], float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a cluster percentile bootstrap CI by resampling whole clusters with replacement."""
    non_empty = [tuple(c) for c in clusters if c]
    if not non_empty:
        raise ValueError("clusters must contain at least one non-empty cluster")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    flat_all = [item for cluster in non_empty for item in cluster]
    estimate = metric_fn(flat_all)
    rng = random.Random(seed)
    n_clusters = len(non_empty)

    samples: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.choices(non_empty, k=n_clusters)
        flat_sample = [item for cluster in drawn for item in cluster]
        samples.append(metric_fn(flat_sample))
    samples.sort()

    alpha = 1.0 - confidence
    lo_idx = int((alpha / 2.0) * (n_resamples - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n_resamples - 1))
    return ConfidenceInterval(
        estimate=estimate,
        lower=samples[lo_idx],
        upper=samples[hi_idx],
        confidence=confidence,
        n_resamples=n_resamples,
    )
