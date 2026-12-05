"""Pure helpers for Experiment C (leave-one-component-out virtual unanswerable calibration).

No database and no model access here: every function is deterministic and unit-testable.
A gate answers iff ``score >= tau``; connected components of the bipartite
query/document graph are the independent calibration units.
"""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from epoche.gate import (
    ConformalCalibrationResult,
    calibrate_threshold,
    calibrate_threshold_conformal,
    calibrate_threshold_split_conformal,
    clopper_pearson_upper,
)
from epoche.schemas import ScoredDocument

RULE_NAMES: tuple[str, ...] = ("pac_ltt", "marginal", "empirical")


def exclude_docs(
    hits: Sequence[ScoredDocument],
    excluded: Collection[str],
    top_k: int,
) -> list[ScoredDocument]:
    """Drop excluded doc_ids while preserving order, then truncate to ``top_k``."""
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    excluded_set = set(excluded)
    return [doc for doc in hits if doc.doc_id not in excluded_set][:top_k]


def component_unit_scores(
    query_scores: Mapping[str, float],
    query_to_component: Mapping[str, str],
) -> dict[str, float]:
    """Aggregate query scores into component units: max score per component.

    Only queries present in ``query_scores`` contribute; a component with no
    scored query does not appear in the result.
    """
    unit: dict[str, float] = {}
    for qid, score in query_scores.items():
        cid = query_to_component[qid]
        s = float(score)
        if cid not in unit or s > unit[cid]:
            unit[cid] = s
    return unit


def ks_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov statistic ``sup_x |F_a(x) - F_b(x)|``.

    Matches ``scipy.stats.ks_2samp(a, b).statistic`` (ECDFs compared at every
    observed value, right-continuous step functions).
    """
    xs = sorted(float(v) for v in a)
    ys = sorted(float(v) for v in b)
    if not xs or not ys:
        raise ValueError("ks_distance requires two non-empty samples")
    n, m = len(xs), len(ys)
    d = 0.0
    for value in sorted(set(xs) | set(ys)):
        fa = bisect.bisect_right(xs, value) / n
        fb = bisect.bisect_right(ys, value) / m
        diff = abs(fa - fb)
        if diff > d:
            d = diff
    return d


def ks_permutation_pvalue(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_permutations: int = 10_000,
    seed: int = 0,
) -> float:
    """Permutation p-value for the two-sample KS test with ``(count + 1) / (n + 1)`` correction."""
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")
    rng = random.Random(seed)
    pooled = [float(v) for v in a] + [float(v) for v in b]
    n_a = len(a)
    observed = ks_distance(a, b)
    count = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        if ks_distance(pooled[:n_a], pooled[n_a:]) >= observed:
            count += 1
    return (count + 1) / (n_permutations + 1)


def repeated_component_partitions(
    component_ids: Collection[str],
    *,
    n_seeds: int,
    cal_fraction: float,
    base_seed: int = 0,
) -> list[tuple[frozenset[str], frozenset[str]]]:
    """Draw ``n_seeds`` deterministic disjoint (cal, eval) partitions of the components.

    For seed ``s`` in ``range(n_seeds)``, ``random.Random(base_seed + s)`` samples
    ``round(cal_fraction * n)`` ids from ``sorted(component_ids)`` into ``cal``;
    ``eval`` is the complement, so both are disjoint and cover all components.
    """
    if n_seeds < 0:
        raise ValueError(f"n_seeds must be >= 0, got {n_seeds}")
    if not (0.0 < cal_fraction < 1.0):
        raise ValueError(f"cal_fraction must be in (0, 1), got {cal_fraction}")
    ids = sorted(component_ids)
    n = len(ids)
    n_cal = round(cal_fraction * n)
    if not (0 < n_cal < n):
        raise ValueError(
            f"cal_fraction={cal_fraction} leaves an empty side for n={n} components"
        )
    partitions: list[tuple[frozenset[str], frozenset[str]]] = []
    for s in range(n_seeds):
        rng = random.Random(base_seed + s)
        cal = frozenset(rng.sample(ids, k=n_cal))
        partitions.append((cal, frozenset(ids) - cal))
    return partitions


def linear_quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile (same definition as ``numpy.quantile`` default)."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("linear_quantile requires a non-empty sequence")
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def quantile_summary(values: Sequence[float]) -> dict[str, float]:
    """Median, p05, p95, mean, min, max of ``values`` (linear-interpolated quantiles)."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("quantile_summary requires a non-empty sequence")
    return {
        "median": linear_quantile(ordered, 0.50),
        "p05": linear_quantile(ordered, 0.05),
        "p95": linear_quantile(ordered, 0.95),
        "mean": sum(ordered) / len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
    }


def clopper_pearson_two_sided(
    k: int,
    n: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson interval for ``k`` successes out of ``n``.

    Built from :func:`epoche.gate.clopper_pearson_upper`: the lower bound is
    ``1 - clopper_pearson_upper(n - k, n, delta=(1-confidence)/2)`` (0.0 when
    ``k == 0``) and the upper bound is 1.0 when ``k == n``.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, {n}], got {k}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    delta = (1.0 - confidence) / 2.0
    lower = 0.0 if k == 0 else 1.0 - clopper_pearson_upper(n - k, n, delta=delta)
    upper = 1.0 if k == n else clopper_pearson_upper(k, n, delta=delta)
    return lower, upper


def calibrate_rules(
    cal_query_scores: Mapping[str, float],
    query_to_component: Mapping[str, str],
    *,
    alpha: float,
    delta: float,
) -> dict[str, ConformalCalibrationResult | float]:
    """Calibrate the three fixed rules on the SAME component units.

    - ``pac_ltt``: Learn-then-Test conformal (``calibrate_threshold_conformal`` with clusters)
    - ``marginal``: split conformal (``calibrate_threshold_split_conformal`` with clusters)
    - ``empirical``: plain empirical quantile (``calibrate_threshold`` on unit maxima)
    """
    if not cal_query_scores:
        raise ValueError("cal_query_scores must not be empty")
    qids = sorted(cal_query_scores)
    scores = [float(cal_query_scores[qid]) for qid in qids]
    cluster_ids = [query_to_component[qid] for qid in qids]
    unit_scores = list(component_unit_scores(cal_query_scores, query_to_component).values())
    return {
        "pac_ltt": calibrate_threshold_conformal(
            scores,
            cluster_ids=cluster_ids,
            max_false_answer_rate=alpha,
            delta=delta,
        ),
        "marginal": calibrate_threshold_split_conformal(
            scores,
            cluster_ids=cluster_ids,
            max_false_answer_rate=alpha,
            report_delta=delta,
        ),
        "empirical": calibrate_threshold(unit_scores, max_false_answer_rate=alpha),
    }


def rule_threshold(result: ConformalCalibrationResult | float) -> float:
    """Read the threshold τ uniformly from a calibration rule result."""
    if isinstance(result, ConformalCalibrationResult):
        return result.threshold
    return float(result)


def evaluate_threshold(
    tau: float,
    *,
    unans_query_scores: Mapping[str, float],
    query_to_component: Mapping[str, str],
    answerable_scores: Mapping[str, float],
) -> dict[str, Any]:
    """Evaluate ``answer iff score >= tau`` on unanswerable units and answerable queries.

    Returns component-level and query-level false-answer counts/rates plus coverage.
    """
    unit_scores = component_unit_scores(unans_query_scores, query_to_component)
    component_false = sum(1 for s in unit_scores.values() if s >= tau)
    n_components = len(unit_scores)
    query_false = sum(1 for s in unans_query_scores.values() if s >= tau)
    n_unans_queries = len(unans_query_scores)
    answered = sum(1 for s in answerable_scores.values() if s >= tau)
    n_answerable = len(answerable_scores)
    return {
        "component_far": (component_false / n_components) if n_components else 0.0,
        "component_false": component_false,
        "n_components": n_components,
        "query_far": (query_false / n_unans_queries) if n_unans_queries else 0.0,
        "query_false": query_false,
        "n_unans_queries": n_unans_queries,
        "coverage": (answered / n_answerable) if n_answerable else 0.0,
        "answered": answered,
        "n_answerable": n_answerable,
    }


def sanitize_for_json(value: Any) -> Any:
    """Recursively replace non-finite floats (inf, -inf, nan) with ``None``.

    Applied before writing strict JSON (``json.dumps(..., allow_nan=False)``):
    a threshold of ``math.inf`` (non-certifiable split conformal) becomes ``null``.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    return value
