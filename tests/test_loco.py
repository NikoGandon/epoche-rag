"""Unit tests for the pure Experiment C helpers (evals/loco.py). No DB, no model."""

from __future__ import annotations

import json
import math
import random

import numpy as np
import pytest
from scipy.stats import beta as scipy_beta  # type: ignore[import-untyped]
from scipy.stats import ks_2samp

from epoche.gate import ConformalCalibrationResult
from epoche.schemas import ScoredDocument
from evals.loco import (
    calibrate_rules,
    clopper_pearson_two_sided,
    component_unit_scores,
    evaluate_threshold,
    exclude_docs,
    ks_distance,
    ks_permutation_pvalue,
    quantile_summary,
    repeated_component_partitions,
    rule_threshold,
    sanitize_for_json,
)


def _hits(pairs: list[tuple[str, float]]) -> list[ScoredDocument]:
    return [ScoredDocument(doc_id=doc_id, score=score) for doc_id, score in pairs]


def test_exclude_docs_preserves_order_and_truncates() -> None:
    hits = _hits([("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6), ("e", 0.5)])

    out = exclude_docs(hits, {"b", "d"}, 3)
    assert [d.doc_id for d in out] == ["a", "c", "e"]
    assert [d.score for d in out] == [0.9, 0.7, 0.5]

    # Nothing excluded: plain truncation to top_k
    out_all = exclude_docs(hits, set(), 2)
    assert [d.doc_id for d in out_all] == ["a", "b"]

    # Everything excluded: empty list, input untouched
    out_none = exclude_docs(hits, {"a", "b", "c", "d", "e"}, 5)
    assert out_none == []
    assert [d.doc_id for d in hits] == ["a", "b", "c", "d", "e"]

    with pytest.raises(ValueError):
        exclude_docs(hits, set(), -1)


def test_component_unit_scores_takes_max_per_component() -> None:
    scores = {"q1": 0.2, "q2": 0.9, "q3": 0.5, "q4": 0.7}
    q2c = {"q1": "c1", "q2": "c1", "q3": "c2", "q4": "c3"}
    assert component_unit_scores(scores, q2c) == {"c1": 0.9, "c2": 0.5, "c3": 0.7}
    # Only queries present in query_scores contribute
    assert component_unit_scores({"q1": 0.2}, q2c) == {"c1": 0.2}
    assert component_unit_scores({}, q2c) == {}


def test_ks_distance_matches_scipy_on_three_cases() -> None:
    rng = random.Random(42)
    a = [rng.gauss(0.0, 1.0) for _ in range(50)]
    b = [rng.gauss(0.2, 1.2) for _ in range(60)]
    assert ks_distance(a, b) == pytest.approx(ks_2samp(a, b).statistic, rel=1e-12)

    # Case with heavy ties
    a_ties = [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 5.0]
    b_ties = [2.0, 3.0, 4.0, 4.0, 4.0]
    assert ks_distance(a_ties, b_ties) == pytest.approx(ks_2samp(a_ties, b_ties).statistic)

    # Identical samples -> zero distance
    assert ks_distance(a, list(a)) == 0.0

    with pytest.raises(ValueError):
        ks_distance([], [1.0])


def test_ks_permutation_pvalue_deterministic_and_calibrated() -> None:
    rng = random.Random(123)
    same_a = [rng.gauss(0.0, 1.0) for _ in range(30)]
    same_b = [rng.gauss(0.0, 1.0) for _ in range(30)]

    p_same = ks_permutation_pvalue(same_a, same_b, n_permutations=2_000, seed=0)
    # Deterministic at fixed seed
    assert p_same == ks_permutation_pvalue(same_a, same_b, n_permutations=2_000, seed=0)
    # Same law -> not significant
    assert p_same > 0.05

    shifted_b = [rng.gauss(5.0, 1.0) for _ in range(30)]
    p_shift = ks_permutation_pvalue(same_a, shifted_b, n_permutations=2_000, seed=0)
    assert p_shift < 0.01
    # (count + 1) / (n + 1) correction floor
    assert p_shift == pytest.approx(1.0 / 2_001)


def test_repeated_component_partitions_disjoint_covering_deterministic() -> None:
    comps = [f"comp_{i:04d}" for i in range(100)]
    cal_fraction = 0.6667
    parts = repeated_component_partitions(comps, n_seeds=10, cal_fraction=cal_fraction)
    assert len(parts) == 10
    for cal, ev in parts:
        assert cal.isdisjoint(ev)
        assert cal | ev == frozenset(comps)
        assert len(cal) == round(cal_fraction * len(comps))
        assert len(ev) == len(comps) - round(cal_fraction * len(comps))

    # Identical at equal seed
    parts_again = repeated_component_partitions(comps, n_seeds=10, cal_fraction=cal_fraction)
    assert parts == parts_again
    # Different base seed -> different partitions
    parts_other = repeated_component_partitions(
        comps, n_seeds=10, cal_fraction=cal_fraction, base_seed=1_000
    )
    assert parts_other != parts


def test_quantile_summary_matches_numpy() -> None:
    rng = random.Random(7)
    values = [rng.random() * 10.0 for _ in range(37)] + [5.0, 0.0]
    summary = quantile_summary(values)
    assert summary["p05"] == pytest.approx(float(np.quantile(values, 0.05)))
    assert summary["median"] == pytest.approx(float(np.quantile(values, 0.50)))
    assert summary["p95"] == pytest.approx(float(np.quantile(values, 0.95)))
    assert summary["mean"] == pytest.approx(float(np.mean(values)))
    assert summary["min"] == min(values)
    assert summary["max"] == max(values)

    with pytest.raises(ValueError):
        quantile_summary([])


def test_clopper_pearson_two_sided_exact_bounds() -> None:
    lo, hi = clopper_pearson_two_sided(0, 50)
    assert lo == 0.0
    assert hi == pytest.approx(1.0 - (0.025 ** (1.0 / 50.0)), rel=1e-9)
    assert hi == pytest.approx(0.0711, abs=1e-3)

    lo, hi = clopper_pearson_two_sided(50, 50)
    assert hi == 1.0
    assert lo == pytest.approx(0.025 ** (1.0 / 50.0), rel=1e-9)
    assert lo == pytest.approx(0.9289, abs=1e-3)

    # Coherent with scipy.stats.beta.ppf: k=3, n=60 -> ppf(0.975, 4, 57) / ppf(0.025, 3, 58)
    lo, hi = clopper_pearson_two_sided(3, 60)
    assert hi == pytest.approx(float(scipy_beta.ppf(0.975, 4, 57)), rel=1e-9)
    assert lo == pytest.approx(float(scipy_beta.ppf(0.025, 3, 58)), rel=1e-9)


def test_calibrate_rules_ordering_pac_marginal_empirical() -> None:
    rng = random.Random(7)
    query_to_component: dict[str, str] = {}
    scores: dict[str, float] = {}
    for c in range(40):
        cid = f"c{c:03d}"
        for j in range(2):
            qid = f"q{c:03d}{j}"
            query_to_component[qid] = cid
            scores[qid] = rng.random()

    rules = calibrate_rules(scores, query_to_component, alpha=0.05, delta=0.05)
    tau_pac = rule_threshold(rules["pac_ltt"])
    tau_marginal = rule_threshold(rules["marginal"])
    tau_empirical = rule_threshold(rules["empirical"])
    assert tau_pac >= tau_marginal >= tau_empirical
    # empirical rule is a plain float, conformal rules are ConformalCalibrationResult
    assert isinstance(rules["empirical"], float)
    assert rule_threshold(rules["empirical"]) == pytest.approx(tau_empirical)

    # With >= 200 components, PAC-LTT is actually certified (with 40 it never is,
    # so the ordering above is trivial); counts are expressed in cluster units.
    rng_big = random.Random(2024)
    n_components = 200
    q2c_big: dict[str, str] = {}
    scores_big: dict[str, float] = {}
    for c in range(n_components):
        cid = f"c{c:03d}"
        for j in range(2):
            qid = f"q{c:03d}{j}"
            q2c_big[qid] = cid
            scores_big[qid] = rng_big.random()

    rules_big = calibrate_rules(scores_big, q2c_big, alpha=0.05, delta=0.05)
    pac_big = rules_big["pac_ltt"]
    marginal_big = rules_big["marginal"]
    assert isinstance(pac_big, ConformalCalibrationResult)
    assert isinstance(marginal_big, ConformalCalibrationResult)
    assert pac_big.certified is True
    tau_pac_big = rule_threshold(pac_big)
    tau_marginal_big = rule_threshold(marginal_big)
    tau_empirical_big = rule_threshold(rules_big["empirical"])
    assert tau_pac_big >= tau_marginal_big >= tau_empirical_big
    assert pac_big.n_calibration == n_components
    assert marginal_big.n_calibration == n_components
    assert pac_big.calibration_unit == "cluster"
    assert marginal_big.calibration_unit == "cluster"


def test_evaluate_threshold_exact_counts_and_boundary() -> None:
    unans = {"q1": 0.5, "q2": 0.9, "q3": 0.7}
    q2c = {"q1": "c1", "q2": "c1", "q3": "c2"}
    answerable = {"a1": 0.95, "a2": 0.4}

    result = evaluate_threshold(
        0.7, unans_query_scores=unans, query_to_component=q2c, answerable_scores=answerable
    )
    # Component units: c1 = max(0.5, 0.9) = 0.9, c2 = 0.7; boundary score == tau -> answered
    assert result["n_components"] == 2
    assert result["component_false"] == 2
    assert result["component_far"] == pytest.approx(1.0)
    # Query level: q2 (0.9) and q3 (0.7, boundary) answered
    assert result["n_unans_queries"] == 3
    assert result["query_false"] == 2
    assert result["query_far"] == pytest.approx(2.0 / 3.0)
    # Coverage: a1 answered, a2 abstained
    assert result["n_answerable"] == 2
    assert result["answered"] == 1
    assert result["coverage"] == pytest.approx(0.5)

    # Stricter threshold flips the boundary query to abstained
    result_above = evaluate_threshold(
        0.71, unans_query_scores=unans, query_to_component=q2c, answerable_scores=answerable
    )
    assert result_above["component_false"] == 1
    assert result_above["query_false"] == 1
    assert result_above["answered"] == 1

    # tau = +inf (non-certifiable split conformal) -> nothing answered
    result_inf = evaluate_threshold(
        math.inf,
        unans_query_scores=unans,
        query_to_component=q2c,
        answerable_scores=answerable,
    )
    assert result_inf["component_false"] == 0
    assert result_inf["query_false"] == 0
    assert result_inf["answered"] == 0
    assert result_inf["coverage"] == 0.0


def test_sanitize_for_json_replaces_non_finite_floats() -> None:
    payload = {
        "tau": math.inf,
        "other": float("-inf"),
        "nan": float("nan"),
        "nested": {"scores": [1.5, float("inf"), {"deep": float("nan")}]},
        "ok": 0.25,
        "text": "keep",
    }
    out = sanitize_for_json(payload)
    assert out["tau"] is None
    assert out["other"] is None
    assert out["nan"] is None
    assert out["nested"]["scores"][1] is None
    assert out["nested"]["scores"][2]["deep"] is None
    assert out["nested"]["scores"][0] == 1.5
    assert out["ok"] == 0.25
    # Strict JSON serialization now succeeds
    serialized = json.dumps(out, allow_nan=False)
    assert "null" in serialized
