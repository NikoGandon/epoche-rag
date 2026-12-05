"""Unit tests for the abstention gate (src/epoche/gate.py)."""

from __future__ import annotations

import math
import random

import pytest
from scipy.stats import binom as scipy_binom  # type: ignore[import-untyped]

from epoche.gate import (
    calibrate_threshold,
    calibrate_threshold_conformal,
    calibrate_threshold_split_conformal,
    clopper_pearson_upper,
    decide,
    decide_from_score,
    extract_gate_features,
    fit_logistic_gate,
    oracle_far_quantile,
)
from epoche.schemas import DecisionStatus, GuaranteeType, ScoredDocument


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


def test_decide_from_score_handles_non_finite() -> None:
    d_nan = decide_from_score(float("nan"), threshold=0.5)
    assert d_nan.status == DecisionStatus.ABSTAINED
    assert math.isinf(d_nan.score) and d_nan.score < 0

    d_ok = decide_from_score(0.75, threshold=0.5)
    assert d_ok.status == DecisionStatus.ANSWERABLE
    assert d_ok.score == pytest.approx(0.75)


def test_clopper_pearson_upper_exact_properties() -> None:
    # Closed form for k=0: 1 - delta^(1/n)
    ub0 = clopper_pearson_upper(0, 234, delta=0.05)
    assert ub0 == pytest.approx(1.0 - (0.05 ** (1.0 / 234)), rel=1e-12)

    # Full failures -> 1.0
    assert clopper_pearson_upper(10, 10, delta=0.05) == pytest.approx(1.0)

    # Exact reference values for n=234, delta=0.05 (Beta(k+1, n-k) 95% quantile):
    # k=6 -> UCB ~0.049978 <= 0.05; k=7 -> UCB ~0.05543 > 0.05
    ub6 = clopper_pearson_upper(6, 234, delta=0.05)
    ub7 = clopper_pearson_upper(7, 234, delta=0.05)
    assert ub6 <= 0.05
    assert ub7 > 0.05
    assert ub6 == pytest.approx(0.049978391232914, abs=1e-12)

    # Monotone in k and inversely monotone in delta
    assert clopper_pearson_upper(5, 234, delta=0.05) < ub6 < ub7
    assert clopper_pearson_upper(5, 234, delta=0.05 / 3) > clopper_pearson_upper(
        5, 234, delta=0.05
    )

    with pytest.raises(ValueError):
        clopper_pearson_upper(-1, 10, delta=0.05)
    with pytest.raises(ValueError):
        clopper_pearson_upper(11, 10, delta=0.05)
    with pytest.raises(ValueError):
        clopper_pearson_upper(1, 0, delta=0.05)
    with pytest.raises(ValueError):
        clopper_pearson_upper(1, 10, delta=1.0)


def test_calibrate_threshold_conformal_ltt_and_bonferroni() -> None:
    # 234 distinct unanswerable scores (matching SciFact train unanswerable count)
    scores = [float(i) / 234.0 for i in range(1, 235)]

    res_m1 = calibrate_threshold_conformal(
        scores, max_false_answer_rate=0.05, delta=0.05, num_hypotheses=1
    )
    assert res_m1.certified is True
    assert res_m1.clopper_pearson_ucb <= 0.05
    assert res_m1.false_answers == 6
    assert res_m1.empirical_far == pytest.approx(6 / 234)
    # Conformal threshold must be strictly stricter than empirical threshold (k=11)
    tau_emp = calibrate_threshold(scores, max_false_answer_rate=0.05)
    assert res_m1.threshold > tau_emp

    # Bonferroni m=3 must be at least as conservative as m=1
    res_m3 = calibrate_threshold_conformal(
        scores, max_false_answer_rate=0.05, delta=0.05, num_hypotheses=3
    )
    assert res_m3.certified is True
    assert res_m3.clopper_pearson_ucb <= 0.05
    assert res_m3.false_answers <= res_m1.false_answers
    assert res_m3.threshold >= res_m1.threshold

    # Small sample (n=20) cannot certify FAR <= 0.05 at delta=0.05 even with k=0
    small = [0.1 * i for i in range(1, 21)]
    res_small = calibrate_threshold_conformal(
        small, max_false_answer_rate=0.05, delta=0.05, num_hypotheses=1
    )
    assert res_small.certified is False
    assert res_small.false_answers == 0
    assert res_small.threshold > max(small)


def test_calibrate_threshold_conformal_cluster_level() -> None:
    # 147 independent clusters (matching SciFact train unanswerable components),
    # each with 2 correlated queries -> 294 queries total, but n_calibration must be 147.
    scores: list[float] = []
    cluster_ids: list[str] = []
    for i in range(1, 148):
        s_hi = i / 147.0
        s_lo = max(0.0, s_hi - 0.002)
        scores.extend([s_hi, s_lo])
        cluster_ids.extend([f"c{i:03d}", f"c{i:03d}"])

    res_m1 = calibrate_threshold_conformal(
        scores,
        cluster_ids=cluster_ids,
        max_false_answer_rate=0.05,
        delta=0.05,
        num_hypotheses=1,
    )
    assert res_m1.calibration_unit == "cluster"
    assert res_m1.n_calibration == 147
    assert res_m1.n_queries == 294
    assert res_m1.certified is True
    assert res_m1.false_answers == 2  # k=2 -> ucb ~0.0422 <= 0.05; k=3 -> ~0.0519 > 0.05
    assert res_m1.clopper_pearson_ucb <= 0.05

    res_m3 = calibrate_threshold_conformal(
        scores,
        cluster_ids=cluster_ids,
        max_false_answer_rate=0.05,
        delta=0.05,
        num_hypotheses=3,
    )
    assert res_m3.false_answers == 1  # k=1 -> ucb ~0.0404 <= 0.05; k=2 -> ~0.0517 > 0.05
    assert res_m3.threshold > res_m1.threshold

    # Cluster-level threshold must be strictly stricter than naive query-level on correlated pairs
    res_naive = calibrate_threshold_conformal(
        scores, max_false_answer_rate=0.05, delta=0.05, num_hypotheses=1
    )
    assert res_m1.threshold > res_naive.threshold

    with pytest.raises(ValueError, match="cluster_ids"):
        calibrate_threshold_conformal(scores, cluster_ids=cluster_ids[:-1])


def test_extract_gate_features_fast_and_full() -> None:
    dense = [
        ScoredDocument(doc_id="d1", score=0.90),
        ScoredDocument(doc_id="d2", score=0.70),
        ScoredDocument(doc_id="d3", score=0.60),
    ]
    bm25 = [
        ScoredDocument(doc_id="d1", score=10.0),
        ScoredDocument(doc_id="d4", score=5.0),
    ]
    reranked = [
        ScoredDocument(doc_id="d2", score=0.95),
        ScoredDocument(doc_id="d1", score=0.80),
    ]

    fast = extract_gate_features(dense, bm25)
    assert fast["dense_top1"] == pytest.approx(0.90)
    assert fast["dense_margin"] == pytest.approx(0.20)
    assert fast["dense_std_top5"] > 0.0
    assert fast["bm25_top1_log"] == pytest.approx(math.log1p(10.0))
    assert fast["bm25_margin_ratio"] == pytest.approx(5.0 / (10.0 + 1e-6))
    assert fast["rank_agreement"] == pytest.approx(1.0)
    assert fast["top5_overlap"] == pytest.approx(1.0 / 5.0)
    assert "rerank_top1" not in fast

    full = extract_gate_features(dense, bm25, reranked_hits=reranked)
    assert full["rerank_top1"] == pytest.approx(0.95)
    assert full["rerank_margin"] == pytest.approx(0.15)
    assert full["rerank_dense_agreement"] == pytest.approx(0.0)

    # Empty lists do not crash
    empty = extract_gate_features([], [], reranked_hits=[])
    assert empty["dense_top1"] == 0.0
    assert empty["rank_agreement"] == 0.0
    assert empty["rerank_top1"] == 0.0


def test_fit_logistic_gate_learns_separation_and_stationarity() -> None:
    rows = [
        {"x1": 0.90, "x2": 0.25},
        {"x1": 0.85, "x2": 0.20},
        {"x1": 0.88, "x2": 0.18},
        {"x1": 0.82, "x2": 0.15},
        {"x1": 0.55, "x2": 0.02},
        {"x1": 0.60, "x2": 0.04},
        {"x1": 0.50, "x2": 0.01},
        {"x1": 0.62, "x2": 0.03},
    ]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]

    model = fit_logistic_gate(rows, labels, feature_names=("x1", "x2"), l2_reg=1.0)
    assert len(model.weights) == 2
    assert all(w > 0.0 for w in model.weights)

    pos_scores = [model.score(r) for r, y in zip(rows, labels, strict=True) if y == 1]
    neg_scores = [model.score(r) for r, y in zip(rows, labels, strict=True) if y == 0]
    assert min(pos_scores) > max(neg_scores)
    assert all(0.0 < s < 1.0 for s in pos_scores + neg_scores)

    # Verify KKT optimality: gradient w.r.t. unpenalized bias is zero (sum(p_i - y_i) == 0)
    all_probs = [model.score(r) for r in rows]
    bias_grad = sum(p - y for p, y in zip(all_probs, labels, strict=True))
    assert bias_grad == pytest.approx(0.0, abs=1e-8)

    with pytest.raises(ValueError):
        fit_logistic_gate([], [])
    with pytest.raises(ValueError):
        fit_logistic_gate(rows[:4], [1, 1, 1, 1])


def test_guarantee_type_enum_values() -> None:
    assert GuaranteeType.PAC_LTT.value == "pac_ltt"
    assert GuaranteeType.MARGINAL.value == "marginal"
    assert GuaranteeType.EMPIRICAL.value == "empirical"
    assert set(GuaranteeType) == {
        GuaranteeType.PAC_LTT,
        GuaranteeType.MARGINAL,
        GuaranteeType.EMPIRICAL,
    }


def test_calibrate_threshold_split_conformal_quantile_levels() -> None:
    # n=115, alpha=0.05 -> l = ceil(116 * 0.95) = 111 -> exactly n - l = 4 units above
    scores_115 = [float(i) for i in range(1, 116)]
    res_115 = calibrate_threshold_split_conformal(scores_115, max_false_answer_rate=0.05)
    assert res_115.certified is True
    assert res_115.n_calibration == 115
    assert res_115.false_answers == 4
    assert res_115.empirical_far == pytest.approx(4 / 115)
    assert sum(1 for s in scores_115 if s >= res_115.threshold) == 4

    # n=172 -> l = ceil(173 * 0.95) = 165 -> 7 units above
    scores_172 = [float(i) for i in range(1, 173)]
    res_172 = calibrate_threshold_split_conformal(scores_172, max_false_answer_rate=0.05)
    assert res_172.certified is True
    assert res_172.false_answers == 7
    assert sum(1 for s in scores_172 if s >= res_172.threshold) == 7

    # n=19 -> l = 19 (robust to float rounding of 20 * 0.95) -> certified, 0 above
    scores_19 = [float(i) for i in range(1, 20)]
    res_19 = calibrate_threshold_split_conformal(scores_19, max_false_answer_rate=0.05)
    assert res_19.certified is True
    assert res_19.false_answers == 0
    assert res_19.threshold > max(scores_19)

    # n=18 -> l = 19 > n -> cannot guarantee -> threshold = inf, not certified
    scores_18 = [float(i) for i in range(1, 19)]
    res_18 = calibrate_threshold_split_conformal(scores_18, max_false_answer_rate=0.05)
    assert res_18.certified is False
    assert res_18.threshold == math.inf
    assert res_18.false_answers == 0
    assert res_18.empirical_far == 0.0
    assert res_18.violation_probability is None
    # inf threshold abstains on every finite score
    assert decide_from_score(0.99, threshold=res_18.threshold).status == DecisionStatus.ABSTAINED

    with pytest.raises(ValueError):
        calibrate_threshold_split_conformal([], max_false_answer_rate=0.05)
    with pytest.raises(ValueError):
        calibrate_threshold_split_conformal([0.1, 0.2], max_false_answer_rate=0.0)
    with pytest.raises(ValueError):
        calibrate_threshold_split_conformal([0.1, 0.2], max_false_answer_rate=1.0)
    with pytest.raises(ValueError):
        calibrate_threshold_split_conformal([0.1, 0.2], report_delta=0.0)
    with pytest.raises(ValueError):
        calibrate_threshold_split_conformal([0.1, 0.2], report_delta=1.0)


def test_calibrate_threshold_split_conformal_ties() -> None:
    # n=20, alpha=0.05 -> l = ceil(21 * 0.95) = 20 -> threshold strictly above the top score
    scores = [0.1] * 10 + [0.9] * 10
    res = calibrate_threshold_split_conformal(scores, max_false_answer_rate=0.05)
    assert res.certified is True
    assert res.n_calibration == 20
    assert res.threshold > 0.9
    assert res.false_answers == 0
    assert sum(1 for s in scores if s >= res.threshold) == 0


def test_calibrate_threshold_split_conformal_cluster_aggregation() -> None:
    # 115 clusters of 2 correlated queries -> 230 queries but 115 calibration units
    scores: list[float] = []
    cluster_ids: list[str] = []
    for i in range(1, 116):
        s_hi = i / 115.0
        s_lo = max(0.0, s_hi - 0.001)
        scores.extend([s_hi, s_lo])
        cluster_ids.extend([f"c{i:03d}", f"c{i:03d}"])

    res = calibrate_threshold_split_conformal(
        scores, cluster_ids=cluster_ids, max_false_answer_rate=0.05
    )
    assert res.calibration_unit == "cluster"
    assert res.n_calibration == 115
    assert res.n_queries == 230
    assert res.certified is True
    # Cluster maxima are 1/115 .. 1.0; l = 111 -> 4 cluster maxima above the threshold
    assert res.false_answers == 4

    with pytest.raises(ValueError, match="cluster_ids"):
        calibrate_threshold_split_conformal(scores, cluster_ids=cluster_ids[:-1])


def test_split_conformal_violation_probability_matches_scipy() -> None:
    scores = [float(i) for i in range(1, 116)]
    res = calibrate_threshold_split_conformal(scores, max_false_answer_rate=0.05)
    assert res.certified is True
    assert res.violation_probability is not None
    # P(Bin(115, 0.05) <= n - l = 4) ~ 0.31
    assert res.violation_probability == pytest.approx(0.31, abs=0.01)
    assert res.violation_probability == pytest.approx(scipy_binom.cdf(4, 115, 0.05), rel=1e-9)


def test_calibration_results_report_guarantee_and_marginal_bound() -> None:
    scores = [float(i) / 234.0 for i in range(1, 235)]

    # LTT keeps its PAC guarantee and reports no violation probability
    res_ltt = calibrate_threshold_conformal(scores, max_false_answer_rate=0.05, delta=0.05)
    assert res_ltt.guarantee == GuaranteeType.PAC_LTT
    assert res_ltt.violation_probability is None
    assert res_ltt.marginal_far_bound == (res_ltt.false_answers + 1) / (res_ltt.n_calibration + 1)

    # Split conformal reports the marginal guarantee with the same (k + 1) / (n + 1) bound
    res_split = calibrate_threshold_split_conformal(scores, max_false_answer_rate=0.05)
    assert res_split.guarantee == GuaranteeType.MARGINAL
    assert res_split.marginal_far_bound == (
        res_split.false_answers + 1
    ) / (res_split.n_calibration + 1)
    assert res_split.marginal_far_bound <= 0.05 + 1.0 / (res_split.n_calibration + 1)


def test_split_conformal_marginal_validity_monte_carlo() -> None:
    rng = random.Random(20250607)
    n = 50
    alpha = 0.05
    reps = 2000
    false_answers = 0
    for _ in range(reps):
        cal_scores = [rng.random() for _ in range(n)]
        test_score = rng.random()
        res = calibrate_threshold_split_conformal(cal_scores, max_false_answer_rate=alpha)
        if test_score >= res.threshold:
            false_answers += 1
    # Marginal guarantee E[FAR] <= alpha must hold up to Monte-Carlo noise
    assert false_answers / reps <= alpha + 0.015


def test_oracle_far_quantile_reference_and_validation() -> None:
    # Smallest k with P(Bin(57, 0.05) <= k) >= 0.95 is k = 6
    val = oracle_far_quantile(57, true_far=0.05)
    assert val == pytest.approx(6 / 57)
    assert val * 57 == 6
    assert scipy_binom.cdf(5, 57, 0.05) < 0.95 <= scipy_binom.cdf(6, 57, 0.05)

    # Degenerate true FAR values
    assert oracle_far_quantile(10, true_far=0.0) == 0.0
    assert oracle_far_quantile(10, true_far=1.0) == 1.0

    with pytest.raises(ValueError):
        oracle_far_quantile(0, true_far=0.05)
    with pytest.raises(ValueError):
        oracle_far_quantile(-3, true_far=0.05)
    with pytest.raises(ValueError):
        oracle_far_quantile(57, true_far=-0.01)
    with pytest.raises(ValueError):
        oracle_far_quantile(57, true_far=1.01)
    with pytest.raises(ValueError):
        oracle_far_quantile(57, true_far=0.05, quantile=0.0)
    with pytest.raises(ValueError):
        oracle_far_quantile(57, true_far=0.05, quantile=1.0)
