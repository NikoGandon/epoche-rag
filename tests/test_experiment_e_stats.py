"""Unit tests for the pure Experiment E statistics helpers (evals/experiment_e_stats.py).

No database, no model, no network.
"""

from __future__ import annotations

import itertools
import math
import random

import pytest
from pydantic import ValidationError

from evals.experiment_e_stats import (
    GateDecisionInputs,
    binomial_upper_tail,
    cp_verified_max_false,
    min_detectable_far,
    paired_bootstrap_auroc_differences,
    preregistered_verdict,
    rank_auroc,
    verify_frozen_thresholds,
)
from evals.loco import linear_quantile
from evals.run_nli_experiment import compute_auroc


def _gate(
    name: str,
    *,
    false: int,
    coverage: float,
    ci: tuple[float, float],
    n_nei_units: int = 209,
) -> GateDecisionInputs:
    return GateDecisionInputs(
        name=name,
        nei_unit_false=false,
        n_nei_units=n_nei_units,
        coverage=coverage,
        delta_auroc_ci=ci,
    )


def test_rank_auroc_hand_cases() -> None:
    assert rank_auroc([0.9, 0.8], [0.2, 0.1]) == pytest.approx(1.0)
    assert rank_auroc([0.1, 0.2], [0.8, 0.9]) == pytest.approx(0.0)
    # All ties -> 0.5 credit everywhere
    assert rank_auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert rank_auroc([0.5], [0.5]) == 0.5
    # Empty class -> None
    assert rank_auroc([], [0.1]) is None
    assert rank_auroc([0.1], []) is None
    assert rank_auroc([], []) is None


def test_rank_auroc_matches_compute_auroc_on_random_heavy_ties() -> None:
    rng = random.Random(20261206)
    for _ in range(50):
        n_pos = rng.randrange(1, 30)
        n_neg = rng.randrange(1, 30)
        # Round to 1 decimal -> many ties
        pos = [round(rng.uniform(0.0, 1.0), 1) for _ in range(n_pos)]
        neg = [round(rng.uniform(0.0, 1.0), 1) for _ in range(n_neg)]
        expected = compute_auroc(pos, neg)
        got = rank_auroc(pos, neg)
        assert expected is not None
        assert got is not None
        assert abs(got - expected) <= 1e-12


def _bootstrap_inputs(
    seed: int = 99,
    n_pos: int = 80,
    n_neg: int = 80,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    rng = random.Random(seed)
    neg = [rng.gauss(0.0, 0.25) for _ in range(n_neg)]
    pos_good = [rng.gauss(1.0, 0.25) for _ in range(n_pos)]
    pos_base = [rng.gauss(0.0, 0.25) for _ in range(n_pos)]
    pos = {"good": pos_good, "base": pos_base}
    negs = {"good": list(neg), "base": list(neg)}
    return pos, negs


def test_bootstrap_output_fields_and_point_estimates() -> None:
    pos, neg = _bootstrap_inputs()
    out = paired_bootstrap_auroc_differences(
        pos,
        neg,
        [("good", "base")],
        n_boot=500,
        seed=0,
        confidences=[0.95, 0.975],
    )
    assert set(out) == {"good_minus_base"}
    entry = out["good_minus_base"]
    assert entry["gate"] == "good"
    assert entry["baseline"] == "base"
    assert entry["auroc_gate"] == rank_auroc(pos["good"], neg["good"])
    assert entry["auroc_baseline"] == rank_auroc(pos["base"], neg["base"])
    assert entry["delta_auroc"] == entry["auroc_gate"] - entry["auroc_baseline"]
    assert entry["n_pos"] == 80
    assert entry["n_neg"] == 80
    assert entry["n_boot"] == 500
    assert entry["seed"] == 0
    assert set(entry["intervals"]) == {"0.95", "0.975"}
    lo95, hi95 = entry["intervals"]["0.95"]
    lo975, hi975 = entry["intervals"]["0.975"]
    # 97.5% interval contains the 95% interval
    assert lo975 <= lo95 <= hi95 <= hi975
    assert 0.0 <= entry["frac_replicates_le_zero"] <= 1.0
    assert isinstance(entry["bootstrap_mean"], float)


def test_bootstrap_deterministic_per_seed_and_differs_across_seeds() -> None:
    pos, neg = _bootstrap_inputs()
    out1 = paired_bootstrap_auroc_differences(
        pos, neg, [("good", "base")], n_boot=300, seed=7, confidences=[0.95, 0.975]
    )
    out2 = paired_bootstrap_auroc_differences(
        pos, neg, [("good", "base")], n_boot=300, seed=7, confidences=[0.95, 0.975]
    )
    assert out1 == out2
    out3 = paired_bootstrap_auroc_differences(
        pos, neg, [("good", "base")], n_boot=300, seed=8, confidences=[0.95, 0.975]
    )
    assert out3["good_minus_base"]["intervals"] != out1["good_minus_base"]["intervals"]


def test_bootstrap_identical_gates_zero_delta() -> None:
    rng = random.Random(5)
    pos = [rng.gauss(0.5, 0.2) for _ in range(40)]
    neg = [rng.gauss(0.3, 0.2) for _ in range(40)]
    out = paired_bootstrap_auroc_differences(
        {"a": pos, "b": list(pos)},
        {"a": neg, "b": list(neg)},
        [("a", "b")],
        n_boot=200,
        seed=0,
        confidences=[0.95],
    )
    entry = out["a_minus_b"]
    assert entry["delta_auroc"] == 0.0
    assert entry["bootstrap_mean"] == 0.0
    assert entry["frac_replicates_le_zero"] == 1.0
    assert entry["intervals"]["0.95"] == [0.0, 0.0]


def test_bootstrap_dominating_gate_positive_lower_bound() -> None:
    pos, neg = _bootstrap_inputs()
    out = paired_bootstrap_auroc_differences(
        pos,
        neg,
        [("good", "base")],
        n_boot=2_000,
        seed=0,
        confidences=[0.95],
    )
    lo, hi = out["good_minus_base"]["intervals"]["0.95"]
    assert lo > 0.0
    assert hi > lo
    assert out["good_minus_base"]["frac_replicates_le_zero"] < 0.05


def test_bootstrap_value_errors() -> None:
    pos, neg = _bootstrap_inputs(n_pos=10, n_neg=10)
    # Lengths differ across gates
    with pytest.raises(ValueError, match="differ across gates"):
        paired_bootstrap_auroc_differences(
            {"a": [0.1, 0.2], "b": [0.1]},
            {"a": [0.3], "b": [0.4]},
            [("a", "b")],
            n_boot=10,
            seed=0,
            confidences=[0.95],
        )
    # Unknown gate in a comparison
    with pytest.raises(ValueError, match="unknown gate"):
        paired_bootstrap_auroc_differences(
            {"a": [0.1]},
            {"a": [0.2]},
            [("a", "zzz")],
            n_boot=10,
            seed=0,
            confidences=[0.95],
        )
    # Empty positive class
    with pytest.raises(ValueError, match="non-empty"):
        paired_bootstrap_auroc_differences(
            {"a": []},
            {"a": [0.2]},
            [("a", "a")],
            n_boot=10,
            seed=0,
            confidences=[0.95],
        )
    # Empty negative class
    with pytest.raises(ValueError, match="non-empty"):
        paired_bootstrap_auroc_differences(
            {"a": [0.1]},
            {"a": []},
            [("a", "a")],
            n_boot=10,
            seed=0,
            confidences=[0.95],
        )
    # n_boot < 1
    with pytest.raises(ValueError, match="n_boot"):
        paired_bootstrap_auroc_differences(
            pos, neg, [("good", "base")], n_boot=0, seed=0, confidences=[0.95]
        )
    # Confidence outside (0, 1)
    for bad in (0.0, 1.0, 1.5, -0.2):
        with pytest.raises(ValueError, match="confidences"):
            paired_bootstrap_auroc_differences(
                pos, neg, [("good", "base")], n_boot=10, seed=0, confidences=[bad]
            )


def test_binomial_upper_tail_edges_and_pmf() -> None:
    assert binomial_upper_tail(0, 10, 0.3) == 1.0
    assert binomial_upper_tail(-3, 10, 0.3) == 1.0
    assert binomial_upper_tail(11, 10, 0.3) == 0.0
    assert binomial_upper_tail(10, 10, 0.3) == pytest.approx(0.3**10, rel=1e-12)
    assert binomial_upper_tail(1, 10, 0.5) == pytest.approx(1.0 - 0.5**10, rel=1e-12)

    def pmf_tail(k: int, n: int, p: float) -> float:
        return sum(math.comb(n, i) * p**i * (1.0 - p) ** (n - i) for i in range(k, n + 1))

    assert binomial_upper_tail(4, 20, 0.25) == pytest.approx(pmf_tail(4, 20, 0.25), rel=1e-12)
    assert binomial_upper_tail(17, 209, 0.097) == pytest.approx(pmf_tail(17, 209, 0.097), rel=1e-9)
    # Non-increasing in k, non-decreasing in p
    tails = [binomial_upper_tail(k, 30, 0.2) for k in range(0, 32)]
    assert all(a >= b for a, b in itertools.pairwise(tails))
    assert binomial_upper_tail(5, 30, 0.1) <= binomial_upper_tail(5, 30, 0.5)


def test_min_detectable_far_known_values() -> None:
    r209 = min_detectable_far(209)
    assert r209["band_count"] == 16
    assert r209["band"] == pytest.approx(16 / 209)
    assert 0.045 < r209["mde_gap"] < 0.049
    assert set(r209) == {
        "n_units",
        "alpha",
        "power",
        "band",
        "band_count",
        "mde_true_far",
        "mde_gap",
    }
    assert r209["n_units"] == 209
    assert r209["mde_true_far"] == pytest.approx(r209["alpha"] + r209["mde_gap"])

    r61 = min_detectable_far(61)
    assert r61["band_count"] == 6
    assert 0.094 < r61["mde_gap"] < 0.098

    r46 = min_detectable_far(46)
    assert r46["band_count"] == 5


def test_min_detectable_far_monotone_in_n() -> None:
    gaps = [min_detectable_far(n)["mde_gap"] for n in (61, 209, 474)]
    assert gaps[0] > gaps[1] > gaps[2]
    assert all(isinstance(g, float) for g in gaps)


def test_cp_verified_max_false_known_values() -> None:
    assert cp_verified_max_false(209) == 5
    assert cp_verified_max_false(61) == 0
    assert cp_verified_max_false(46) == -1


def test_preregistered_verdict_confirmed_by_one_gate_only() -> None:
    candidates = [
        _gate("rr1_prod", false=3, coverage=0.50, ci=(0.01, 0.04)),
        _gate("rr1_nli", false=10, coverage=0.50, ci=(-0.02, 0.01)),
    ]
    out = preregistered_verdict(
        candidates, rerank_nei_unit_false=4, rerank_coverage=0.50, band_count=16
    )
    assert out["verdict"] == "CONFIRMED"
    assert out["confirmed_gates"] == ["rr1_prod"]
    assert out["rerank_passes_S1"] is True
    assert out["band_count"] == 16
    assert out["coverage_floor"] == 0.10
    assert out["noninferiority_margin"] == 0.05
    pg = out["per_gate"]["rr1_prod"]
    assert pg["S1"] is True
    assert pg["S2"] is True
    assert pg["S3_floor"] is True
    assert pg["S3_noninferiority"] is True  # 0.50 >= 0.50 - 0.05
    assert pg["S3"] is True and pg["passes"] is True and pg["refuted"] is False
    assert pg["nei_unit_false"] == 3 and pg["n_nei_units"] == 209
    assert pg["coverage"] == 0.50 and pg["delta_auroc_ci"] == [0.01, 0.04]
    pg2 = out["per_gate"]["rr1_nli"]
    assert pg2["S2"] is False and pg2["passes"] is False and pg2["refuted"] is False


def test_preregistered_verdict_refuted_both_fail_s1() -> None:
    candidates = [
        _gate("a", false=17, coverage=0.90, ci=(0.01, 0.02)),
        _gate("b", false=20, coverage=0.90, ci=(0.0, 0.01)),
    ]
    out = preregistered_verdict(
        candidates, rerank_nei_unit_false=4, rerank_coverage=0.50, band_count=16
    )
    assert out["verdict"] == "REFUTED"
    assert out["confirmed_gates"] == []
    assert all(pg["S1"] is False and pg["refuted"] is True for pg in out["per_gate"].values())


def test_preregistered_verdict_refuted_mixed_reasons() -> None:
    candidates = [
        _gate("a", false=18, coverage=0.90, ci=(0.01, 0.02)),  # fails S1
        _gate("b", false=5, coverage=0.90, ci=(-0.05, -0.01)),  # CI entirely below 0
    ]
    out = preregistered_verdict(
        candidates, rerank_nei_unit_false=4, rerank_coverage=0.50, band_count=16
    )
    assert out["verdict"] == "REFUTED"
    assert out["per_gate"]["a"]["refuted"] is True
    assert out["per_gate"]["b"]["S1"] is True
    assert out["per_gate"]["b"]["S2"] is False
    assert out["per_gate"]["b"]["refuted"] is True


def test_preregistered_verdict_inconclusive_when_s2_fails_without_refutation() -> None:
    candidates = [_gate("a", false=3, coverage=0.50, ci=(-0.01, 0.02))]
    out = preregistered_verdict(
        candidates, rerank_nei_unit_false=4, rerank_coverage=0.50, band_count=16
    )
    assert out["verdict"] == "INCONCLUSIVE"
    pg = out["per_gate"]["a"]
    assert pg["S1"] is True and pg["S2"] is False and pg["passes"] is False
    assert pg["refuted"] is False


def test_preregistered_verdict_noninferiority_only_when_rerank_passes_s1() -> None:
    # Rerank fails S1 -> S3_noninferiority is None, S3 reduces to the floor
    out = preregistered_verdict(
        [_gate("a", false=3, coverage=0.10, ci=(0.01, 0.02))],
        rerank_nei_unit_false=20,
        rerank_coverage=0.90,
        band_count=16,
    )
    assert out["rerank_passes_S1"] is False
    pg = out["per_gate"]["a"]
    assert pg["S3_noninferiority"] is None
    assert pg["S3_floor"] is True  # coverage exactly 0.10 passes the 10% floor
    assert pg["S3"] is True and pg["passes"] is True
    assert out["verdict"] == "CONFIRMED"

    # Rerank passes S1 -> non-inferiority applies: 0.84 < 0.90 - 0.05 = 0.85 -> S3 fails
    out2 = preregistered_verdict(
        [_gate("a", false=3, coverage=0.84, ci=(0.01, 0.02))],
        rerank_nei_unit_false=4,
        rerank_coverage=0.90,
        band_count=16,
    )
    pg2 = out2["per_gate"]["a"]
    assert pg2["S3_noninferiority"] is False
    assert pg2["S3_floor"] is True
    assert pg2["S3"] is False and pg2["passes"] is False
    assert out2["verdict"] == "INCONCLUSIVE"  # not refuted: S1 ok and CI upper > 0

    # Boundary: coverage exactly rerank_coverage - margin passes non-inferiority
    out3 = preregistered_verdict(
        [_gate("a", false=3, coverage=0.85, ci=(0.01, 0.02))],
        rerank_nei_unit_false=4,
        rerank_coverage=0.90,
        band_count=16,
    )
    assert out3["per_gate"]["a"]["S3_noninferiority"] is True
    assert out3["verdict"] == "CONFIRMED"


def test_preregistered_verdict_coverage_floor_boundary() -> None:
    # Just below the floor -> S3_floor False (with rerank failing S1 so S3 = floor only)
    out = preregistered_verdict(
        [_gate("a", false=3, coverage=0.099, ci=(0.01, 0.02))],
        rerank_nei_unit_false=99,
        rerank_coverage=0.0,
        band_count=16,
    )
    pg = out["per_gate"]["a"]
    assert pg["S3_floor"] is False
    assert pg["S3"] is False and pg["passes"] is False
    assert out["verdict"] == "INCONCLUSIVE"
    # Within 1e-12 of the floor still passes
    out2 = preregistered_verdict(
        [_gate("a", false=3, coverage=0.10 - 1e-13, ci=(0.01, 0.02))],
        rerank_nei_unit_false=99,
        rerank_coverage=0.0,
        band_count=16,
    )
    assert out2["per_gate"]["a"]["S3_floor"] is True


def test_preregistered_verdict_value_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        preregistered_verdict([], rerank_nei_unit_false=4, rerank_coverage=0.5, band_count=16)
    with pytest.raises(ValueError, match="duplicate"):
        preregistered_verdict(
            [
                _gate("a", false=1, coverage=0.5, ci=(0.01, 0.02)),
                _gate("a", false=2, coverage=0.5, ci=(0.01, 0.02)),
            ],
            rerank_nei_unit_false=4,
            rerank_coverage=0.5,
            band_count=16,
        )


def test_gate_decision_inputs_validation() -> None:
    with pytest.raises(ValidationError):
        GateDecisionInputs(
            name="a", nei_unit_false=-1, n_nei_units=209, coverage=0.5, delta_auroc_ci=(0.0, 0.1)
        )
    with pytest.raises(ValidationError):
        GateDecisionInputs(
            name="a", nei_unit_false=1, n_nei_units=0, coverage=0.5, delta_auroc_ci=(0.0, 0.1)
        )
    with pytest.raises(ValidationError):
        GateDecisionInputs(
            name="a", nei_unit_false=1, n_nei_units=209, coverage=1.5, delta_auroc_ci=(0.0, 0.1)
        )


FROZEN = {
    "rr1_prod": {"pac_ltt": 0.9443267480671406, "marginal": 0.8959316204361917},
    "rr1_nli": {"pac_ltt": 0.997333, "marginal": 0.9954700000000001},
}


def test_verify_frozen_thresholds_exact_pass() -> None:
    payload = {"frozen_thresholds_from_beir_scifact": FROZEN}
    expected = {"rr1_prod": {"pac_ltt": 0.9443267480671406, "marginal": 0.8959316204361917}}
    checked = verify_frozen_thresholds(payload, expected)
    assert checked == {
        "rr1_prod": {"pac_ltt": 0.9443267480671406, "marginal": 0.8959316204361917}
    }
    # Extra gates/rules in the payload are fine; only the expected sub-mapping is checked
    checked_all = verify_frozen_thresholds(payload, FROZEN)
    assert checked_all == FROZEN


def test_verify_frozen_thresholds_one_ulp_difference_raises() -> None:
    payload = {"frozen_thresholds_from_beir_scifact": FROZEN}
    one_ulp = math.nextafter(0.9443267480671406, math.inf)
    with pytest.raises(ValueError, match="rr1_prod"):
        verify_frozen_thresholds(payload, {"rr1_prod": {"pac_ltt": one_ulp}})
    one_ulp_down = math.nextafter(0.8959316204361917, -math.inf)
    with pytest.raises(ValueError, match="marginal"):
        verify_frozen_thresholds(payload, {"rr1_prod": {"marginal": one_ulp_down}})


def test_verify_frozen_thresholds_missing_entries_raise_and_all_listed() -> None:
    payload = {"frozen_thresholds_from_beir_scifact": FROZEN}
    # Missing gate
    with pytest.raises(ValueError, match="missing gate 'nope'"):
        verify_frozen_thresholds(payload, {"nope": {"pac_ltt": 0.5}})
    # Missing rule
    with pytest.raises(ValueError, match="missing rule"):
        verify_frozen_thresholds(payload, {"rr1_prod": {"other": 1.0}})
    # Missing top-level key
    with pytest.raises(ValueError, match="missing gate"):
        verify_frozen_thresholds({}, {"rr1_prod": {"pac_ltt": 0.9443267480671406}})
    # Every missing/mismatching entry is listed in one error
    with pytest.raises(ValueError) as exc_info:
        verify_frozen_thresholds(
            payload,
            {
                "rr1_prod": {"pac_ltt": 0.123},
                "gone": {"x": 1.0},
                "rr1_nli": {"pac_ltt": 0.997333},
            },
        )
    msg = str(exc_info.value)
    assert "rr1_prod" in msg and "0.123" in msg
    assert "gone" in msg
    # rr1_nli matches exactly, so it is not part of the error
    assert "rr1_nli" not in msg


def test_bootstrap_matches_literal_preregistered_procedure() -> None:
    rng_data = random.Random(7)
    gates = ("b", "a", "c")
    pos = {g: [round(rng_data.random(), 1) for _ in range(9)] for g in gates}
    neg = {g: [round(rng_data.random(), 1) for _ in range(6)] for g in gates}
    comparisons = [("a", "b"), ("c", "b")]
    out = paired_bootstrap_auroc_differences(
        pos, neg, comparisons, n_boot=50, seed=3, confidences=[0.95]
    )
    # Literal reference: Random(seed); pos indices then neg indices; gates in sorted order.
    rng = random.Random(3)
    deltas: dict[str, list[float]] = {"a_minus_b": [], "c_minus_b": []}
    for _ in range(50):
        pos_idx = [rng.randrange(9) for _ in range(9)]
        neg_idx = [rng.randrange(6) for _ in range(6)]
        auc = {}
        for g in sorted({"a", "b", "c"}):
            value = compute_auroc([pos[g][i] for i in pos_idx], [neg[g][j] for j in neg_idx])
            assert value is not None
            auc[g] = value
        deltas["a_minus_b"].append(auc["a"] - auc["b"])
        deltas["c_minus_b"].append(auc["c"] - auc["b"])
    for key, values in deltas.items():
        assert out[key]["bootstrap_mean"] == pytest.approx(sum(values) / len(values), abs=1e-12)
        assert out[key]["intervals"]["0.95"] == pytest.approx(
            [linear_quantile(values, 0.025), linear_quantile(values, 0.975)], abs=1e-12
        )


def test_bootstrap_rejects_duplicate_comparisons() -> None:
    with pytest.raises(ValueError, match="duplicate comparisons"):
        paired_bootstrap_auroc_differences(
            {"a": [0.9], "b": [0.8]},
            {"a": [0.1], "b": [0.2]},
            [("a", "b"), ("a", "b")],
            n_boot=5,
            seed=0,
            confidences=[0.95],
        )
