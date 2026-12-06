"""Pure statistics helpers for Experiment E (confirmatory rerank -> NLI gate test on CLIMATE-FEVER).

No database and no model access here: every function is deterministic and unit-testable.
Implements the pre-registered rules of ``docs/preregistration_experiment_e.md`` §6-§7:
a fast rank-based AUROC, a paired label-stratified bootstrap of AUROC differences,
binomial upper-tail and minimum-detectable-FAR helpers, the CONFIRMED / REFUTED /
INCONCLUSIVE verdict, and the frozen-threshold check against the Experiment D artifact.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field

from epoche.gate import _binomial_cdf, clopper_pearson_upper, oracle_far_quantile
from epoche.schemas import StrictModel
from evals.loco import linear_quantile


def rank_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float | None:
    """Mann-Whitney AUROC via mid-ranks, in O((n + m) log(n + m)).

    Pools all scores, sorts them, gives tied values the average of their 1-based
    ranks, and returns ``U / (n_pos * n_neg)`` with
    ``U = sum(ranks of pos) - n_pos * (n_pos + 1) / 2``. Identical (up to floating-point
    summation order) to the exact O(n*m) Mann-Whitney statistic with 0.5 tie credit
    (:func:`evals.run_nli_experiment.compute_auroc`). Returns ``None`` if either class
    is empty.
    """
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return None
    pooled: list[tuple[float, int]] = [(float(v), 1) for v in pos_scores]
    pooled.extend((float(v), 0) for v in neg_scores)
    pooled.sort()
    total = n_pos + n_neg
    rank_sum_pos = 0.0
    i = 0
    while i < total:
        value = pooled[i][0]
        j = i + 1
        while j < total and pooled[j][0] == value:
            j += 1
        # 1-based ranks of the tie group [i, j) are i+1 .. j, average (i + j + 1) / 2
        rank_sum_pos += pooled[i:j].count((value, 1)) * ((i + j + 1) / 2.0)
        i = j
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def paired_bootstrap_auroc_differences(
    pos_scores_by_gate: Mapping[str, Sequence[float]],
    neg_scores_by_gate: Mapping[str, Sequence[float]],
    comparisons: Sequence[tuple[str, str]],
    *,
    n_boot: int,
    seed: int,
    confidences: Sequence[float],
) -> dict[str, dict[str, Any]]:
    """Paired, label-stratified bootstrap of AUROC differences (pre-registered, §7 S2).

    ``pos_scores_by_gate[g][i]`` is gate ``g``'s score on answerable item ``i`` (same item
    order for every gate); same for negatives. Each replicate resamples the answerable and
    the NEI items with replacement using the SAME indices for every gate (paired), so the
    AUROC difference within a replicate reflects only the gates, not the sampling noise.

    Resampling procedure (frozen): ``rng = random.Random(seed)``; per replicate draw
    ``pos_idx = [rng.randrange(n_pos) for _ in range(n_pos)]`` first, then
    ``neg_idx = [rng.randrange(n_neg) for _ in range(n_neg)]``; then, for
    every gate appearing in ``comparisons`` (in ``sorted(...)`` order of gate names),
    compute :func:`rank_auroc` on the resampled scores. For each comparison
    ``(gate, baseline)`` record ``auroc_gate - auroc_baseline``.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    for c in confidences:
        if not 0.0 < float(c) < 1.0:
            raise ValueError(f"confidences must be in (0, 1), got {c}")
    pos_lengths = {len(v) for v in pos_scores_by_gate.values()}
    neg_lengths = {len(v) for v in neg_scores_by_gate.values()}
    if len(pos_lengths) > 1 or len(neg_lengths) > 1:
        raise ValueError(
            f"score lengths differ across gates: pos={sorted(pos_lengths)}, "
            f"neg={sorted(neg_lengths)}"
        )
    keys = [f"{gate}_minus_{baseline}" for gate, baseline in comparisons]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate comparisons: {keys}")
    gates = sorted({gate for pair in comparisons for gate in pair})
    for gate in gates:
        if gate not in pos_scores_by_gate or gate not in neg_scores_by_gate:
            raise ValueError(f"comparison references unknown gate {gate!r}")
    if gates:
        n_pos = len(pos_scores_by_gate[gates[0]])
        n_neg = len(neg_scores_by_gate[gates[0]])
    elif pos_scores_by_gate and neg_scores_by_gate:
        n_pos = len(next(iter(pos_scores_by_gate.values())))
        n_neg = len(next(iter(neg_scores_by_gate.values())))
    else:
        n_pos = 0
        n_neg = 0
    if n_pos == 0 or n_neg == 0:
        raise ValueError("both score classes must be non-empty")

    pos_lists = {g: [float(v) for v in pos_scores_by_gate[g]] for g in gates}
    neg_lists = {g: [float(v) for v in neg_scores_by_gate[g]] for g in gates}

    delta_lists: dict[str, list[float]] = {}
    for gate, baseline in comparisons:
        delta_lists[f"{gate}_minus_{baseline}"] = []

    rng = random.Random(seed)
    for _ in range(n_boot):
        pos_idx = [rng.randrange(n_pos) for _ in range(n_pos)]
        neg_idx = [rng.randrange(n_neg) for _ in range(n_neg)]
        aurocs: dict[str, float] = {}
        for g in gates:
            pos_resampled = [pos_lists[g][i] for i in pos_idx]
            neg_resampled = [neg_lists[g][j] for j in neg_idx]
            auroc = rank_auroc(pos_resampled, neg_resampled)
            if auroc is None:
                raise ValueError("rank_auroc returned None for non-empty classes")
            aurocs[g] = auroc
        for gate, baseline in comparisons:
            delta_lists[f"{gate}_minus_{baseline}"].append(aurocs[gate] - aurocs[baseline])

    point: dict[str, float] = {}
    for g in gates:
        auroc = rank_auroc(pos_lists[g], neg_lists[g])
        if auroc is None:
            raise ValueError("rank_auroc returned None for non-empty classes")
        point[g] = auroc

    result: dict[str, dict[str, Any]] = {}
    for gate, baseline in comparisons:
        key = f"{gate}_minus_{baseline}"
        deltas = delta_lists[key]
        intervals = {
            f"{float(c):g}": [
                linear_quantile(deltas, (1.0 - float(c)) / 2.0),
                linear_quantile(deltas, (1.0 + float(c)) / 2.0),
            ]
            for c in confidences
        }
        result[key] = {
            "gate": gate,
            "baseline": baseline,
            "auroc_gate": point[gate],
            "auroc_baseline": point[baseline],
            "delta_auroc": point[gate] - point[baseline],
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_boot": n_boot,
            "seed": seed,
            "bootstrap_mean": sum(deltas) / len(deltas),
            "frac_replicates_le_zero": sum(1 for d in deltas if d <= 0.0) / len(deltas),
            "intervals": intervals,
        }
    return result


def binomial_upper_tail(k: int, n: int, p: float) -> float:
    """Exact upper tail ``P(Bin(n, p) >= k)``, clamped to [0, 1].

    Returns ``1.0`` when ``k <= 0`` and ``0.0`` when ``k > n``.
    """
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    tail = 1.0 - _binomial_cdf(k - 1, n, p)
    return min(1.0, max(0.0, tail))


def min_detectable_far(
    n_units: int,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    quantile: float = 0.95,
) -> dict[str, float | int]:
    """Minimum detectable true unit FAR gap beyond ``alpha`` at the oracle band.

    ``band = oracle_far_quantile(n_units, true_far=alpha, quantile=quantile)`` is the
    evaluation-noise band of a perfectly calibrated gate and ``band_count = round(band *
    n_units)`` the corresponding false-unit count. ``mde_true_far`` is the smallest ``p``
    in ``[alpha, 1]`` with ``P(Bin(n_units, p) > band_count) >= power`` (found by bisection
    to an absolute tolerance of 1e-7; the tail probability is increasing in ``p``).
    """
    band = oracle_far_quantile(n_units, true_far=alpha, quantile=quantile)
    band_count = round(band * n_units)

    def rejection_prob(p: float) -> float:
        return binomial_upper_tail(band_count + 1, n_units, p)

    if rejection_prob(1.0) < power:
        # Degenerate (band_count == n_units): even p = 1 cannot reach the requested power.
        mde = 1.0
    elif rejection_prob(alpha) >= power:
        mde = alpha
    else:
        lo = alpha
        hi = 1.0
        while hi - lo > 1e-7:
            mid = (lo + hi) / 2.0
            if rejection_prob(mid) >= power:
                hi = mid
            else:
                lo = mid
        mde = hi
    return {
        "n_units": n_units,
        "alpha": alpha,
        "power": power,
        "band": band,
        "band_count": band_count,
        "mde_true_far": mde,
        "mde_gap": mde - alpha,
    }


def cp_verified_max_false(n_units: int, *, alpha: float = 0.05, delta: float = 0.05) -> int:
    """Largest ``k`` in ``0..n_units`` with a one-sided Clopper-Pearson upper bound <= ``alpha``.

    This is the strongest false-unit count whose "true FAR <= alpha" claim is verified at
    confidence ``1 - delta`` (Experiment E §7 S1, reported but not required). Returns
    ``-1`` if even ``k = 0`` is not certifiable. ``clopper_pearson_upper`` is increasing in
    ``k``, so the scan stops at the first non-certifiable count.
    """
    if n_units < 1:
        raise ValueError(f"n_units must be >= 1, got {n_units}")
    best = -1
    for k in range(n_units + 1):
        if clopper_pearson_upper(k, n_units, delta=delta) <= alpha:
            best = k
        else:
            break
    return best


class GateDecisionInputs(StrictModel):
    """Pre-registered decision-rule inputs for one co-primary gate (Experiment E §7)."""

    name: str
    nei_unit_false: int = Field(ge=0)
    n_nei_units: int = Field(ge=1)
    coverage: float = Field(ge=0.0, le=1.0)
    delta_auroc_ci: tuple[float, float]  # (lower, upper) of the 97.5% paired-bootstrap CI vs rerank


def preregistered_verdict(
    candidates: Sequence[GateDecisionInputs],
    *,
    rerank_nei_unit_false: int,
    rerank_coverage: float,
    band_count: int,
    coverage_floor: float = 0.10,
    noninferiority_margin: float = 0.05,
) -> dict[str, Any]:
    """Apply the pre-registered CONFIRMED / REFUTED / INCONCLUSIVE rule (Experiment E §7).

    Per gate: S1 = ``nei_unit_false <= band_count`` (safety transfer within the oracle
    band); S2 = ``delta_auroc_ci[0] > 0`` (separability beyond rerank); S3 = coverage above
    the floor AND, only if the rerank baseline itself passes S1, within
    ``noninferiority_margin`` of the rerank coverage. ``passes = S1 and S2 and S3``;
    ``refuted = (not S1) or (delta_auroc_ci[1] < 0)``. CONFIRMED if any gate passes, else
    REFUTED if every gate is refuted, else INCONCLUSIVE.
    """
    if not candidates:
        raise ValueError("candidates must not be empty")
    names = [c.name for c in candidates]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate candidate names: {duplicates}")

    rerank_passes_S1 = rerank_nei_unit_false <= band_count
    per_gate: dict[str, dict[str, Any]] = {}
    confirmed_gates: list[str] = []
    all_refuted = True
    for c in candidates:
        s1 = c.nei_unit_false <= band_count
        s2 = c.delta_auroc_ci[0] > 0.0
        s3_floor = c.coverage >= coverage_floor - 1e-12
        s3_noninferiority: bool | None
        if rerank_passes_S1:
            s3_noninferiority = c.coverage >= rerank_coverage - noninferiority_margin - 1e-12
        else:
            s3_noninferiority = None
        s3 = s3_floor and (s3_noninferiority is None or s3_noninferiority)
        passes = s1 and s2 and s3
        refuted = (not s1) or (c.delta_auroc_ci[1] < 0.0)
        if passes:
            confirmed_gates.append(c.name)
        if not refuted:
            all_refuted = False
        per_gate[c.name] = {
            "S1": s1,
            "S2": s2,
            "S3_floor": s3_floor,
            "S3_noninferiority": s3_noninferiority,
            "S3": s3,
            "passes": passes,
            "refuted": refuted,
            "nei_unit_false": c.nei_unit_false,
            "n_nei_units": c.n_nei_units,
            "coverage": c.coverage,
            "delta_auroc_ci": [c.delta_auroc_ci[0], c.delta_auroc_ci[1]],
        }

    if confirmed_gates:
        verdict = "CONFIRMED"
    elif all_refuted:
        verdict = "REFUTED"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "verdict": verdict,
        "confirmed_gates": confirmed_gates,
        "rerank_passes_S1": rerank_passes_S1,
        "band_count": band_count,
        "coverage_floor": coverage_floor,
        "noninferiority_margin": noninferiority_margin,
        "per_gate": per_gate,
    }


def verify_frozen_thresholds(
    experiment_d_payload: Mapping[str, Any],
    expected: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Check ``frozen_thresholds_from_beir_scifact`` against the pre-registered values (§5).

    Every gate and rule in ``expected`` must be present with EXACT float equality (the
    thresholds were frozen before any CLIMATE-FEVER score was computed, so even a 1-ulp
    difference means the wrong artifact is being read). Raises ``ValueError`` listing every
    missing or mismatching entry; otherwise returns the checked sub-mapping.
    """
    frozen_raw = experiment_d_payload.get("frozen_thresholds_from_beir_scifact")
    frozen: Mapping[str, Any] = frozen_raw if isinstance(frozen_raw, Mapping) else {}
    problems: list[str] = []
    checked: dict[str, dict[str, float]] = {}
    for gate, rules in expected.items():
        gate_rules = frozen.get(gate)
        if not isinstance(gate_rules, Mapping):
            problems.append(f"missing gate {gate!r} in frozen_thresholds_from_beir_scifact")
            continue
        checked[gate] = {}
        for rule, want in rules.items():
            if rule not in gate_rules:
                problems.append(f"missing rule {rule!r} for gate {gate!r}")
                continue
            got = gate_rules[rule]
            if not isinstance(got, (int, float)) or isinstance(got, bool) or got != want:
                problems.append(
                    f"gate {gate!r} rule {rule!r}: expected {want!r} exactly, got {got!r}"
                )
                continue
            checked[gate][rule] = float(got)
    if problems:
        raise ValueError("frozen threshold mismatch: " + "; ".join(problems))
    return checked
