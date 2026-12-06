"""Non-LLM calibrated abstention gates (empirical, split conformal, conformal LTT, and logistic)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import Field

from epoche.schemas import (
    DecisionStatus,
    GateDecision,
    GuaranteeType,
    ScoredDocument,
    StrictModel,
)


class ConformalCalibrationResult(StrictModel):
    """Result of finite-sample FAR calibration (PAC Learn-then-Test or marginal split conformal)."""

    threshold: float
    empirical_far: float = Field(ge=0.0, le=1.0)
    clopper_pearson_ucb: float = Field(ge=0.0, le=1.0)
    alpha: float = Field(gt=0.0, lt=1.0)
    delta: float = Field(gt=0.0, lt=1.0)
    num_hypotheses: int = Field(ge=1)
    n_calibration: int = Field(ge=1)
    false_answers: int = Field(ge=0)
    certified: bool
    calibration_unit: str = "query"
    n_queries: int | None = Field(default=None, ge=1)
    guarantee: GuaranteeType = GuaranteeType.PAC_LTT
    marginal_far_bound: float | None = Field(default=None, ge=0.0, le=1.0)
    violation_probability: float | None = Field(default=None, ge=0.0, le=1.0)


class LogisticGateModel(StrictModel):
    """Standardized L2-regularized logistic regression gate over retrieval signals."""

    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    l2_reg: float = Field(gt=0.0)

    def score(self, features: Mapping[str, float]) -> float:
        """Return P(answerable | features) in (0, 1)."""
        z = self.bias
        for name, mean, std, weight in zip(
            self.feature_names, self.means, self.stds, self.weights, strict=True
        ):
            val = float(features[name])
            normed = (val - mean) / std if std > 0.0 else 0.0
            z += weight * normed
        return _sigmoid(z)


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def decide_from_score(score: float, *, threshold: float) -> GateDecision:
    """Apply a threshold decision to a precomputed scalar gate score."""
    if not math.isfinite(score):
        return GateDecision(
            status=DecisionStatus.ABSTAINED,
            score=float("-inf"),
            threshold=threshold,
        )
    status = DecisionStatus.ANSWERABLE if score >= threshold else DecisionStatus.ABSTAINED
    return GateDecision(status=status, score=float(score), threshold=threshold)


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
    return decide_from_score(top_score, threshold=threshold)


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


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial CDF P(Bin(n, p) <= k) computed safely in log-space."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lgamma_n1 = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        log_term = (
            lgamma_n1
            - math.lgamma(i + 1)
            - math.lgamma(n - i + 1)
            + i * log_p
            + (n - i) * log_q
        )
        total += math.exp(log_term)
    return min(1.0, total)


def clopper_pearson_upper(k: int, n: int, *, delta: float = 0.05) -> float:
    """Exact one-sided (1 - delta) Clopper-Pearson upper confidence bound on Bin(n, p).

    Returns p_upper such that P(Bin(n, p_upper) <= k) = delta (equivalent to
    ``scipy.stats.beta.ppf(1 - delta, k + 1, n - k)`` for 0 <= k < n).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, {n}], got {k}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    if k == n:
        return 1.0
    if k == 0:
        return 1.0 - math.pow(delta, 1.0 / n)

    lo = 0.0
    hi = 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _binomial_cdf(k, n, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def _aggregate_units(
    unanswerable_scores: Sequence[float],
    cluster_ids: Sequence[str] | None,
) -> tuple[list[float], str]:
    """Aggregate query scores into independent calibration units.

    Without ``cluster_ids``, each query is its own unit (label ``"query"``). With
    ``cluster_ids``, each connected component is one unit whose score is the max of
    its queries' scores (label ``"cluster"``).
    """
    n_queries = len(unanswerable_scores)
    if cluster_ids is not None:
        if len(cluster_ids) != n_queries:
            raise ValueError(
                f"cluster_ids length ({len(cluster_ids)}) must match "
                f"unanswerable_scores length ({n_queries})"
            )
        cluster_max: dict[str, float] = {}
        for cid, score in zip(cluster_ids, unanswerable_scores, strict=True):
            s = float(score)
            if cid not in cluster_max or s > cluster_max[cid]:
                cluster_max[cid] = s
        return list(cluster_max.values()), "cluster"
    return [float(s) for s in unanswerable_scores], "query"


def calibrate_threshold_conformal(
    unanswerable_scores: Sequence[float],
    *,
    cluster_ids: Sequence[str] | None = None,
    max_false_answer_rate: float = 0.05,
    delta: float = 0.05,
    num_hypotheses: int = 1,
) -> ConformalCalibrationResult:
    """Learn-then-Test (LTT) conformal calibration with Clopper-Pearson FAR upper bound.

    Controls the finite-sample False Answer Rate at level ``max_false_answer_rate`` (alpha)
    with probability at least ``1 - delta`` under exchangeability, by testing candidate
    thresholds in fixed-sequence order from most conservative to most permissive.

    When queries are correlated in clusters (e.g., claims and negations sharing a corpus
    document in a bipartite connected component), pass ``cluster_ids`` so Clopper-Pearson
    is evaluated on independent cluster maxima ``max_{q in c} score(q)``. That yields an
    exact finite-sample bound on the cluster-level FAR (``P(any false answer in a random
    unanswerable cluster) <= alpha``), avoiding inflated effective sample sizes.

    When selecting across multiple candidate gates, pass ``num_hypotheses`` (number of gates)
    to apply a Bonferroni correction ``delta / num_hypotheses`` against selection bias.
    """
    if not unanswerable_scores:
        raise ValueError("unanswerable_scores must not be empty")
    if not (0.0 < max_false_answer_rate < 1.0):
        raise ValueError(
            f"max_false_answer_rate must be in (0, 1), got {max_false_answer_rate}"
        )
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if num_hypotheses < 1:
        raise ValueError(f"num_hypotheses must be >= 1, got {num_hypotheses}")

    n_queries = len(unanswerable_scores)
    unit_scores, unit_label = _aggregate_units(unanswerable_scores, cluster_ids)

    n = len(unit_scores)
    eff_delta = delta / num_hypotheses
    max_score = float(max(unit_scores))
    strict_top = math.nextafter(max_score, math.inf)

    # Start at the most conservative threshold (0 false answers on calibration units)
    best_tau = strict_top
    best_k = 0
    best_ucb = clopper_pearson_upper(0, n, delta=eff_delta)
    certified = best_ucb <= max_false_answer_rate

    if certified:
        # Fixed-sequence testing descending along candidate thresholds
        for candidate in sorted(set(unit_scores), reverse=True):
            k = sum(1 for s in unit_scores if s >= candidate)
            ucb = clopper_pearson_upper(k, n, delta=eff_delta)
            if ucb <= max_false_answer_rate:
                best_tau = float(candidate)
                best_k = k
                best_ucb = ucb
            else:
                break

    return ConformalCalibrationResult(
        threshold=best_tau,
        empirical_far=best_k / n,
        clopper_pearson_ucb=best_ucb,
        alpha=max_false_answer_rate,
        delta=delta,
        num_hypotheses=num_hypotheses,
        n_calibration=n,
        false_answers=best_k,
        certified=certified,
        calibration_unit=unit_label,
        n_queries=n_queries,
        guarantee=GuaranteeType.PAC_LTT,
        marginal_far_bound=(best_k + 1) / (n + 1),
        violation_probability=None,
    )


def calibrate_threshold_split_conformal(
    unanswerable_scores: Sequence[float],
    *,
    cluster_ids: Sequence[str] | None = None,
    max_false_answer_rate: float = 0.05,
    report_delta: float = 0.05,
) -> ConformalCalibrationResult:
    """Split conformal calibration with a marginal (in-expectation) FAR guarantee.

    Unlike :func:`calibrate_threshold_conformal`, which gives a high-probability PAC
    guarantee ``P(true FAR > alpha) <= delta``, this sets the threshold just above the
    ``l``-th smallest calibration unit score with ``l = ceil((n + 1)(1 - alpha))``, which
    guarantees ``E[true FAR] <= alpha`` in expectation over the calibration draw
    (classical split conformal). ``clopper_pearson_ucb`` is reported only as an
    informative PAC bound on this threshold, and ``violation_probability`` is the exact
    probability (over the calibration draw, continuous scores) that the true FAR of the
    chosen threshold exceeds ``alpha``.
    """
    if not unanswerable_scores:
        raise ValueError("unanswerable_scores must not be empty")
    if not (0.0 < max_false_answer_rate < 1.0):
        raise ValueError(
            f"max_false_answer_rate must be in (0, 1), got {max_false_answer_rate}"
        )
    if not (0.0 < report_delta < 1.0):
        raise ValueError(f"report_delta must be in (0, 1), got {report_delta}")

    n_queries = len(unanswerable_scores)
    unit_scores, unit_label = _aggregate_units(unanswerable_scores, cluster_ids)

    n = len(unit_scores)
    alpha = max_false_answer_rate
    # Robust to floating-point rounding: n=19, alpha=0.05 -> (20 * 0.95) must give l=19
    order = max(1, math.ceil((n + 1) * (1.0 - alpha) - 1e-12))

    if order > n:
        # Cannot guarantee FAR <= alpha with n units: abstain on everything
        return ConformalCalibrationResult(
            threshold=math.inf,
            empirical_far=0.0,
            clopper_pearson_ucb=clopper_pearson_upper(0, n, delta=report_delta),
            alpha=alpha,
            delta=report_delta,
            num_hypotheses=1,
            n_calibration=n,
            false_answers=0,
            certified=False,
            calibration_unit=unit_label,
            n_queries=n_queries,
            guarantee=GuaranteeType.MARGINAL,
            marginal_far_bound=1.0 / (n + 1),
            violation_probability=None,
        )

    s_l = sorted(unit_scores)[order - 1]
    # Decision rule is "answer iff score >= threshold": the next float above s_(l)
    # answers exactly the units strictly above s_(l) (<= n - l of them)
    threshold = math.nextafter(s_l, math.inf)
    false_answers = sum(1 for s in unit_scores if s >= threshold)

    return ConformalCalibrationResult(
        threshold=threshold,
        empirical_far=false_answers / n,
        clopper_pearson_ucb=clopper_pearson_upper(false_answers, n, delta=report_delta),
        alpha=alpha,
        delta=report_delta,
        num_hypotheses=1,
        n_calibration=n,
        false_answers=false_answers,
        certified=True,
        calibration_unit=unit_label,
        n_queries=n_queries,
        guarantee=GuaranteeType.MARGINAL,
        marginal_far_bound=(false_answers + 1) / (n + 1),
        violation_probability=_binomial_cdf(n - order, n, alpha),
    )


def oracle_far_quantile(n_units: int, *, true_far: float, quantile: float = 0.95) -> float:
    """Evaluation-noise band of a perfectly calibrated gate: ``k / n_units``.

    ``k`` is the smallest integer with ``P(Bin(n_units, true_far) <= k) >= quantile``:
    the FAR observed at the ``quantile``-th centile when evaluating, on ``n_units``
    independent units, a gate whose true FAR is exactly ``true_far``.
    """
    if n_units < 1:
        raise ValueError(f"n_units must be >= 1, got {n_units}")
    if not (0.0 <= true_far <= 1.0):
        raise ValueError(f"true_far must be in [0, 1], got {true_far}")
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")

    for k in range(n_units + 1):
        if _binomial_cdf(k, n_units, true_far) >= quantile:
            return k / n_units
    return 1.0


def extract_gate_features(
    dense_hits: Sequence[ScoredDocument],
    bm25_hits: Sequence[ScoredDocument],
    *,
    reranked_hits: Sequence[ScoredDocument] | None = None,
) -> dict[str, float]:
    """Extract multi-signal Query Performance Prediction (QPP) features for abstention.

    Fast feature set (7 signals, no reranker):
        - ``dense_top1``: top dense cosine similarity
        - ``dense_margin``: gap between rank-1 and rank-2 dense scores
        - ``dense_std_top5``: dispersion of top-5 dense scores
        - ``bm25_top1_log``: ``log1p`` of top BM25 score
        - ``bm25_margin_ratio``: normalized gap ``(s1 - s2) / (s1 + 1e-6)``
        - ``rank_agreement``: 1.0 if dense rank-1 matches BM25 rank-1, else 0.0
        - ``top5_overlap``: fraction of shared doc IDs in top-5 dense & BM25

    When ``reranked_hits`` is provided, adds 3 cross-encoder signals:
        - ``rerank_top1``: top cross-encoder score
        - ``rerank_margin``: gap between rank-1 and rank-2 cross-encoder scores
        - ``rerank_dense_agreement``: 1.0 if reranker rank-1 matches dense rank-1
    """
    dense_scores = [float(d.score) for d in dense_hits]
    bm25_scores = [float(d.score) for d in bm25_hits]

    dense_top1 = dense_scores[0] if dense_scores else 0.0
    dense_top2 = dense_scores[1] if len(dense_scores) > 1 else dense_top1
    dense_margin = dense_top1 - dense_top2

    top5_dense_scores = dense_scores[:5]
    if len(top5_dense_scores) > 1:
        mean_d = sum(top5_dense_scores) / len(top5_dense_scores)
        var_d = sum((s - mean_d) ** 2 for s in top5_dense_scores) / len(top5_dense_scores)
        dense_std_top5 = math.sqrt(var_d)
    else:
        dense_std_top5 = 0.0

    bm25_top1 = max(0.0, bm25_scores[0]) if bm25_scores else 0.0
    bm25_top2 = max(0.0, bm25_scores[1]) if len(bm25_scores) > 1 else bm25_top1
    bm25_top1_log = math.log1p(bm25_top1)
    bm25_margin_ratio = (bm25_top1 - bm25_top2) / (bm25_top1 + 1e-6)

    rank_agreement = (
        1.0
        if (dense_hits and bm25_hits and dense_hits[0].doc_id == bm25_hits[0].doc_id)
        else 0.0
    )
    top5_dense_ids = {d.doc_id for d in dense_hits[:5]}
    top5_bm25_ids = {d.doc_id for d in bm25_hits[:5]}
    top5_overlap = len(top5_dense_ids & top5_bm25_ids) / 5.0

    features: dict[str, float] = {
        "dense_top1": dense_top1,
        "dense_margin": dense_margin,
        "dense_std_top5": dense_std_top5,
        "bm25_top1_log": bm25_top1_log,
        "bm25_margin_ratio": bm25_margin_ratio,
        "rank_agreement": rank_agreement,
        "top5_overlap": top5_overlap,
    }

    if reranked_hits is not None:
        rerank_scores = [float(d.score) for d in reranked_hits]
        rerank_top1 = rerank_scores[0] if rerank_scores else 0.0
        rerank_top2 = rerank_scores[1] if len(rerank_scores) > 1 else rerank_top1
        rerank_margin = rerank_top1 - rerank_top2
        rerank_dense_agreement = (
            1.0
            if (dense_hits and reranked_hits and dense_hits[0].doc_id == reranked_hits[0].doc_id)
            else 0.0
        )
        features["rerank_top1"] = rerank_top1
        features["rerank_margin"] = rerank_margin
        features["rerank_dense_agreement"] = rerank_dense_agreement

    return features


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting."""
    dim = len(rhs)
    aug = [[*row, rhs[i]] for i, row in enumerate(matrix)]

    for col in range(dim):
        pivot = max(range(col, dim), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-15:
            raise ValueError("Singular Hessian encountered during logistic regression fit")
        aug[col], aug[pivot] = aug[pivot], aug[col]

        pivot_val = aug[col][col]
        for r in range(col + 1, dim):
            factor = aug[r][col] / pivot_val
            for c in range(col, dim + 1):
                aug[r][c] -= factor * aug[col][c]

    sol = [0.0] * dim
    for r in range(dim - 1, -1, -1):
        acc = aug[r][dim] - sum(aug[r][c] * sol[c] for c in range(r + 1, dim))
        sol[r] = acc / aug[r][r]
    return sol


def fit_logistic_gate(
    feature_rows: Sequence[Mapping[str, float]],
    labels: Sequence[int],
    *,
    feature_names: Sequence[str] | None = None,
    l2_reg: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> LogisticGateModel:
    """Fit an L2-regularized logistic regression gate via damped Newton-Raphson (IRLS).

    Minimizes:
        ``sum_i log(1 + exp(-y_signed_i * (b + w^T z_i))) + 0.5 * l2_reg * ||w||_2^2``
    where ``z_i`` are z-score standardized features (bias is unpenalized).
    """
    if not feature_rows or len(feature_rows) != len(labels):
        raise ValueError("feature_rows and labels must be non-empty and have equal length")
    if l2_reg <= 0.0:
        raise ValueError(f"l2_reg must be positive, got {l2_reg}")
    label_set = set(labels)
    if not label_set.issubset({0, 1}) or len(label_set) < 2:
        raise ValueError("labels must contain both 0 and 1 classes")

    names = tuple(feature_names) if feature_names is not None else tuple(sorted(feature_rows[0]))
    if not names:
        raise ValueError("At least one feature is required")

    n = len(feature_rows)
    d = len(names)
    raw = [[float(row[name]) for name in names] for row in feature_rows]

    means = [sum(raw[i][j] for i in range(n)) / n for j in range(d)]
    stds: list[float] = []
    for j in range(d):
        var = sum((raw[i][j] - means[j]) ** 2 for i in range(n)) / n
        std = math.sqrt(var)
        stds.append(std if std > 1e-12 else 1.0)

    # Augmented standardized design matrix with trailing 1.0 for unpenalized bias
    x_mat = [
        [(raw[i][j] - means[j]) / stds[j] for j in range(d)] + [1.0]
        for i in range(n)
    ]
    y_vec = [float(y) for y in labels]

    dim = d + 1
    theta = [0.0] * dim

    def _objective(params: Sequence[float]) -> float:
        loss = 0.0
        for i in range(n):
            z = sum(params[j] * x_mat[i][j] for j in range(dim))
            # Numerically stable log(1 + exp(z)) - y * z
            if z >= 0.0:
                loss += z + math.log1p(math.exp(-z)) - y_vec[i] * z
            else:
                loss += math.log1p(math.exp(z)) - y_vec[i] * z
        reg = 0.5 * l2_reg * sum(params[j] ** 2 for j in range(d))
        return loss + reg

    for _ in range(max_iter):
        grad = [0.0] * dim
        hess = [[0.0] * dim for _ in range(dim)]

        for i in range(n):
            xi = x_mat[i]
            z = sum(theta[j] * xi[j] for j in range(dim))
            p = _sigmoid(z)
            diff = p - y_vec[i]
            w_ii = max(p * (1.0 - p), 1e-12)
            for j in range(dim):
                grad[j] += diff * xi[j]
                xij_w = xi[j] * w_ii
                for k in range(j, dim):
                    hess[j][k] += xij_w * xi[k]

        for j in range(dim):
            for k in range(j):
                hess[j][k] = hess[k][j]
        for j in range(d):
            grad[j] += l2_reg * theta[j]
            hess[j][j] += l2_reg
        hess[d][d] += 1e-12  # tiny ridge on bias for numerical stability

        step = _solve_linear_system(hess, [-g for g in grad])
        max_step = max(abs(s) for s in step)

        # Backtracking line search to guarantee monotonic decrease
        base_obj = _objective(theta)
        alpha_ls = 1.0
        while alpha_ls > 1e-8:
            cand = [theta[j] + alpha_ls * step[j] for j in range(dim)]
            if _objective(cand) <= base_obj + 1e-12:
                theta = cand
                break
            alpha_ls *= 0.5

        if max_step * alpha_ls < tol:
            break

    return LogisticGateModel(
        feature_names=names,
        means=tuple(means),
        stds=tuple(stds),
        weights=tuple(theta[:d]),
        bias=theta[d],
        l2_reg=l2_reg,
    )
