"""Experiment B extensions: Conformal LTT calibration & multi-signal logistic gates.

Evaluated on the exact same zero-leakage ``scifact_abstention`` split as Experiment B:
1. Conformal Risk Control / Learn-then-Test (Clopper-Pearson upper confidence bound,
   alpha=0.05, delta=0.05) on ``dense_cosine`` and ``bge-reranker-base`` (single-gate
   and 3-gate Bonferroni correction against selection bias).
2. Multi-signal L2-regularized logistic gates using Query Performance Prediction (QPP)
   features:
   - ``multisignal_fast`` (7 signals from dense + BM25, ~8 ms, no cross-encoder)
   - ``multisignal_full`` (10 signals adding ``bge-reranker-base`` top-1, margin, agreement)
   To prevent overfitting between weight estimation and threshold calibration, thresholds
   are calibrated strictly on 5-fold component-grouped out-of-fold (OOF) predictions on
   ``train``, then frozen and evaluated once on ``test``.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from epoche.config import Settings
from epoche.db import connect, count_embedded_documents, fetch_all_documents
from epoche.embeddings import BgeEmbedder, DenseRetriever
from epoche.fusion import reciprocal_rank_fusion
from epoche.gate import (
    LogisticGateModel,
    calibrate_threshold,
    calibrate_threshold_conformal,
    decide_from_score,
    extract_gate_features,
    fit_logistic_gate,
)
from epoche.lexical import Bm25Retriever
from epoche.reranker import CrossEncoderReranker
from epoche.schemas import DecisionStatus, ScoredDocument
from evals.download_scifact import load_qrels, load_queries
from evals.metrics import AbstentionOutcome, abstention_metrics
from evals.run_abstention import (
    _summarize_with_bootstrap,
)
from evals.run_retrieval import detect_hardware
from evals.score_cache import (
    ScoreCacheKey,
    cache_path_for,
    compute_corpus_hash,
    score_with_cache,
)
from evals.split_unanswerable import (
    UnanswerableSplit,
    map_queries_to_components,
    partition_unanswerable_components,
    verify_disjoint_cal_eval,
    verify_zero_leakage,
)

FAST_FEATURE_NAMES: tuple[str, ...] = (
    "dense_top1",
    "dense_margin",
    "dense_std_top5",
    "bm25_top1_log",
    "bm25_margin_ratio",
    "rank_agreement",
    "top5_overlap",
)

FULL_FEATURE_NAMES: tuple[str, ...] = (
    *FAST_FEATURE_NAMES,
    "rerank_top1",
    "rerank_margin",
    "rerank_dense_agreement",
)


def _retrieve_full_signals(
    qids: Sequence[str],
    queries: dict[str, str],
    dense: DenseRetriever,
    bm25: Bm25Retriever,
    *,
    retrieval_candidates: int,
    rrf_k: int,
    rerank_candidates: int,
) -> tuple[
    dict[str, list[ScoredDocument]],
    dict[str, list[ScoredDocument]],
    dict[str, list[ScoredDocument]],
]:
    """Return ``(dense_top100, bm25_top100, rrf_top20)`` per query."""
    dense_runs: dict[str, list[ScoredDocument]] = {}
    bm25_runs: dict[str, list[ScoredDocument]] = {}
    rrf_top20: dict[str, list[ScoredDocument]] = {}
    for qid in qids:
        qtext = queries[qid]
        d_hits = dense.search(qtext, top_k=retrieval_candidates)
        b_hits = bm25.search(qtext, top_k=retrieval_candidates)
        fused = reciprocal_rank_fusion([d_hits, b_hits], k=rrf_k, top_k=rerank_candidates)
        dense_runs[qid] = d_hits
        bm25_runs[qid] = b_hits
        rrf_top20[qid] = fused
    return dense_runs, bm25_runs, rrf_top20


def _evaluate_scalar_scores(
    qids: Sequence[str],
    scores_by_qid: dict[str, float],
    unanswerable_set: set[str],
    qrels: dict[str, dict[str, int]],
    citable_lists: dict[str, list[ScoredDocument]],
    *,
    threshold: float,
    answer_top_k: int = 5,
) -> tuple[list[AbstentionOutcome], list[dict[str, Any]]]:
    """Evaluate scalar gate scores against a frozen threshold."""
    outcomes: list[AbstentionOutcome] = []
    records: list[dict[str, Any]] = []
    for qid in qids:
        is_answerable = qid not in unanswerable_set
        decision = decide_from_score(scores_by_qid[qid], threshold=threshold)
        answered = decision.status == DecisionStatus.ANSWERABLE

        top_ids = {d.doc_id for d in citable_lists[qid][:answer_top_k]}
        rel_ids = {d for d, s in qrels[qid].items() if s > 0} if is_answerable else set()
        has_rel_top_k = bool(is_answerable and (top_ids & rel_ids))

        if not answered:
            outcome_label = "abstained"
        elif has_rel_top_k:
            outcome_label = "supported_answer"
        else:
            outcome_label = "unsupported_answer"

        outcomes.append(
            AbstentionOutcome(
                query_id=qid,
                is_answerable=is_answerable,
                answered=answered,
                has_relevant_in_top_k=has_rel_top_k,
            )
        )
        records.append(
            {
                "query_id": qid,
                "is_answerable": is_answerable,
                "score": round(decision.score, 6),
                "answered": answered,
                "has_relevant_in_top_5": has_rel_top_k,
                "outcome": outcome_label,
            }
        )
    return outcomes, records


def _build_component_grouped_folds(
    cal_qids: Sequence[str],
    cal_unans_set: set[str],
    qid_to_comp: Mapping[str, str],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    """Assign calibration queries to ``n_folds`` grouped by bipartite connected component.

    Guarantees queries sharing a relevant document are never split across train/val folds,
    while balancing answerable and unanswerable components across folds.
    """
    by_comp: dict[str, list[str]] = defaultdict(list)
    for qid in cal_qids:
        by_comp[qid_to_comp[qid]].append(qid)

    ans_comps = [
        (cid, sorted(qs))
        for cid, qs in sorted(by_comp.items())
        if qs[0] not in cal_unans_set
    ]
    unans_comps = [
        (cid, sorted(qs))
        for cid, qs in sorted(by_comp.items())
        if qs[0] in cal_unans_set
    ]

    rng = random.Random(seed)
    rng.shuffle(ans_comps)
    rng.shuffle(unans_comps)

    # Greedy bin-packing by component size for balanced folds per stratum
    fold_of_qid: dict[str, int] = {}
    for stratum in (ans_comps, unans_comps):
        stratum_sorted = sorted(stratum, key=lambda item: (-len(item[1]), item[0]))
        fold_sizes = [0] * n_folds
        for _cid, qs in stratum_sorted:
            target_fold = min(range(n_folds), key=lambda f: fold_sizes[f])
            for qid in qs:
                fold_of_qid[qid] = target_fold
            fold_sizes[target_fold] += len(qs)
    return fold_of_qid


def _cross_fit_logistic_gate(
    train_qids: Sequence[str],
    train_features: dict[str, dict[str, float]],
    train_unans_set: set[str],
    fold_of_qid: dict[str, int],
    *,
    feature_names: Sequence[str],
    l2_reg: float = 1.0,
) -> tuple[dict[str, float], LogisticGateModel]:
    """Produce component-grouped OOF scores on train and fit final model on all train."""
    n_folds = max(fold_of_qid.values()) + 1
    oof_scores: dict[str, float] = {}

    for val_fold in range(n_folds):
        fit_qids = [q for q in train_qids if fold_of_qid[q] != val_fold]
        val_qids = [q for q in train_qids if fold_of_qid[q] == val_fold]

        fit_rows = [train_features[q] for q in fit_qids]
        fit_labels = [0 if q in train_unans_set else 1 for q in fit_qids]
        fold_model = fit_logistic_gate(
            fit_rows,
            fit_labels,
            feature_names=feature_names,
            l2_reg=l2_reg,
        )
        for q in val_qids:
            oof_scores[q] = fold_model.score(train_features[q])

    full_rows = [train_features[q] for q in train_qids]
    full_labels = [0 if q in train_unans_set else 1 for q in train_qids]
    final_model = fit_logistic_gate(
        full_rows,
        full_labels,
        feature_names=feature_names,
        l2_reg=l2_reg,
    )
    return oof_scores, final_model


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile in [0, 1] over a pre-sorted non-empty sequence."""
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _quantile_summary(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(v) for v in values)
    return {
        "median": round(_quantile(ordered, 0.50), 4),
        "p05": round(_quantile(ordered, 0.05), 4),
        "p95": round(_quantile(ordered, 0.95), 4),
    }


def _evaluate_sweep_point(
    *,
    eval_ans_qids: Sequence[str],
    eval_unans_qids: Sequence[str],
    scores_by_qid: Mapping[str, float],
    has_rel_top5: Mapping[str, bool],
    qid_to_comp: Mapping[str, str],
    threshold: float,
) -> tuple[float, float, float, float]:
    """Fast scalar evaluation returning ``(coverage, query_far, cluster_far, precision)``."""
    ans_answered = 0
    ans_supported = 0
    for q in eval_ans_qids:
        if scores_by_qid[q] >= threshold:
            ans_answered += 1
            if has_rel_top5[q]:
                ans_supported += 1

    unans_answered = 0
    cluster_fail: dict[str, bool] = {}
    for q in eval_unans_qids:
        cid = qid_to_comp[q]
        failed = scores_by_qid[q] >= threshold
        if failed:
            unans_answered += 1
        cluster_fail[cid] = cluster_fail.get(cid, False) or failed

    coverage = ans_answered / len(eval_ans_qids) if eval_ans_qids else 0.0
    query_far = unans_answered / len(eval_unans_qids) if eval_unans_qids else 0.0
    cluster_far = (
        sum(1 for f in cluster_fail.values() if f) / len(cluster_fail) if cluster_fail else 0.0
    )
    total_answered = ans_answered + unans_answered
    precision = ans_supported / total_answered if total_answered else 0.0
    return coverage, query_far, cluster_far, precision


def _run_repeated_partition_sweep(
    *,
    train_qrels: Mapping[str, Mapping[str, int]],
    test_qrels: Mapping[str, Mapping[str, int]],
    split: UnanswerableSplit,
    all_qid_to_comp: Mapping[str, str],
    dense_all_scores: Mapping[str, float],
    bge_all_scores: Mapping[str, float],
    all_feats_fast: Mapping[str, dict[str, float]],
    rrf_has_rel_top5: Mapping[str, bool],
    bge_has_rel_top5: Mapping[str, bool],
    alpha: float,
    delta: float,
    n_seeds: int = 200,
) -> dict[str, Any]:
    """Repeat the disjoint 172-cluster cal (~2/3) / eval (~1/3) partition over ``n_seeds`` seeds.

    For every seed in ``range(n_seeds)``, calibrates thresholds strictly on the 115 calibration
    clusters and evaluates on the 57 disjoint eval clusters + 211 test answerable queries.
    """
    test_ans_qids = list(split.test_answerable_qids)
    train_ans_qids = list(split.train_answerable_qids)

    # Pre-extract the 172 removed components once for fast per-seed shuffling
    base_part = partition_unanswerable_components(
        train_qrels, test_qrels, split, cal_fraction=2.0 / 3.0, seed=0
    )
    comp_to_qids: dict[str, list[str]] = defaultdict(list)
    for q in (*base_part.cal_unanswerable_qids, *base_part.eval_unanswerable_qids):
        comp_to_qids[all_qid_to_comp[q]].append(q)
    all_unans_comps = sorted(comp_to_qids.keys())
    n_total_comps = len(all_unans_comps)
    n_cal_comps = round((2.0 / 3.0) * n_total_comps)

    buckets: dict[str, dict[str, list[float]]] = {}
    variant_names = (
        "dense_cosine_empirical",
        "dense_cosine_conformal_m1",
        "dense_cosine_conformal_m3",
        "bge_reranker_empirical",
        "bge_reranker_conformal_m1",
        "bge_reranker_conformal_m3",
        "multisignal_fast_empirical_oof",
        "multisignal_fast_conformal_oof_m1",
    )
    for vname in variant_names:
        buckets[vname] = {
            "tau": [],
            "coverage": [],
            "query_far": [],
            "cluster_far": [],
            "global_answer_precision": [],
        }

    def _record(
        vname: str,
        tau: float,
        eval_unans: Sequence[str],
        scores_map: Mapping[str, float],
        rel_map: Mapping[str, bool],
    ) -> None:
        cov, qfar, cfar, prec = _evaluate_sweep_point(
            eval_ans_qids=test_ans_qids,
            eval_unans_qids=eval_unans,
            scores_by_qid=scores_map,
            has_rel_top5=rel_map,
            qid_to_comp=all_qid_to_comp,
            threshold=tau,
        )
        b = buckets[vname]
        b["tau"].append(tau)
        b["coverage"].append(cov)
        b["query_far"].append(qfar)
        b["cluster_far"].append(cfar)
        b["global_answer_precision"].append(prec)

    for seed in range(n_seeds):
        rng = random.Random(seed)
        cal_idx = set(rng.sample(range(n_total_comps), k=n_cal_comps))
        cal_unans: list[str] = []
        eval_unans: list[str] = []
        for idx, cid in enumerate(all_unans_comps):
            if idx in cal_idx:
                cal_unans.extend(comp_to_qids[cid])
            else:
                eval_unans.extend(comp_to_qids[cid])
        cal_cids = [all_qid_to_comp[q] for q in cal_unans]

        # Fixed-score gates: dense_cosine and bge_reranker_base
        for prefix, s_map, rel_map in (
            ("dense_cosine", dense_all_scores, rrf_has_rel_top5),
            ("bge_reranker", bge_all_scores, bge_has_rel_top5),
        ):
            cal_s = [s_map[q] for q in cal_unans]
            t_emp = calibrate_threshold(cal_s, max_false_answer_rate=alpha)
            _record(f"{prefix}_empirical", t_emp, eval_unans, s_map, rel_map)

            c_m1 = calibrate_threshold_conformal(
                cal_s,
                cluster_ids=cal_cids,
                max_false_answer_rate=alpha,
                delta=delta,
                num_hypotheses=1,
            )
            _record(f"{prefix}_conformal_m1", c_m1.threshold, eval_unans, s_map, rel_map)

            c_m3 = calibrate_threshold_conformal(
                cal_s,
                cluster_ids=cal_cids,
                max_false_answer_rate=alpha,
                delta=delta,
                num_hypotheses=3,
            )
            _record(f"{prefix}_conformal_m3", c_m3.threshold, eval_unans, s_map, rel_map)

        # Learned gate: multisignal_fast (5-fold component-grouped OOF on this seed's cal pool)
        cal_pool = [*train_ans_qids, *cal_unans]
        cal_unans_set = set(cal_unans)
        folds = _build_component_grouped_folds(
            cal_pool, cal_unans_set, all_qid_to_comp, n_folds=5, seed=seed
        )
        oof_s, ms_model = _cross_fit_logistic_gate(
            cal_pool,
            dict(all_feats_fast),
            cal_unans_set,
            folds,
            feature_names=FAST_FEATURE_NAMES,
            l2_reg=1.0,
        )
        eval_ms_scores = {
            q: ms_model.score(all_feats_fast[q]) for q in (*test_ans_qids, *eval_unans)
        }
        unans_oof_s = [oof_s[q] for q in cal_unans]
        t_ms_emp = calibrate_threshold(unans_oof_s, max_false_answer_rate=alpha)
        _record(
            "multisignal_fast_empirical_oof",
            t_ms_emp,
            eval_unans,
            eval_ms_scores,
            rrf_has_rel_top5,
        )
        c_ms_m1 = calibrate_threshold_conformal(
            unans_oof_s,
            cluster_ids=cal_cids,
            max_false_answer_rate=alpha,
            delta=delta,
            num_hypotheses=1,
        )
        _record(
            "multisignal_fast_conformal_oof_m1",
            c_ms_m1.threshold,
            eval_unans,
            eval_ms_scores,
            rrf_has_rel_top5,
        )

    return {
        "n_seeds": n_seeds,
        "cal_components_per_seed": n_cal_comps,
        "eval_components_per_seed": n_total_comps - n_cal_comps,
        "eval_answerable_queries": len(test_ans_qids),
        "variants": {
            vname: {metric: _quantile_summary(vals) for metric, vals in mdict.items()}
            for vname, mdict in buckets.items()
        },
    }


def run_extensions(
    *,
    data_dir: Path,
    split_dir: Path,
    index_name: str,
    database_url: str,
    device: str | None = None,
    output_path: Path | None = None,
    cache_dir: Path = Path("artifacts/score_cache"),
) -> dict[str, Any]:
    """Run Conformal LTT and multi-signal logistic evaluations on scifact_abstention."""
    settings = Settings()
    scifact_dir = data_dir / "scifact"
    queries = load_queries(scifact_dir / "queries.jsonl")
    train_qrels = load_qrels(scifact_dir / "qrels" / "train.tsv")
    test_qrels = load_qrels(scifact_dir / "qrels" / "test.tsv")

    split = UnanswerableSplit.model_validate_json(
        (split_dir / "split.json").read_text(encoding="utf-8")
    )
    verify_zero_leakage(split, train_qrels, test_qrels)
    partition = partition_unanswerable_components(
        train_qrels, test_qrels, split, cal_fraction=2.0 / 3.0, seed=42
    )
    verify_disjoint_cal_eval(partition, split, train_qrels, test_qrels)

    all_qrels: dict[str, dict[str, int]] = {**train_qrels, **test_qrels}
    train_qid_to_comp, test_qid_to_comp = map_queries_to_components(train_qrels, test_qrels)
    all_qid_to_comp = {**train_qid_to_comp, **test_qid_to_comp}

    cal_unans_qids = list(partition.cal_unanswerable_qids)
    eval_unans_qids = list(partition.eval_unanswerable_qids)
    cal_unans_set = set(cal_unans_qids)
    eval_unans_set = set(eval_unans_qids)
    cal_qids = [*split.train_answerable_qids, *cal_unans_qids]
    eval_qids = [*split.test_answerable_qids, *eval_unans_qids]
    removed_docs = set(split.removed_doc_ids)
    cal_unans_cluster_ids = [all_qid_to_comp[q] for q in cal_unans_qids]

    embedder = BgeEmbedder(
        model_name=settings.embedding_model,
        query_prefix=settings.bge_query_prefix,
        device=device,
    )
    hardware = detect_hardware(embedder.device)

    with connect(database_url) as conn:
        docs = fetch_all_documents(conn, index_name)
        embedded_count = count_embedded_documents(conn, index_name)
        if embedded_count != len(docs) or not docs:
            raise RuntimeError(
                f"Index {index_name!r} has {embedded_count}/{len(docs)} embedded docs."
            )
        if {d.doc_id for d in docs} & removed_docs:
            raise AssertionError(f"Leakage: index {index_name!r} contains removed documents!")

        bm25 = Bm25Retriever(docs)
        dense = DenseRetriever(conn, index_name, embedder)

        cal_dense, cal_bm25, cal_rrf20 = _retrieve_full_signals(
            cal_qids,
            queries,
            dense,
            bm25,
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
        )
        eval_dense, eval_bm25, eval_rrf20 = _retrieve_full_signals(
            eval_qids,
            queries,
            dense,
            bm25,
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
        )

    corpus_hash = compute_corpus_hash(docs)
    bge_cache_key = ScoreCacheKey(
        model_name=settings.reranker_model,
        corpus_hash=corpus_hash,
        index_name=index_name,
        top_k=settings.rerank_candidates,
        embedding_model=settings.embedding_model,
        retrieval_candidates=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
    )
    bge_cache_file = cache_path_for(cache_dir, bge_cache_key)
    all_rrf20 = {**cal_rrf20, **eval_rrf20}
    all_reranked = score_with_cache(
        qids=[*cal_qids, *eval_qids],
        queries=queries,
        candidates_by_qid=all_rrf20,
        cache_path=bge_cache_file,
        cache_key=bge_cache_key,
        scorer_factory=lambda: CrossEncoderReranker(
            model_name=settings.reranker_model,
            device=device,
            batch_size=64,
        ),
        verbose_label="bge-reranker-base",
    )
    cal_reranked = {q: all_reranked[q] for q in cal_qids}
    eval_reranked = {q: all_reranked[q] for q in eval_qids}

    # --- 1. Conformal LTT (Clopper-Pearson on disjoint cal clusters) on single-score gates ---
    dense_cal_scores = {
        q: max((d.score for d in cal_dense[q]), default=float("-inf")) for q in cal_qids
    }
    dense_eval_scores = {
        q: max((d.score for d in eval_dense[q]), default=float("-inf")) for q in eval_qids
    }
    bge_cal_scores = {
        q: max((d.score for d in cal_reranked[q]), default=float("-inf")) for q in cal_qids
    }
    bge_eval_scores = {
        q: max((d.score for d in eval_reranked[q]), default=float("-inf")) for q in eval_qids
    }

    conformal_results: dict[str, Any] = {}
    for gate_key, cal_s, eval_s, citable_eval in (
        ("dense_cosine", dense_cal_scores, dense_eval_scores, eval_rrf20),
        ("cross_encoder_bge_base", bge_cal_scores, bge_eval_scores, eval_reranked),
    ):
        unans_cal = [cal_s[q] for q in cal_unans_qids]
        gate_entry: dict[str, Any] = {}
        for variant_key, num_hyp in (("single_gate_m1", 1), ("bonferroni_m3", 3)):
            cal = calibrate_threshold_conformal(
                unans_cal,
                cluster_ids=cal_unans_cluster_ids,
                max_false_answer_rate=settings.max_false_answer_rate,
                delta=settings.conformal_delta,
                num_hypotheses=num_hyp,
            )
            cal_out, _ = _evaluate_scalar_scores(
                cal_qids,
                cal_s,
                cal_unans_set,
                all_qrels,
                cal_rrf20 if gate_key == "dense_cosine" else cal_reranked,
                threshold=cal.threshold,
                answer_top_k=settings.answer_top_k,
            )
            eval_out, eval_rec = _evaluate_scalar_scores(
                eval_qids,
                eval_s,
                eval_unans_set,
                all_qrels,
                citable_eval,
                threshold=cal.threshold,
                answer_top_k=settings.answer_top_k,
            )
            gate_entry[variant_key] = {
                "calibration": cal.model_dump(),
                "train_metrics": abstention_metrics(cal_out).model_dump(),
                "test_summary": _summarize_with_bootstrap(
                    eval_out, eval_rec, qid_to_comp=all_qid_to_comp
                ),
            }
        conformal_results[gate_key] = gate_entry

    # --- 2. Multi-signal logistic gates (5-fold component-grouped OOF calibration) ---
    fold_of_qid = _build_component_grouped_folds(
        cal_qids,
        cal_unans_set,
        all_qid_to_comp,
        n_folds=5,
        seed=42,
    )

    cal_feats_fast = {
        q: extract_gate_features(cal_dense[q], cal_bm25[q]) for q in cal_qids
    }
    eval_feats_fast = {
        q: extract_gate_features(eval_dense[q], eval_bm25[q]) for q in eval_qids
    }
    cal_feats_full = {
        q: extract_gate_features(cal_dense[q], cal_bm25[q], reranked_hits=cal_reranked[q])
        for q in cal_qids
    }
    eval_feats_full = {
        q: extract_gate_features(eval_dense[q], eval_bm25[q], reranked_hits=eval_reranked[q])
        for q in eval_qids
    }

    multisignal_results: dict[str, Any] = {}
    for variant_key, feature_names, c_feats, e_feats, citable_c, citable_e in (
        (
            "multisignal_fast",
            FAST_FEATURE_NAMES,
            cal_feats_fast,
            eval_feats_fast,
            cal_rrf20,
            eval_rrf20,
        ),
        (
            "multisignal_full",
            FULL_FEATURE_NAMES,
            cal_feats_full,
            eval_feats_full,
            cal_reranked,
            eval_reranked,
        ),
    ):
        oof_scores, model = _cross_fit_logistic_gate(
            cal_qids,
            c_feats,
            cal_unans_set,
            fold_of_qid,
            feature_names=feature_names,
            l2_reg=1.0,
        )
        eval_scores = {q: model.score(e_feats[q]) for q in eval_qids}
        unans_oof = [oof_scores[q] for q in cal_unans_qids]

        tau_emp = calibrate_threshold(
            unans_oof,
            max_false_answer_rate=settings.max_false_answer_rate,
        )
        cal_conf = calibrate_threshold_conformal(
            unans_oof,
            cluster_ids=cal_unans_cluster_ids,
            max_false_answer_rate=settings.max_false_answer_rate,
            delta=settings.conformal_delta,
            num_hypotheses=1,
        )

        emp_cal_out, _ = _evaluate_scalar_scores(
            cal_qids,
            oof_scores,
            cal_unans_set,
            all_qrels,
            citable_c,
            threshold=tau_emp,
            answer_top_k=settings.answer_top_k,
        )
        emp_eval_out, emp_eval_rec = _evaluate_scalar_scores(
            eval_qids,
            eval_scores,
            eval_unans_set,
            all_qrels,
            citable_e,
            threshold=tau_emp,
            answer_top_k=settings.answer_top_k,
        )
        conf_eval_out, conf_eval_rec = _evaluate_scalar_scores(
            eval_qids,
            eval_scores,
            eval_unans_set,
            all_qrels,
            citable_e,
            threshold=cal_conf.threshold,
            answer_top_k=settings.answer_top_k,
        )

        multisignal_results[variant_key] = {
            "feature_names": list(feature_names),
            "model": model.model_dump(),
            "standardized_weights": {
                name: round(w, 4)
                for name, w in zip(model.feature_names, model.weights, strict=True)
            },
            "empirical_oof": {
                "frozen_tau": float(tau_emp),
                "train_oof_metrics": abstention_metrics(emp_cal_out).model_dump(),
                "test_summary": _summarize_with_bootstrap(
                    emp_eval_out, emp_eval_rec, qid_to_comp=all_qid_to_comp
                ),
                "per_query": emp_eval_rec,
            },
            "conformal_oof": {
                "calibration": cal_conf.model_dump(),
                "test_summary": _summarize_with_bootstrap(
                    conf_eval_out, conf_eval_rec, qid_to_comp=all_qid_to_comp
                ),
            },
        }

    # --- 3. Full 172-cluster deployment calibration (all removed unanswerable components) ---
    all_unans_qids = [*cal_unans_qids, *eval_unans_qids]
    all_unans_cids = [all_qid_to_comp[q] for q in all_unans_qids]
    dense_all_scores = {**dense_cal_scores, **dense_eval_scores}
    bge_all_scores = {**bge_cal_scores, **bge_eval_scores}

    deployment_172: dict[str, Any] = {}
    for gate_key, s_map in (
        ("dense_cosine", dense_all_scores),
        ("cross_encoder_bge_base", bge_all_scores),
    ):
        u_scores = [s_map[q] for q in all_unans_qids]
        deployment_172[gate_key] = {
            "single_gate_m1": calibrate_threshold_conformal(
                u_scores,
                cluster_ids=all_unans_cids,
                max_false_answer_rate=settings.max_false_answer_rate,
                delta=settings.conformal_delta,
                num_hypotheses=1,
            ).model_dump(),
            "bonferroni_m3": calibrate_threshold_conformal(
                u_scores,
                cluster_ids=all_unans_cids,
                max_false_answer_rate=settings.max_false_answer_rate,
                delta=settings.conformal_delta,
                num_hypotheses=3,
            ).model_dump(),
        }

    # --- 4. 200-seed repeated disjoint partition sweep (115 cal / 57 eval clusters) ---
    all_feats_fast = {**cal_feats_fast, **eval_feats_fast}
    rrf_has_rel_top5: dict[str, bool] = {}
    bge_has_rel_top5: dict[str, bool] = {}
    for q in split.test_answerable_qids:
        rel_ids = {d for d, s in all_qrels[q].items() if s > 0}
        rrf_top5 = {d.doc_id for d in eval_rrf20[q][: settings.answer_top_k]}
        bge_top5 = {d.doc_id for d in eval_reranked[q][: settings.answer_top_k]}
        rrf_has_rel_top5[q] = bool(rrf_top5 & rel_ids)
        bge_has_rel_top5[q] = bool(bge_top5 & rel_ids)

    repeated_200 = _run_repeated_partition_sweep(
        train_qrels=train_qrels,
        test_qrels=test_qrels,
        split=split,
        all_qid_to_comp=all_qid_to_comp,
        dense_all_scores=dense_all_scores,
        bge_all_scores=bge_all_scores,
        all_feats_fast=all_feats_fast,
        rrf_has_rel_top5=rrf_has_rel_top5,
        bge_has_rel_top5=bge_has_rel_top5,
        alpha=settings.max_false_answer_rate,
        delta=settings.conformal_delta,
        n_seeds=200,
    )

    train_ans_comps = {all_qid_to_comp[q] for q in split.train_answerable_qids}
    shared_test_ans = sum(
        1 for q in split.test_answerable_qids if all_qid_to_comp[q] in train_ans_comps
    )

    payload: dict[str, Any] = {
        "experiment": "B_abstention_extensions",
        "dataset": "BEIR SciFact (reduced zero-leakage corpus, component-disjoint cal/eval)",
        "index_name": index_name,
        "corpus_size": len(docs),
        "alpha": settings.max_false_answer_rate,
        "delta": settings.conformal_delta,
        "calibration_unit": "component_cluster",
        "cluster_counts": {
            "total_unanswerable_components": len(partition.cal_component_ids)
            + len(partition.eval_component_ids),
            "cal_unanswerable_queries": len(cal_unans_qids),
            "cal_unanswerable_components": len(partition.cal_component_ids),
            "eval_unanswerable_queries": len(eval_unans_qids),
            "eval_unanswerable_components": len(partition.eval_component_ids),
            "eval_answerable_queries": len(split.test_answerable_qids),
            "test_answerable_sharing_train_component": shared_test_ans,
            "eval_components_total": len({all_qid_to_comp[q] for q in eval_qids}),
            "cal_eval_component_overlap": 0,
        },
        "hardware": hardware,
        "conformal_ltt": conformal_results,
        "multisignal_logistic": multisignal_results,
        "deployment_conformal_172_clusters": deployment_172,
        "repeated_partition_200_seeds": repeated_200,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


def _parse_args() -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Run Experiment B extensions (Conformal LTT + multi-signal logistic gates)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/scifact_abstention"))
    parser.add_argument("--index", type=str, default=settings.abstention_index_name)
    parser.add_argument("--database-url", type=str, default=settings.database_url)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/experiment_b_extensions.json"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("artifacts/score_cache"),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_extensions(
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        index_name=args.index,
        database_url=args.database_url,
        device=args.device,
        output_path=args.output,
        cache_dir=args.cache_dir,
    )
    print("=== Conformal LTT (Clopper-Pearson, alpha=0.05, delta=0.05) ===")
    for gate_key, variants in result["conformal_ltt"].items():
        for var_key, entry in variants.items():
            cal = entry["calibration"]
            tm = entry["test_summary"]["metrics_ci95"]
            print(
                f"{gate_key} [{var_key}]: tau={cal['threshold']:.6f} "
                f"(k={cal['false_answers']}/{cal['n_calibration']}, "
                f"ucb={cal['clopper_pearson_ucb']:.4f}) "
                f"-> test FAR={tm['false_answer_rate']['estimate']:.1%}, "
                f"Cov={tm['coverage']['estimate']:.1%}, "
                f"Prec={tm['global_answer_precision']['estimate']:.1%}"
            )
    print("\n=== Multi-signal Logistic (5-fold grouped OOF calibration) ===")
    for var_key, entry in result["multisignal_logistic"].items():
        emp = entry["empirical_oof"]
        conf = entry["conformal_oof"]
        em_m = emp["test_summary"]["metrics_ci95"]
        co_m = conf["test_summary"]["metrics_ci95"]
        auroc = emp["test_summary"]["descriptive_auroc"]
        print(
            f"{var_key}: AUROC={auroc:.4f} | weights={entry['standardized_weights']}\n"
            f"  empirical_oof (tau={emp['frozen_tau']:.4f}): "
            f"FAR={em_m['false_answer_rate']['estimate']:.1%}, "
            f"Cov={em_m['coverage']['estimate']:.1%}, "
            f"Prec={em_m['global_answer_precision']['estimate']:.1%}\n"
            f"  conformal_oof (tau={conf['calibration']['threshold']:.4f}, "
            f"k={conf['calibration']['false_answers']}/{conf['calibration']['n_calibration']}): "
            f"FAR={co_m['false_answer_rate']['estimate']:.1%}, "
            f"Cov={co_m['coverage']['estimate']:.1%}, "
            f"Prec={co_m['global_answer_precision']['estimate']:.1%}"
        )
    print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
