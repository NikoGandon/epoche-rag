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
from collections.abc import Sequence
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
    _score_with_cross_encoder_batched,
    _summarize_with_bootstrap,
)
from evals.run_retrieval import detect_hardware
from evals.split_unanswerable import (
    UnanswerableSplit,
    find_connected_components,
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
    train_qrels: dict[str, dict[str, int]],
    test_qrels: dict[str, dict[str, int]],
    train_unans_set: set[str],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    """Assign train queries to ``n_folds`` grouped by bipartite connected component.

    Guarantees queries sharing a relevant document are never split across train/val folds,
    while balancing answerable and unanswerable components across folds.
    """
    components = find_connected_components(train_qrels, test_qrels)
    train_comps = [c for c in components if c.train_qids]

    ans_comps = [c for c in train_comps if c.train_qids[0] not in train_unans_set]
    unans_comps = [c for c in train_comps if c.train_qids[0] in train_unans_set]

    rng = random.Random(seed)
    rng.shuffle(ans_comps)
    rng.shuffle(unans_comps)

    # Greedy bin-packing by component size for balanced folds per stratum
    fold_of_qid: dict[str, int] = {}
    for stratum in (ans_comps, unans_comps):
        stratum_sorted = sorted(stratum, key=lambda c: (-len(c.train_qids), c.sort_key))
        fold_sizes = [0] * n_folds
        for comp in stratum_sorted:
            target_fold = min(range(n_folds), key=lambda f: fold_sizes[f])
            for qid in comp.train_qids:
                fold_of_qid[qid] = target_fold
            fold_sizes[target_fold] += len(comp.train_qids)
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


def run_extensions(
    *,
    data_dir: Path,
    split_dir: Path,
    index_name: str,
    database_url: str,
    device: str | None = None,
    output_path: Path | None = None,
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

    train_qids = list(train_qrels.keys())
    test_qids = list(test_qrels.keys())
    train_unans_set = set(split.train_unanswerable_qids)
    test_unans_set = set(split.test_unanswerable_qids)
    removed_docs = set(split.removed_doc_ids)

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

        train_dense, train_bm25, train_rrf20 = _retrieve_full_signals(
            train_qids,
            queries,
            dense,
            bm25,
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
        )
        test_dense, test_bm25, test_rrf20 = _retrieve_full_signals(
            test_qids,
            queries,
            dense,
            bm25,
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
        )

    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model,
        device=device,
        batch_size=32,
    )

    def _score_chunked(
        label: str,
        qids: Sequence[str],
        rrf_map: dict[str, list[ScoredDocument]],
        chunk_size: int = 100,
    ) -> dict[str, list[ScoredDocument]]:
        merged: dict[str, list[ScoredDocument]] = {}
        total = len(qids)
        for start in range(0, total, chunk_size):
            batch_qids = qids[start : start + chunk_size]
            merged.update(_score_with_cross_encoder_batched(reranker, batch_qids, queries, rrf_map))
            print(
                f"  [rerank {label}] {min(start + chunk_size, total)}/{total} queries",
                flush=True,
            )
        return merged

    train_reranked = _score_chunked("train", train_qids, train_rrf20)
    test_reranked = _score_chunked("test", test_qids, test_rrf20)

    # --- 1. Conformal LTT (Clopper-Pearson) on single-score gates ---
    dense_train_scores = {
        q: max((d.score for d in train_dense[q]), default=float("-inf")) for q in train_qids
    }
    dense_test_scores = {
        q: max((d.score for d in test_dense[q]), default=float("-inf")) for q in test_qids
    }
    bge_train_scores = {
        q: max((d.score for d in train_reranked[q]), default=float("-inf")) for q in train_qids
    }
    bge_test_scores = {
        q: max((d.score for d in test_reranked[q]), default=float("-inf")) for q in test_qids
    }

    conformal_results: dict[str, Any] = {}
    for gate_key, train_s, test_s, citable_test in (
        ("dense_cosine", dense_train_scores, dense_test_scores, test_rrf20),
        ("cross_encoder_bge_base", bge_train_scores, bge_test_scores, test_reranked),
    ):
        unans_train = [train_s[q] for q in split.train_unanswerable_qids]
        gate_entry: dict[str, Any] = {}
        for variant_key, num_hyp in (("single_gate_m1", 1), ("bonferroni_m3", 3)):
            cal = calibrate_threshold_conformal(
                unans_train,
                max_false_answer_rate=settings.max_false_answer_rate,
                delta=settings.conformal_delta,
                num_hypotheses=num_hyp,
            )
            train_out, _ = _evaluate_scalar_scores(
                train_qids,
                train_s,
                train_unans_set,
                train_qrels,
                train_rrf20 if gate_key == "dense_cosine" else train_reranked,
                threshold=cal.threshold,
                answer_top_k=settings.answer_top_k,
            )
            test_out, test_rec = _evaluate_scalar_scores(
                test_qids,
                test_s,
                test_unans_set,
                test_qrels,
                citable_test,
                threshold=cal.threshold,
                answer_top_k=settings.answer_top_k,
            )
            gate_entry[variant_key] = {
                "calibration": cal.model_dump(),
                "train_metrics": abstention_metrics(train_out).model_dump(),
                "test_summary": _summarize_with_bootstrap(test_out, test_rec),
            }
        conformal_results[gate_key] = gate_entry

    # --- 2. Multi-signal logistic gates (5-fold component-grouped OOF calibration) ---
    fold_of_qid = _build_component_grouped_folds(
        train_qrels,
        test_qrels,
        train_unans_set,
        n_folds=5,
        seed=42,
    )

    train_feats_fast = {
        q: extract_gate_features(train_dense[q], train_bm25[q]) for q in train_qids
    }
    test_feats_fast = {
        q: extract_gate_features(test_dense[q], test_bm25[q]) for q in test_qids
    }
    train_feats_full = {
        q: extract_gate_features(train_dense[q], train_bm25[q], reranked_hits=train_reranked[q])
        for q in train_qids
    }
    test_feats_full = {
        q: extract_gate_features(test_dense[q], test_bm25[q], reranked_hits=test_reranked[q])
        for q in test_qids
    }

    multisignal_results: dict[str, Any] = {}
    for variant_key, feature_names, tr_feats, te_feats, citable_tr, citable_te in (
        (
            "multisignal_fast",
            FAST_FEATURE_NAMES,
            train_feats_fast,
            test_feats_fast,
            train_rrf20,
            test_rrf20,
        ),
        (
            "multisignal_full",
            FULL_FEATURE_NAMES,
            train_feats_full,
            test_feats_full,
            train_reranked,
            test_reranked,
        ),
    ):
        oof_scores, model = _cross_fit_logistic_gate(
            train_qids,
            tr_feats,
            train_unans_set,
            fold_of_qid,
            feature_names=feature_names,
            l2_reg=1.0,
        )
        test_scores = {q: model.score(te_feats[q]) for q in test_qids}
        unans_oof = [oof_scores[q] for q in split.train_unanswerable_qids]

        tau_emp = calibrate_threshold(
            unans_oof,
            max_false_answer_rate=settings.max_false_answer_rate,
        )
        cal_conf = calibrate_threshold_conformal(
            unans_oof,
            max_false_answer_rate=settings.max_false_answer_rate,
            delta=settings.conformal_delta,
            num_hypotheses=1,
        )

        emp_train_out, _ = _evaluate_scalar_scores(
            train_qids,
            oof_scores,
            train_unans_set,
            train_qrels,
            citable_tr,
            threshold=tau_emp,
            answer_top_k=settings.answer_top_k,
        )
        emp_test_out, emp_test_rec = _evaluate_scalar_scores(
            test_qids,
            test_scores,
            test_unans_set,
            test_qrels,
            citable_te,
            threshold=tau_emp,
            answer_top_k=settings.answer_top_k,
        )
        conf_test_out, conf_test_rec = _evaluate_scalar_scores(
            test_qids,
            test_scores,
            test_unans_set,
            test_qrels,
            citable_te,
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
                "train_oof_metrics": abstention_metrics(emp_train_out).model_dump(),
                "test_summary": _summarize_with_bootstrap(emp_test_out, emp_test_rec),
                "per_query": emp_test_rec,
            },
            "conformal_oof": {
                "calibration": cal_conf.model_dump(),
                "test_summary": _summarize_with_bootstrap(conf_test_out, conf_test_rec),
            },
        }

    payload: dict[str, Any] = {
        "experiment": "B_abstention_extensions",
        "dataset": "BEIR SciFact (reduced zero-leakage corpus)",
        "index_name": index_name,
        "corpus_size": len(docs),
        "alpha": settings.max_false_answer_rate,
        "delta": settings.conformal_delta,
        "hardware": hardware,
        "conformal_ltt": conformal_results,
        "multisignal_logistic": multisignal_results,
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
