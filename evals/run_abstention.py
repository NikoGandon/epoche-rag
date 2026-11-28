"""Experiment B: calibrated non-LLM abstention (train-only gate selection, single test).

Protocol (pre-registered before touching test):
1. Uses the isolated Experiment B index (`scifact_abstention`, 4 979 docs, zero leakage).
2. On `train` ONLY (575 answerable, 234 unanswerable):
   - Calibrate τ for each candidate gate so false answer rate <= 5% on unanswerable train queries:
     a) `dense_cosine` (reference baseline: max dense cosine similarity)
     b) `ms-marco-MiniLM-L-6-v2` (max cross-encoder score on RRF top-20)
     c) `bge-reranker-base` (max cross-encoder score on RRF top-20)
   - Select the winning gate with the highest `coverage` on `train` (tie-break: supported answer
     rate, then abstention F1), and freeze both the gate and its τ.
3. Evaluate ONCE on `test` (211 answerable, 89 unanswerable):
   - Report the frozen winning gate and the required reference baseline (`dense_cosine`)
     with 95% bootstrap CIs (10 000 resamples, seed=42) and paired bootstrap difference.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from epoche.config import Settings
from epoche.db import connect, count_embedded_documents, fetch_all_documents
from epoche.embeddings import BgeEmbedder, DenseRetriever
from epoche.fusion import reciprocal_rank_fusion
from epoche.gate import calibrate_threshold, decide
from epoche.lexical import Bm25Retriever
from epoche.reranker import CrossEncoderReranker, _format_candidate_text
from epoche.schemas import DecisionStatus, ScoredDocument
from evals.download_scifact import load_qrels, load_queries
from evals.metrics import (
    AbstentionOutcome,
    abstention_metrics,
    bootstrap_ci,
    cluster_bootstrap_ci,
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

CANDIDATE_RERANKERS: tuple[tuple[str, str], ...] = (
    ("cross_encoder_minilm", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    ("cross_encoder_bge_base", "BAAI/bge-reranker-base"),
)


def _retrieve_base_candidates(
    qids: Sequence[str],
    queries: dict[str, str],
    dense: DenseRetriever,
    bm25: Bm25Retriever,
    *,
    retrieval_candidates: int,
    rrf_k: int,
    rerank_candidates: int,
) -> tuple[dict[str, list[ScoredDocument]], dict[str, list[ScoredDocument]]]:
    """Return ``(dense_top100, rrf_top20)`` per query."""
    dense_runs: dict[str, list[ScoredDocument]] = {}
    rrf_top20: dict[str, list[ScoredDocument]] = {}
    for qid in qids:
        qtext = queries[qid]
        d_hits = dense.search(qtext, top_k=retrieval_candidates)
        b_hits = bm25.search(qtext, top_k=retrieval_candidates)
        fused = reciprocal_rank_fusion([d_hits, b_hits], k=rrf_k, top_k=rerank_candidates)
        dense_runs[qid] = d_hits
        rrf_top20[qid] = fused
    return dense_runs, rrf_top20


def _score_with_cross_encoder_batched(
    reranker: CrossEncoderReranker,
    qids: Sequence[str],
    queries: dict[str, str],
    rrf_top20: dict[str, list[ScoredDocument]],
) -> dict[str, list[ScoredDocument]]:
    """Batch-score all (query, candidate) pairs for top-20 RRF lists and return sorted lists."""
    all_pairs: list[tuple[str, str]] = []
    slices: list[tuple[str, int, int]] = []
    for qid in qids:
        cands = rrf_top20[qid]
        start = len(all_pairs)
        qtext = queries[qid]
        for doc in cands:
            all_pairs.append((qtext, _format_candidate_text(doc)))
        slices.append((qid, start, len(all_pairs)))

    all_scores = reranker.predict_pairs(all_pairs)
    reranked_map: dict[str, list[ScoredDocument]] = {}
    for qid, start, end in slices:
        cands = rrf_top20[qid]
        scores = all_scores[start:end]
        scored = [
            ScoredDocument(
                doc_id=doc.doc_id,
                score=score,
                title=doc.title,
                text=doc.text,
            )
            for doc, score in zip(cands, scores, strict=True)
        ]
        scored.sort(key=lambda d: (-d.score, d.doc_id))
        reranked_map[qid] = scored
    return reranked_map


def _evaluate_gate(
    qids: Sequence[str],
    unanswerable_set: set[str],
    qrels: dict[str, dict[str, int]],
    gate_candidates: dict[str, list[ScoredDocument]],
    citable_lists: dict[str, list[ScoredDocument]],
    *,
    threshold: float,
    answer_top_k: int = 5,
) -> tuple[list[AbstentionOutcome], list[dict[str, Any]]]:
    """Run ``gate.decide`` on every query and build AbstentionOutcome + per-query records."""
    outcomes: list[AbstentionOutcome] = []
    records: list[dict[str, Any]] = []
    for qid in qids:
        is_answerable = qid not in unanswerable_set
        decision = decide(gate_candidates[qid], threshold=threshold)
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


def _compute_auroc(records: Sequence[dict[str, Any]]) -> float:
    """Compute descriptive AUROC separating answerable vs unanswerable queries by gate score."""
    pos_scores = [float(r["score"]) for r in records if r["is_answerable"]]
    neg_scores = [float(r["score"]) for r in records if not r["is_answerable"]]
    if not pos_scores or not neg_scores:
        return 0.0
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def _compute_risk_coverage_curve(
    records: Sequence[dict[str, Any]],
    *,
    coverage_steps: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> list[dict[str, float]]:
    """Compute descriptive risk-coverage points over all queries sorted by descending gate score.

    At each fraction of answered queries, reports:
    - ``answered_fraction``: share of all queries answered (top-m by gate score)
    - ``unsupported_risk``: fraction of answered queries lacking a relevant doc in top-5
    - ``false_answer_rate``: fraction of unanswerable queries answered at that cutoff
    - ``answerable_coverage``: fraction of answerable queries answered at that cutoff
    """
    ordered = sorted(records, key=lambda r: (-float(r["score"]), str(r["query_id"])))
    total = len(ordered)
    total_ans = sum(1 for r in ordered if r["is_answerable"])
    total_unans = total - total_ans
    points: list[dict[str, float]] = []
    for frac in coverage_steps:
        m = max(1, min(total, round(frac * total)))
        top_m = ordered[:m]
        supported = sum(1 for r in top_m if r["has_relevant_in_top_5"])
        false_ans = sum(1 for r in top_m if not r["is_answerable"])
        ans_cov = sum(1 for r in top_m if r["is_answerable"])
        points.append(
            {
                "answered_fraction": round(m / total, 4),
                "threshold_at_point": round(float(top_m[-1]["score"]), 4),
                "unsupported_risk": round(1.0 - (supported / m), 4),
                "false_answer_rate": round(false_ans / total_unans, 4) if total_unans else 0.0,
                "answerable_coverage": round(ans_cov / total_ans, 4) if total_ans else 0.0,
            }
        )
    return points


def _global_answer_precision(outcomes: Sequence[AbstentionOutcome]) -> float:
    """Fraction of ALL answered queries (answerable + unanswerable) with a top-5 relevant doc."""
    answered = [o for o in outcomes if o.answered]
    if not answered:
        return 0.0
    supported = sum(1 for o in answered if o.has_relevant_in_top_k)
    return supported / len(answered)


def _group_by_component[T](
    items: Sequence[T],
    qid_fn: Callable[[T], str],
    qid_to_comp: Mapping[str, str],
) -> list[list[T]]:
    """Group items deterministically by connected component ID."""
    grouped: dict[str, list[T]] = defaultdict(list)
    for item in items:
        grouped[qid_to_comp[qid_fn(item)]].append(item)
    return [grouped[comp_id] for comp_id in sorted(grouped)]


def _cluster_false_answer_rate(
    outcomes: Sequence[AbstentionOutcome],
    qid_to_comp: Mapping[str, str],
) -> tuple[float, int, int]:
    """Return ``(cluster_far, failing_unans_clusters, total_unans_clusters)``."""
    unans_clusters: dict[str, bool] = {}
    for outcome in outcomes:
        if outcome.is_answerable:
            continue
        cid = qid_to_comp[outcome.query_id]
        unans_clusters[cid] = unans_clusters.get(cid, False) or outcome.answered
    total = len(unans_clusters)
    failing = sum(1 for failed in unans_clusters.values() if failed)
    return (failing / total if total else 0.0), failing, total


def _summarize_with_bootstrap(
    outcomes: Sequence[AbstentionOutcome],
    records: Sequence[dict[str, Any]],
    *,
    qid_to_comp: Mapping[str, str] | None = None,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute point estimates, 95% cluster-bootstrap CIs, AUROC, risk-coverage, and counts."""
    metric_fns: dict[str, Callable[[Sequence[AbstentionOutcome]], float]] = {
        "false_answer_rate": lambda xs: abstention_metrics(xs).false_answer_rate,
        "coverage": lambda xs: abstention_metrics(xs).coverage,
        "supported_answer_rate": lambda xs: abstention_metrics(xs).supported_answer_rate,
        "global_answer_precision": _global_answer_precision,
        "abstention_f1": lambda xs: abstention_metrics(xs).abstention_f1,
    }
    clusters = (
        _group_by_component(outcomes, lambda o: o.query_id, qid_to_comp)
        if qid_to_comp is not None
        else None
    )
    metrics_ci: dict[str, dict[str, float]] = {}
    for name, fn in metric_fns.items():
        if clusters is not None:
            ci = cluster_bootstrap_ci(
                clusters, fn, n_resamples=n_resamples, confidence=0.95, seed=seed
            )
        else:
            ci = bootstrap_ci(outcomes, fn, n_resamples=n_resamples, confidence=0.95, seed=seed)
        metrics_ci[name] = {
            "estimate": round(ci.estimate, 4),
            "ci95_lower": round(ci.lower, 4),
            "ci95_upper": round(ci.upper, 4),
        }

    supported = sum(1 for o in outcomes if o.answered and o.has_relevant_in_top_k)
    unsupported_ans = sum(
        1 for o in outcomes if o.is_answerable and o.answered and not o.has_relevant_in_top_k
    )
    false_ans = sum(1 for o in outcomes if not o.is_answerable and o.answered)
    abstained_unans = sum(1 for o in outcomes if not o.is_answerable and not o.answered)
    abstained_ans = sum(1 for o in outcomes if o.is_answerable and not o.answered)

    summary: dict[str, Any] = {
        "bootstrap_unit": "component_cluster" if clusters is not None else "query",
        "metrics_ci95": metrics_ci,
        "descriptive_auroc": round(_compute_auroc(records), 4),
        "risk_coverage_curve": _compute_risk_coverage_curve(records),
        "outcome_counts": {
            "supported_answer": supported,
            "unsupported_answer_total": unsupported_ans + false_ans,
            "unsupported_answer_on_answerable": unsupported_ans,
            "false_answer_on_unanswerable": false_ans,
            "abstained_total": abstained_unans + abstained_ans,
            "abstained_correct_unanswerable": abstained_unans,
            "abstained_missed_answerable": abstained_ans,
        },
    }
    if qid_to_comp is not None and clusters is not None:
        cluster_far, failing_c, total_c = _cluster_false_answer_rate(outcomes, qid_to_comp)
        unans_cluster_flags = [
            1.0 if any(o.answered for o in cluster) else 0.0
            for cluster in clusters
            if any(not o.is_answerable for o in cluster)
        ]
        cluster_far_ci = bootstrap_ci(
            unans_cluster_flags,
            lambda xs: sum(xs) / len(xs),
            n_resamples=n_resamples,
            confidence=0.95,
            seed=seed,
        )
        summary["cluster_false_answer_rate"] = {
            "estimate": round(cluster_far, 4),
            "ci95_lower": round(cluster_far_ci.lower, 4),
            "ci95_upper": round(cluster_far_ci.upper, 4),
            "failing_clusters": failing_c,
            "total_unanswerable_clusters": total_c,
        }
    return summary


def _paired_abstention_diff(
    baseline_outcomes: Sequence[AbstentionOutcome],
    candidate_outcomes: Sequence[AbstentionOutcome],
    *,
    qid_to_comp: Mapping[str, str] | None = None,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Paired cluster-bootstrap 95% CI for (candidate - baseline) across test components."""
    paired = list(zip(baseline_outcomes, candidate_outcomes, strict=True))
    paired_clusters = (
        _group_by_component(paired, lambda pair: pair[0].query_id, qid_to_comp)
        if qid_to_comp is not None
        else None
    )
    extractors: dict[str, Callable[[Sequence[AbstentionOutcome]], float]] = {
        "false_answer_rate": lambda xs: abstention_metrics(xs).false_answer_rate,
        "coverage": lambda xs: abstention_metrics(xs).coverage,
        "supported_answer_rate": lambda xs: abstention_metrics(xs).supported_answer_rate,
        "abstention_f1": lambda xs: abstention_metrics(xs).abstention_f1,
    }
    diffs: dict[str, dict[str, Any]] = {}
    for name, fn in extractors.items():

        def _diff_fn(
            sample: Sequence[tuple[AbstentionOutcome, AbstentionOutcome]],
            metric_fn: Callable[[Sequence[AbstentionOutcome]], float] = fn,
        ) -> float:
            base_s = [a for a, _ in sample]
            cand_s = [b for _, b in sample]
            return metric_fn(cand_s) - metric_fn(base_s)

        if paired_clusters is not None:
            ci = cluster_bootstrap_ci(
                paired_clusters, _diff_fn, n_resamples=n_resamples, confidence=0.95, seed=seed
            )
        else:
            ci = bootstrap_ci(paired, _diff_fn, n_resamples=n_resamples, confidence=0.95, seed=seed)
        diffs[name] = {
            "delta": round(ci.estimate, 4),
            "ci95_lower": round(ci.lower, 4),
            "ci95_upper": round(ci.upper, 4),
            "excludes_zero": bool(ci.lower > 0.0 or ci.upper < 0.0),
        }
    return diffs


def run_experiment_b(
    *,
    data_dir: Path,
    split_dir: Path,
    index_name: str,
    database_url: str,
    device: str | None = None,
    output_path: Path | None = None,
    cache_dir: Path = Path("artifacts/score_cache"),
) -> dict[str, Any]:
    """Execute Experiment B: calibrate & select gate on train, evaluate ONCE on test."""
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

    # Disjoint component-level cal/eval pools (211 test answerable unchanged for coverage)
    cal_qids = [*split.train_answerable_qids, *cal_unans_qids]
    eval_qids = [*split.test_answerable_qids, *eval_unans_qids]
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
        present_ids = {d.doc_id for d in docs}
        if present_ids & removed_docs:
            raise AssertionError(
                f"Leakage: index {index_name!r} contains removed documents!"
            )

        bm25 = Bm25Retriever(docs)
        dense = DenseRetriever(conn, index_name, embedder)

        # Stage 1: retrieve base candidates on calibration pool for threshold & gate selection
        cal_dense, cal_rrf20 = _retrieve_base_candidates(
            cal_qids,
            queries,
            dense,
            bm25,
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
        )

        # Retrieve base candidates on disjoint eval pool (kept untouched until winner is frozen)
        eval_dense, eval_rrf20 = _retrieve_base_candidates(
            eval_qids,
            queries,
            dense,
            bm25,
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
        )

    corpus_hash = compute_corpus_hash(docs)

    # --- CALIBRATION & SELECTION (3 gates, cal components strictly disjoint from eval) ---
    train_candidates: dict[str, dict[str, Any]] = {}
    reranker_models: dict[str, str] = {}

    # Candidate 1: Dense cosine reference gate (citable passages = RRF top-5)
    dense_cal_unans_scores = [
        max((d.score for d in cal_dense[qid]), default=float("-inf")) for qid in cal_unans_qids
    ]
    dense_tau = calibrate_threshold(
        dense_cal_unans_scores,
        max_false_answer_rate=settings.max_false_answer_rate,
    )
    dense_cal_outcomes, _ = _evaluate_gate(
        cal_qids,
        cal_unans_set,
        all_qrels,
        cal_dense,
        cal_rrf20,
        threshold=dense_tau,
        answer_top_k=settings.answer_top_k,
    )
    dense_cal_summary = abstention_metrics(dense_cal_outcomes)
    train_candidates["dense_cosine"] = {
        "gate_key": "dense_cosine",
        "label": "Dense cosine baseline (bge-small-en-v1.5)",
        "model": settings.embedding_model,
        "tau": dense_tau,
        "train_metrics": dense_cal_summary.model_dump(),
    }

    # Candidates 2 & 3: Cross-encoder gates on RRF top-20 (disk-cached per model + corpus hash)
    for gate_key, model_name in CANDIDATE_RERANKERS:
        reranker_models[gate_key] = model_name
        cache_key = ScoreCacheKey(
            model_name=model_name,
            corpus_hash=corpus_hash,
            index_name=index_name,
            top_k=settings.rerank_candidates,
            embedding_model=settings.embedding_model,
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
        )
        cache_file = cache_path_for(cache_dir, cache_key)
        cal_reranked = score_with_cache(
            qids=cal_qids,
            queries=queries,
            candidates_by_qid=cal_rrf20,
            cache_path=cache_file,
            cache_key=cache_key,
            scorer_factory=lambda m=model_name: CrossEncoderReranker(  # type: ignore[misc]
                model_name=m, device=device, batch_size=64
            ),
            verbose_label=f"{gate_key}:cal",
        )
        unans_scores = [
            max((d.score for d in cal_reranked[qid]), default=float("-inf"))
            for qid in cal_unans_qids
        ]
        tau = calibrate_threshold(
            unans_scores,
            max_false_answer_rate=settings.max_false_answer_rate,
        )
        outcomes, _ = _evaluate_gate(
            cal_qids,
            cal_unans_set,
            all_qrels,
            cal_reranked,
            cal_reranked,
            threshold=tau,
            answer_top_k=settings.answer_top_k,
        )
        summary = abstention_metrics(outcomes)
        short_name = model_name.split("/")[-1]
        train_candidates[gate_key] = {
            "gate_key": gate_key,
            "label": f"Cross-encoder ({short_name}, top-{settings.rerank_candidates})",
            "model": model_name,
            "tau": tau,
            "train_metrics": summary.model_dump(),
        }

    # Pre-registered selection rule on CALIBRATION ONLY:
    # highest coverage at FAR <= 5% (tie-break: supported_answer_rate, abstention_f1)
    selected_key = max(
        train_candidates,
        key=lambda k: (
            train_candidates[k]["train_metrics"]["coverage"],
            train_candidates[k]["train_metrics"]["supported_answer_rate"],
            train_candidates[k]["train_metrics"]["abstention_f1"],
        ),
    )
    selected_info = train_candidates[selected_key]

    # --- SINGLE FINAL EVALUATION ON DISJOINT EVAL SET ---
    test_evaluations: dict[str, dict[str, Any]] = {}
    test_outcomes_by_key: dict[str, list[AbstentionOutcome]] = {}

    # Always evaluate the required reference baseline (dense_cosine) at its frozen τ
    dense_eval_outcomes, dense_eval_records = _evaluate_gate(
        eval_qids,
        eval_unans_set,
        all_qrels,
        eval_dense,
        eval_rrf20,
        threshold=dense_tau,
        answer_top_k=settings.answer_top_k,
    )
    test_outcomes_by_key["dense_cosine"] = dense_eval_outcomes
    test_evaluations["dense_cosine"] = {
        "gate_key": "dense_cosine",
        "label": train_candidates["dense_cosine"]["label"],
        "model": train_candidates["dense_cosine"]["model"],
        "frozen_tau": float(dense_tau),
        **_summarize_with_bootstrap(
            dense_eval_outcomes, dense_eval_records, qid_to_comp=all_qid_to_comp
        ),
        "per_query": dense_eval_records,
    }

    # Evaluate the selected winning gate ONCE on eval (if distinct from dense_cosine)
    if selected_key != "dense_cosine":
        winner_model = reranker_models[selected_key]
        winner_tau = float(selected_info["tau"])
        winner_cache_key = ScoreCacheKey(
            model_name=winner_model,
            corpus_hash=corpus_hash,
            index_name=index_name,
            top_k=settings.rerank_candidates,
            embedding_model=settings.embedding_model,
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
        )
        winner_cache_file = cache_path_for(cache_dir, winner_cache_key)
        eval_reranked = score_with_cache(
            qids=eval_qids,
            queries=queries,
            candidates_by_qid=eval_rrf20,
            cache_path=winner_cache_file,
            cache_key=winner_cache_key,
            scorer_factory=lambda m=winner_model: CrossEncoderReranker(  # type: ignore[misc]
                model_name=m, device=device, batch_size=64
            ),
            verbose_label=f"{selected_key}:eval",
        )
        winner_eval_outcomes, winner_eval_records = _evaluate_gate(
            eval_qids,
            eval_unans_set,
            all_qrels,
            eval_reranked,
            eval_reranked,
            threshold=winner_tau,
            answer_top_k=settings.answer_top_k,
        )
        test_outcomes_by_key[selected_key] = winner_eval_outcomes
        test_evaluations[selected_key] = {
            "gate_key": selected_key,
            "label": selected_info["label"],
            "model": selected_info["model"],
            "frozen_tau": float(winner_tau),
            **_summarize_with_bootstrap(
                winner_eval_outcomes, winner_eval_records, qid_to_comp=all_qid_to_comp
            ),
            "per_query": winner_eval_records,
        }

    paired_diff: dict[str, dict[str, Any]] | None = None
    if selected_key != "dense_cosine":
        paired_diff = _paired_abstention_diff(
            test_outcomes_by_key["dense_cosine"],
            test_outcomes_by_key[selected_key],
            qid_to_comp=all_qid_to_comp,
        )

    payload: dict[str, Any] = {
        "experiment": "B_abstention",
        "dataset": "BEIR SciFact (reduced zero-leakage corpus, component-disjoint cal/eval)",
        "index_name": index_name,
        "corpus_size": len(docs),
        "removed_docs": len(removed_docs),
        "split_counts": {
            "train_answerable": len(split.train_answerable_qids),
            "cal_unanswerable": len(cal_unans_qids),
            "cal_unanswerable_components": len(partition.cal_component_ids),
            "test_answerable": len(split.test_answerable_qids),
            "eval_unanswerable": len(eval_unans_qids),
            "eval_unanswerable_components": len(partition.eval_component_ids),
            "eval_components_total": len({all_qid_to_comp[q] for q in eval_qids}),
            "cal_eval_component_overlap": 0,
        },
        "hardware": hardware,
        "calibration_rule": (
            f"Smallest observed score achieving FAR <= {settings.max_false_answer_rate:.0%} "
            "on unanswerable train queries; winner chosen by highest coverage on train."
        ),
        "train_calibration": list(train_candidates.values()),
        "selected_gate": {
            "gate_key": selected_key,
            "label": selected_info["label"],
            "model": selected_info["model"],
            "frozen_tau": float(selected_info["tau"]),
        },
        "test_results": test_evaluations,
        "paired_bootstrap_winner_vs_dense_baseline": paired_diff,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


def format_markdown_report(result: dict[str, Any]) -> str:
    """Format Experiment B train calibration + single test evaluation with 95% CIs."""
    sc = result["split_counts"]
    hw = result["hardware"]
    sel = result["selected_gate"]

    lines = [
        f"## Experiment B — Abstention calibrée hors LLM (index `{result['index_name']}`, "
        f"{result['corpus_size']} docs)",
        f"Hardware: {hw['cpu']} ({hw['accelerator']}), {hw['os']}",
        f"Cal: {sc['train_answerable']} avec réponse / {sc['cal_unanswerable']} sans réponse "
        f"({sc['cal_unanswerable_components']} grappes) | "
        f"Eval: {sc['test_answerable']} avec réponse / {sc['eval_unanswerable']} sans réponse "
        f"({sc['eval_unanswerable_components']} grappes)",
        "",
        "### 1. Calibration & sélection sur `train` uniquement (FAR <= 5 %)",
        "| Porte candidate | τ gelé | FAR (train) | Couverture (train) | "
        "Réponse appuyée (train) | F1 abstention (train) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cand in result["train_calibration"]:
        tm = cand["train_metrics"]
        mark = " **(sélectionnée)**" if cand["gate_key"] == sel["gate_key"] else ""
        lines.append(
            f"| {cand['label']}{mark} | {cand['tau']:.4f} | "
            f"{tm['false_answer_rate']:.2%} | {tm['coverage']:.2%} | "
            f"{tm['supported_answer_rate']:.2%} | {tm['abstention_f1']:.4f} |"
        )

    lines.append("")
    lines.append("### 2. Mesure finale unique sur `test` (IC 95 % bootstrap, 10 000 tirages)")
    lines.append(
        "| Porte (τ gelé sur train) | Réponses à tort (FAR) | Couverture | "
        "Réponse appuyée | Précision globale des réponses | F1 abstention | AUROC (descriptif) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    def _fmt_pct(ci: dict[str, float]) -> str:
        return f"{ci['estimate']:.1%} [{ci['ci95_lower']:.1%}, {ci['ci95_upper']:.1%}]"

    def _fmt_f1(ci: dict[str, float]) -> str:
        return f"{ci['estimate']:.4f} [{ci['ci95_lower']:.4f}, {ci['ci95_upper']:.4f}]"

    for key, ev in result["test_results"].items():
        m = ev["metrics_ci95"]
        tag = " *(gagnante train)*" if key == sel["gate_key"] else " *(référence)*"
        lines.append(
            f"| {ev['label']}{tag} (`τ={ev['frozen_tau']:.4f}`) | "
            f"{_fmt_pct(m['false_answer_rate'])} | {_fmt_pct(m['coverage'])} | "
            f"{_fmt_pct(m['supported_answer_rate'])} | "
            f"{_fmt_pct(m['global_answer_precision'])} | "
            f"{_fmt_f1(m['abstention_f1'])} | {ev['descriptive_auroc']:.4f} |"
        )

    diff = result.get("paired_bootstrap_winner_vs_dense_baseline")
    if diff is not None:
        lines.append("")
        lines.append(
            f"### 3. Différence appariée sur `test` ({sel['gate_key']} - dense_cosine, IC 95 %)"
        )
        for metric_name, entry in diff.items():
            flag = " *" if entry["excludes_zero"] else ""
            lines.append(
                f"- **{metric_name}** : {entry['delta']:+.4f} "
                f"[{entry['ci95_lower']:+.4f}, {entry['ci95_upper']:+.4f}]{flag}"
            )

    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser(description="Run Experiment B calibrated abstention.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/scifact_abstention"))
    parser.add_argument("--index", type=str, default=settings.abstention_index_name)
    parser.add_argument("--database-url", type=str, default=settings.database_url)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/experiment_b_abstention.json"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("artifacts/score_cache"),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_experiment_b(
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        index_name=args.index,
        database_url=args.database_url,
        device=args.device,
        output_path=args.output,
        cache_dir=args.cache_dir,
    )
    print(format_markdown_report(result))
    print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
