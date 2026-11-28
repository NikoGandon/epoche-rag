"""Validation of evals/metrics.py against ir-measures and hand-verified abstention cases."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import ir_measures
import pytest
from ir_measures import MRR, R, nDCG

from evals.download_scifact import load_qrels, load_queries
from evals.metrics import (
    AbstentionOutcome,
    abstention_metrics,
    bootstrap_ci,
    cluster_bootstrap_ci,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)


def _to_ir_measures_run(run: Mapping[str, Sequence[str]]) -> dict[str, dict[str, float]]:
    """Convert ranked doc_id lists into strictly descending score dicts for ir-measures."""
    return {
        qid: {doc_id: float(len(docs) - idx) for idx, doc_id in enumerate(docs)}
        for qid, docs in run.items()
    }


def test_retrieval_metrics_match_ir_measures_edge_cases() -> None:
    qrels: dict[str, dict[str, int]] = {
        "q1": {"d1": 1, "d3": 1},  # 2 relevant docs
        "q2": {"d5": 1},  # relevant doc outside top-5, inside top-10
        "q3": {"d9": 1},  # missing from run completely
        "q4": {"d2": 1},  # empty ranked list
    }
    run: dict[str, list[str]] = {
        "q1": ["d0", "d1", "d2", "d3", "d4"],
        "q2": ["d1", "d2", "d3", "d4", "d6", "d7", "d5", "d8"],
        "q4": [],
    }

    ref = ir_measures.calc_aggregate(
        [nDCG @ 5, nDCG @ 10, MRR @ 10, R @ 5, R @ 10, R @ 100],
        qrels,
        _to_ir_measures_run(run),
    )

    assert ndcg_at_k(qrels, run, k=5) == pytest.approx(ref[nDCG @ 5], abs=1e-9)
    assert ndcg_at_k(qrels, run, k=10) == pytest.approx(ref[nDCG @ 10], abs=1e-9)
    assert mrr_at_k(qrels, run, k=10) == pytest.approx(ref[MRR @ 10], abs=1e-9)
    assert recall_at_k(qrels, run, k=5) == pytest.approx(ref[R @ 5], abs=1e-9)
    assert recall_at_k(qrels, run, k=10) == pytest.approx(ref[R @ 10], abs=1e-9)
    assert recall_at_k(qrels, run, k=100) == pytest.approx(ref[R @ 100], abs=1e-9)


def test_retrieval_metrics_match_ir_measures_randomized() -> None:
    rng = random.Random(42)
    doc_pool = [f"d{i}" for i in range(60)]
    qrels: dict[str, dict[str, int]] = {}
    run: dict[str, list[str]] = {}

    for i in range(50):
        qid = f"q{i}"
        num_rel = rng.randint(1, 4)
        rel_docs = rng.sample(doc_pool, num_rel)
        qrels[qid] = {d: 1 for d in rel_docs}
        run[qid] = rng.sample(doc_pool, rng.randint(0, 30))

    ref = ir_measures.calc_aggregate(
        [nDCG @ 10, MRR @ 10, R @ 5, R @ 100],
        qrels,
        _to_ir_measures_run(run),
    )

    assert ndcg_at_k(qrels, run, k=10) == pytest.approx(ref[nDCG @ 10], abs=1e-9)
    assert mrr_at_k(qrels, run, k=10) == pytest.approx(ref[MRR @ 10], abs=1e-9)
    assert recall_at_k(qrels, run, k=5) == pytest.approx(ref[R @ 5], abs=1e-9)
    assert recall_at_k(qrels, run, k=100) == pytest.approx(ref[R @ 100], abs=1e-9)


def test_ndcg_graded_relevance_matches_trec_eval_linear_gain() -> None:
    """trec_eval / ir-measures uses linear gain: rel / log2(rank + 1)."""
    qrels = {"q1": {"d1": 2, "d2": 1}, "q2": {"d3": 3, "d4": 1}}
    run = {"q1": ["d2", "d1", "d9"], "q2": ["d9", "d4", "d3"]}
    ref = ir_measures.calc_aggregate([nDCG @ 10], qrels, _to_ir_measures_run(run))
    assert ndcg_at_k(qrels, run, k=10) == pytest.approx(ref[nDCG @ 10], abs=1e-9)


def test_metrics_on_real_scifact_bm25_if_downloaded() -> None:
    corpus_path = Path("data/scifact/corpus.jsonl")
    if not corpus_path.exists():
        pytest.skip("SciFact dataset not present locally")

    from epoche.db import load_corpus_jsonl
    from epoche.lexical import Bm25Retriever

    docs = load_corpus_jsonl(corpus_path)
    bm25 = Bm25Retriever(docs)
    queries = load_queries(Path("data/scifact/queries.jsonl"))
    qrels = load_qrels(Path("data/scifact/qrels/test.tsv"))

    run = {qid: [h.doc_id for h in bm25.search(queries[qid], top_k=100)] for qid in qrels}
    ref = ir_measures.calc_aggregate(
        [nDCG @ 10, MRR @ 10, R @ 5, R @ 100],
        qrels,
        _to_ir_measures_run(run),
    )

    assert ndcg_at_k(qrels, run, k=10) == pytest.approx(ref[nDCG @ 10], abs=1e-9)
    assert mrr_at_k(qrels, run, k=10) == pytest.approx(ref[MRR @ 10], abs=1e-9)
    assert recall_at_k(qrels, run, k=5) == pytest.approx(ref[R @ 5], abs=1e-9)
    assert recall_at_k(qrels, run, k=100) == pytest.approx(ref[R @ 100], abs=1e-9)


def test_abstention_metrics_hand_verified() -> None:
    # 4 answerable queries:
    #   a1: answered, relevant in top-5  (supported)
    #   a2: answered, relevant in top-5  (supported)
    #   a3: answered, NO relevant in top-5 (unsupported answer)
    #   a4: abstained                    (false positive abstention)
    # 4 unanswerable queries:
    #   u1, u2, u3: abstained            (true positive abstentions)
    #   u4: answered                     (false answer / FN abstention)
    outcomes = [
        AbstentionOutcome(
            query_id="a1", is_answerable=True, answered=True, has_relevant_in_top_k=True
        ),
        AbstentionOutcome(
            query_id="a2", is_answerable=True, answered=True, has_relevant_in_top_k=True
        ),
        AbstentionOutcome(
            query_id="a3", is_answerable=True, answered=True, has_relevant_in_top_k=False
        ),
        AbstentionOutcome(
            query_id="a4", is_answerable=True, answered=False, has_relevant_in_top_k=False
        ),
        AbstentionOutcome(
            query_id="u1", is_answerable=False, answered=False, has_relevant_in_top_k=False
        ),
        AbstentionOutcome(
            query_id="u2", is_answerable=False, answered=False, has_relevant_in_top_k=False
        ),
        AbstentionOutcome(
            query_id="u3", is_answerable=False, answered=False, has_relevant_in_top_k=False
        ),
        AbstentionOutcome(
            query_id="u4", is_answerable=False, answered=True, has_relevant_in_top_k=False
        ),
    ]

    summary = abstention_metrics(outcomes)
    # FAR = 1 / 4 = 0.25
    assert summary.false_answer_rate == pytest.approx(0.25)
    # Coverage = 3 / 4 = 0.75
    assert summary.coverage == pytest.approx(0.75)
    # Supported answer rate = 2 / 4 = 0.50
    assert summary.supported_answer_rate == pytest.approx(0.50)
    # Abstention F1: TP=3, FP=1, FN=1 -> precision=3/4, recall=3/4 -> F1=0.75
    assert summary.abstention_f1 == pytest.approx(0.75)


def test_abstention_metrics_degenerate_policies() -> None:
    # Always answer -> FAR=1.0, coverage=1.0, abstention_f1=0.0
    always_answer = [
        AbstentionOutcome(
            query_id="a1", is_answerable=True, answered=True, has_relevant_in_top_k=True
        ),
        AbstentionOutcome(
            query_id="u1", is_answerable=False, answered=True, has_relevant_in_top_k=False
        ),
    ]
    res = abstention_metrics(always_answer)
    assert res.false_answer_rate == pytest.approx(1.0)
    assert res.coverage == pytest.approx(1.0)
    assert res.supported_answer_rate == pytest.approx(1.0)
    assert res.abstention_f1 == pytest.approx(0.0)


def test_bootstrap_ci_properties_and_determinism() -> None:
    values = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]

    def mean_fn(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs)

    ci1 = bootstrap_ci(values, mean_fn, n_resamples=2_000, confidence=0.95, seed=42)
    ci2 = bootstrap_ci(values, mean_fn, n_resamples=2_000, confidence=0.95, seed=42)

    assert ci1 == ci2
    assert ci1.estimate == pytest.approx(0.7)
    assert 0.0 <= ci1.lower <= ci1.estimate <= ci1.upper <= 1.0
    assert ci1.lower < ci1.upper

    # Constant values -> zero-width interval
    const_ci = bootstrap_ci([0.5] * 20, mean_fn, n_resamples=500, confidence=0.95, seed=42)
    assert const_ci.lower == pytest.approx(0.5)
    assert const_ci.estimate == pytest.approx(0.5)
    assert const_ci.upper == pytest.approx(0.5)


def test_cluster_bootstrap_matches_singletons_and_widens_on_correlated_clusters() -> None:
    def mean_fn(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs)

    values = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    singleton_clusters = [[v] for v in values]

    ci_flat = bootstrap_ci(values, mean_fn, n_resamples=2_000, confidence=0.95, seed=42)
    ci_clust = cluster_bootstrap_ci(
        singleton_clusters, mean_fn, n_resamples=2_000, confidence=0.95, seed=42
    )
    assert ci_clust == ci_flat

    # Correlated clusters of identical pairs (4 clusters of size 2 vs 8 independent draws):
    # cluster bootstrap must yield a wider CI than naive query-level bootstrap.
    paired_values = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] * 3
    paired_clusters = [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]] * 3
    ci_naive = bootstrap_ci(paired_values, mean_fn, n_resamples=4_000, confidence=0.95, seed=42)
    ci_grouped = cluster_bootstrap_ci(
        paired_clusters, mean_fn, n_resamples=4_000, confidence=0.95, seed=42
    )
    assert ci_grouped.estimate == pytest.approx(ci_naive.estimate)
    assert (ci_grouped.upper - ci_grouped.lower) > (ci_naive.upper - ci_naive.lower)
