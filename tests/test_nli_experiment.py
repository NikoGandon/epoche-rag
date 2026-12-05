"""Unit tests for Experiment D pure scoring, AUROC, veracity, and SciFact-Open evaluation."""

from __future__ import annotations

import pytest

from epoche.nli import NliScore
from epoche.schemas import ScoredDocument
from evals.download_scifact_open import SciFactOpenClaim, SciFactOpenEvidence
from evals.run_nli_experiment import (
    aggregate_nli_gate,
    aggregate_two_stage_gate,
    compute_auroc,
    evaluate_scifact_open_gate,
    oracle_coverage_at_far_budget,
)


def test_compute_auroc_exact_and_ties() -> None:
    assert compute_auroc([0.9, 0.8], [0.2, 0.1]) == pytest.approx(1.0)
    assert compute_auroc([0.1, 0.2], [0.8, 0.9]) == pytest.approx(0.0)
    assert compute_auroc([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.5)
    assert compute_auroc([], [0.1]) is None


def test_aggregate_nli_gate_modes() -> None:
    hits = [
        ScoredDocument(doc_id="d1", score=1.0, title="T1", text="A"),
        ScoredDocument(doc_id="d2", score=0.9, title="T2", text="B"),
        ScoredDocument(doc_id="d3", score=0.8, title="T3", text="C"),
    ]
    # d1: split probability (entail=0.45, neutral=0.10, contra=0.45) -> ans=0.90, max_dec=0.45
    # d2: sharp contradiction (entail=0.02, neutral=0.15, contra=0.83) -> ans=0.85, max_dec=0.83
    triplets = {
        "d1": (0.45, 0.10, 0.45),
        "d2": (0.02, 0.15, 0.83),
        "d3": (0.05, 0.90, 0.05),
    }
    s_ans, d_ans, nli_ans = aggregate_nli_gate(hits, triplets, top_k=3, score_mode="answerability")
    assert s_ans == pytest.approx(0.90)
    assert d_ans == "d1"
    assert nli_ans is not None

    s_dec, d_dec, nli_dec = aggregate_nli_gate(hits, triplets, top_k=3, score_mode="max_decisive")
    assert s_dec == pytest.approx(0.83)
    assert d_dec == "d2"
    assert nli_dec is not None

    rr = {"d1": 0.40, "d2": 0.95, "d3": 0.10}
    s_rr1, d_rr1, _ = aggregate_two_stage_gate(hits, rr, triplets, top_k=3, mode="rr1_nli")
    assert d_rr1 == "d2"
    assert s_rr1 == pytest.approx(0.85)
    s_prod, d_prod, _ = aggregate_two_stage_gate(hits, rr, triplets, top_k=3, mode="max_prod")
    assert d_prod == "d2"
    assert s_prod == pytest.approx(0.95 * 0.85)


def test_evaluate_scifact_open_gate_and_veracity() -> None:
    claims = [
        SciFactOpenClaim(
            claim_id="c1",
            text="Claim 1",
            evidence={
                "d1": SciFactOpenEvidence(doc_id="d1", label="SUPPORT", provenance="citation")
            },
            source_doc_id="s1",
        ),
        SciFactOpenClaim(
            claim_id="c2",
            text="Claim 2",
            evidence={
                "d2": SciFactOpenEvidence(doc_id="d2", label="CONTRADICT", provenance="pooling")
            },
            source_doc_id="s2",
        ),
        SciFactOpenClaim(claim_id="c3", text="NEI 1", evidence={}, source_doc_id="s3"),
        SciFactOpenClaim(claim_id="c4", text="NEI 2 (same src)", evidence={}, source_doc_id="s3"),
        SciFactOpenClaim(claim_id="c5", text="NEI 3", evidence={}, source_doc_id="s4"),
    ]
    scores = {"c1": 0.95, "c2": 0.90, "c3": 0.80, "c4": 0.20, "c5": 0.10}
    winning_doc = {"c1": "d1", "c2": "d99", "c3": "d3", "c4": "d4", "c5": "d5"}
    pools = {"c1": ["d1"], "c2": ["d99", "d2"], "c3": ["d3"], "c4": ["d4"], "c5": ["d5"]}
    winning_nli = {
        "c1": NliScore(entailment=0.92, neutral=0.05, contradiction=0.03),
        "c2": NliScore(entailment=0.05, neutral=0.10, contradiction=0.85),
        "c3": NliScore(entailment=0.70, neutral=0.20, contradiction=0.10),
        "c4": NliScore(entailment=0.10, neutral=0.80, contradiction=0.10),
        "c5": NliScore(entailment=0.05, neutral=0.90, contradiction=0.05),
    }

    ev = evaluate_scifact_open_gate(
        claims,
        scores,
        winning_doc,
        pools,
        threshold=0.85,
        winning_nli_by_id=winning_nli,
    )
    assert ev["n_nei_clusters"] == 2
    assert ev["nei_cluster_false"] == 0
    assert ev["nei_cluster_far"] == pytest.approx(0.0)
    assert ev["coverage"] == pytest.approx(1.0)
    # Only c1 has winning_doc in gold evidence (c2 has gold d2 in pool, not winning)
    assert ev["evidence_grounded_winning_count"] == 1
    assert ev["evidence_grounded_pool_count"] == 2
    assert ev["auroc_query"] == pytest.approx(1.0)
    assert ev["veracity"]["answered_single_label"]["accuracy"] == pytest.approx(1.0)
    assert ev["veracity"]["evidence_grounded_winning_doc"]["n"] == 1
    assert ev["veracity"]["evidence_grounded_winning_doc"]["accuracy"] == pytest.approx(1.0)

    # At tau=0.75: c3 triggers false answer on cluster s3 (1/2 cluster FAR, 1/3 query FAR)
    ev2 = evaluate_scifact_open_gate(
        claims,
        scores,
        winning_doc,
        pools,
        threshold=0.75,
    )
    assert ev2["nei_cluster_false"] == 1
    assert ev2["nei_cluster_far"] == pytest.approx(0.5)
    assert ev2["nei_query_far"] == pytest.approx(1.0 / 3.0)

    oracle = oracle_coverage_at_far_budget(claims, scores, winning_doc, pools, max_cluster_far=0.05)
    assert oracle["nei_cluster_far"] == pytest.approx(0.0)
    assert oracle["coverage"] == pytest.approx(1.0)
