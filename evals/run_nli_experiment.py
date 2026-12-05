"""Experiment D: NLI semantic verifier on BEIR SciFact (LOCO) and SciFact-Open (blind transfer).

Tests whether replacing or complementing retrieval scores with a deterministic non-LLM
3-class NLI verifier (``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli``, pinned revision,
CPU float32, ``truncation="only_first"``) breaks past the ~20-25% coverage ceiling found
in Experiments B and C.

Pre-registered primary NLI gate (frozen before inspecting SciFact-Open):
- Candidate pool: RRF top-10 (exact dense top-100 + BM25 top-100, RRF k=60)
- Scalar abstention score: ``max_{d in RRF top-10} (1 - P(neutral | d, claim))``
- Calibration: PAC-LTT (alpha=5%, delta=5%) on all 572 BEIR SciFact LOCO virtual components

Secondary diagnostic variants (computed from the exact same cached 3-class NLI triplets):
- ``nli_top5``: ``1 - P(neutral)`` over RRF top-5
- ``nli_top10_max_decisive``: ``max(P(entail), P(contradict))`` over RRF top-10

Parts:
1. ``scifact_loco``: apples-to-apples Experiment C LOCO protocol (E1/E2/E3/E4 + label-noise
   sensitivity) on BEIR SciFact (572 virtual components + 172 real removed components).
2. ``scifact_open``: fresh blind benchmark (279 claims: 206 answerable + 73 natural NEI across
   61 source_doc_id clusters, 12,236 hard-negative candidate abstracts in ``scifact_open``):
   - Retrieval metrics on the 206 answerable claims
   - D1 zero-shot transfer of BEIR SciFact frozen thresholds (dense, rerank, NLI)
   - D2 oracle <=5% NEI cluster FAR ceiling & in-domain 200-seed LOCO+NEI calibration
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from epoche.calibration import compute_corpus_sha256
from epoche.config import Settings
from epoche.db import connect, count_embedded_documents, fetch_all_documents, search_dense
from epoche.embeddings import BgeEmbedder
from epoche.fusion import reciprocal_rank_fusion
from epoche.gate import ConformalCalibrationResult, oracle_far_quantile
from epoche.lexical import Bm25Retriever
from epoche.nli import (
    DEFAULT_NLI_MODEL,
    DEFAULT_NLI_REVISION,
    NliLabel,
    NliScore,
    TransformersNliVerifier,
)
from epoche.reranker import CrossEncoderReranker, _format_candidate_text
from epoche.schemas import ScoredDocument
from evals.download_scifact import load_qrels, load_queries
from evals.download_scifact_open import (
    SciFactOpenClaim,
    build_scifact_open_components,
    load_scifact_open_claims,
)
from evals.loco import (
    RULE_NAMES,
    calibrate_rules,
    clopper_pearson_two_sided,
    component_unit_scores,
    evaluate_threshold,
    exclude_docs,
    quantile_summary,
    repeated_component_partitions,
    rule_threshold,
    sanitize_for_json,
)
from evals.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from evals.nli_pair_cache import (
    NliTriplet,
    load_nli_pair_cache,
    nli_pair_cache_path_for,
    save_nli_pair_cache,
    score_missing_nli_pairs,
    triplet_to_nli_score,
)
from evals.pair_cache import (
    PairCacheKey,
    load_pair_cache,
    pair_cache_path_for,
    save_pair_cache,
    score_missing_pairs,
)
from evals.run_loco_calibration import (
    RERANKER_DTYPE,
    RERANKER_MAX_LENGTH,
    _load_label_noise_qids,
    _retrieve_lists,
    _run_e1,
    _run_e2,
    _run_e3,
    _run_e4,
)
from evals.run_retrieval import detect_hardware
from evals.split_unanswerable import (
    UnanswerableSplit,
    find_connected_components,
    map_queries_to_components,
    verify_zero_leakage,
)

NLI_DTYPE = "float32"
NLI_MAX_LENGTH = 512
DEFAULT_NLI_CANDIDATES = 10
NLI_SCORE_MODES: tuple[str, ...] = ("nli_top10", "nli_top5", "nli_top10_max_decisive")
ScoreMode = Literal["answerability", "max_decisive"]
TwoStageMode = Literal["rr1_nli", "rr1_prod", "max_prod"]


def aggregate_two_stage_gate(
    hits: Sequence[ScoredDocument],
    rerank_scores: Mapping[str, float],
    doc_triplets: Mapping[str, NliTriplet],
    *,
    top_k: int,
    mode: TwoStageMode,
) -> tuple[float, str | None, NliScore | None]:
    """Post-hoc two-stage relevance + NLI aggregation over ``hits[:top_k]``.

    - ``rr1_nli``: pick the single top-1 passage by cross-encoder rerank score, then return
      its NLI answerability ``1 - P(neutral)`` (1 NLI pass per query).
    - ``rr1_prod``: pick top-1 by rerank, return ``rerank_score * (1 - P(neutral))``.
    - ``max_prod``: pick the passage maximizing ``rerank_score * (1 - P(neutral))``.
    """
    pool = hits[:top_k]
    if not pool:
        return float("-inf"), None, None
    if mode in ("rr1_nli", "rr1_prod"):
        best_doc = max(pool, key=lambda d: (rerank_scores[d.doc_id], d.doc_id))
        nli = triplet_to_nli_score(doc_triplets[best_doc.doc_id])
        score = (
            nli.answerability
            if mode == "rr1_nli"
            else rerank_scores[best_doc.doc_id] * nli.answerability
        )
        return score, best_doc.doc_id, nli
    best_score = float("-inf")
    best_id: str | None = None
    best_nli: NliScore | None = None
    for doc in pool:
        nli = triplet_to_nli_score(doc_triplets[doc.doc_id])
        val = rerank_scores[doc.doc_id] * nli.answerability
        if val > best_score:
            best_score = val
            best_id = doc.doc_id
            best_nli = nli
    return best_score, best_id, best_nli


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float | None:
    """Exact Mann-Whitney U AUROC with 0.5 tie credit (returns None if either class is empty)."""
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def aggregate_nli_gate(
    hits: Sequence[ScoredDocument],
    doc_triplets: Mapping[str, NliTriplet],
    *,
    top_k: int,
    score_mode: ScoreMode = "answerability",
) -> tuple[float, str | None, NliScore | None]:
    """Return ``(best_score, winning_doc_id, winning_nli_score)`` across ``hits[:top_k]``."""
    best_score = float("-inf")
    best_doc_id: str | None = None
    best_nli: NliScore | None = None
    for doc in hits[:top_k]:
        triplet = doc_triplets.get(doc.doc_id)
        if triplet is None:
            raise KeyError(f"Missing NLI triplet for doc_id={doc.doc_id!r}")
        nli = triplet_to_nli_score(triplet)
        val = nli.answerability if score_mode == "answerability" else nli.max_decisive
        if val > best_score:
            best_score = val
            best_doc_id = doc.doc_id
            best_nli = nli
    return best_score, best_doc_id, best_nli


def _veracity_metrics(
    claims: Sequence[SciFactOpenClaim],
    answered_ids: Collection[str],
    winning_doc_by_id: Mapping[str, str | None],
    winning_nli_by_id: Mapping[str, NliScore | None],
) -> dict[str, Any]:
    """Compute SUPPORTS vs REFUTES accuracy and macro-F1 on answered claims."""
    answered_set = set(answered_ids)

    def _summarize(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        if not pairs:
            return {"n": 0, "accuracy": None, "macro_f1": None, "confusion": {}}
        correct = sum(1 for gold, pred in pairs if gold == pred)
        confusion: dict[str, int] = {}
        f1s: list[float] = []
        for cls in ("SUPPORT", "CONTRADICT"):
            tp = sum(1 for g, p in pairs if g == cls and p == cls)
            fp = sum(1 for g, p in pairs if g != cls and p == cls)
            fn = sum(1 for g, p in pairs if g == cls and p != cls)
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
        for g, p in pairs:
            key = f"gold_{g}__pred_{p}"
            confusion[key] = confusion.get(key, 0) + 1
        return {
            "n": len(pairs),
            "accuracy": correct / len(pairs),
            "macro_f1": sum(f1s) / len(f1s),
            "confusion": confusion,
        }

    # 1. All answered single-label answerable claims
    all_single_label: list[tuple[str, str]] = []
    # 2. Evidence-grounded answered claims (winning doc is in gold claim.evidence)
    grounded_pairs: list[tuple[str, str]] = []

    for claim in claims:
        if not claim.answerable or claim.claim_id not in answered_set:
            continue
        nli = winning_nli_by_id.get(claim.claim_id)
        if nli is None:
            continue
        pred = "SUPPORT" if nli.verdict == NliLabel.SUPPORTS else "CONTRADICT"
        labels = claim.evidence_labels
        if len(labels) == 1:
            gold_label = next(iter(labels))
            all_single_label.append((gold_label, pred))
        win_doc = winning_doc_by_id.get(claim.claim_id)
        if win_doc is not None and win_doc in claim.evidence:
            grounded_pairs.append((claim.evidence[win_doc].label, pred))

    return {
        "answered_single_label": _summarize(all_single_label),
        "evidence_grounded_winning_doc": _summarize(grounded_pairs),
    }


def evaluate_scifact_open_gate(
    claims: Sequence[SciFactOpenClaim],
    scores_by_id: Mapping[str, float],
    winning_doc_by_id: Mapping[str, str | None],
    pool_doc_ids_by_id: Mapping[str, Collection[str]],
    *,
    threshold: float,
    winning_nli_by_id: Mapping[str, NliScore | None] | None = None,
    exclude_claim_ids: Collection[str] = (),
) -> dict[str, Any]:
    """Evaluate a gate threshold on SciFact-Open (natural NEI clusters + answerable claims)."""
    excluded = set(exclude_claim_ids)
    active_claims = [c for c in claims if c.claim_id not in excluded]
    ans_claims = [c for c in active_claims if c.answerable]
    nei_claims = [c for c in active_claims if not c.answerable]

    # Natural NEI clusters grouped by source_doc_id
    nei_cluster_map = {c.claim_id: c.cluster_id for c in nei_claims}
    nei_scores = {c.claim_id: float(scores_by_id[c.claim_id]) for c in nei_claims}
    ans_scores = {c.claim_id: float(scores_by_id[c.claim_id]) for c in ans_claims}

    nei_units = component_unit_scores(nei_scores, nei_cluster_map)
    n_nei_clusters = len(nei_units)
    nei_cluster_false = sum(1 for s in nei_units.values() if s >= threshold)
    nei_cluster_far = nei_cluster_false / n_nei_clusters if n_nei_clusters else 0.0
    ci_lo, ci_hi = clopper_pearson_two_sided(nei_cluster_false, n_nei_clusters)

    nei_query_false = sum(1 for s in nei_scores.values() if s >= threshold)
    nei_query_far = nei_query_false / len(nei_claims) if nei_claims else 0.0

    answered_ans = [c for c in ans_claims if ans_scores[c.claim_id] >= threshold]
    n_answered = len(answered_ans)
    coverage = n_answered / len(ans_claims) if ans_claims else 0.0

    grounded_winning = [
        c
        for c in answered_ans
        if winning_doc_by_id.get(c.claim_id) in c.evidence
    ]
    grounded_in_pool = [
        c
        for c in answered_ans
        if bool(set(pool_doc_ids_by_id.get(c.claim_id, ())) & set(c.evidence.keys()))
    ]
    total_answered = n_answered + nei_query_false
    global_precision = n_answered / total_answered if total_answered else None
    grounded_precision = len(grounded_winning) / total_answered if total_answered else None

    auroc_query = compute_auroc(list(ans_scores.values()), list(nei_scores.values()))
    auroc_cluster = compute_auroc(list(ans_scores.values()), list(nei_units.values()))

    out: dict[str, Any] = {
        "threshold": threshold,
        "n_answerable": len(ans_claims),
        "n_nei_queries": len(nei_claims),
        "n_nei_clusters": n_nei_clusters,
        "nei_cluster_far": nei_cluster_far,
        "nei_cluster_false": nei_cluster_false,
        "nei_cluster_far_ci95": [ci_lo, ci_hi],
        "nei_query_far": nei_query_far,
        "nei_query_false": nei_query_false,
        "coverage": coverage,
        "answered": n_answered,
        "evidence_grounded_coverage_winning": (
            len(grounded_winning) / len(ans_claims) if ans_claims else 0.0
        ),
        "evidence_grounded_winning_count": len(grounded_winning),
        "evidence_grounded_coverage_pool": (
            len(grounded_in_pool) / len(ans_claims) if ans_claims else 0.0
        ),
        "evidence_grounded_pool_count": len(grounded_in_pool),
        "winning_doc_evidence_precision_given_ans": (
            len(grounded_winning) / n_answered if n_answered else None
        ),
        "global_precision": global_precision,
        "grounded_global_precision": grounded_precision,
        "auroc_query": auroc_query,
        "auroc_cluster": auroc_cluster,
    }
    if winning_nli_by_id is not None:
        out["veracity"] = _veracity_metrics(
            active_claims,
            [c.claim_id for c in answered_ans],
            winning_doc_by_id,
            winning_nli_by_id,
        )
    return out


def oracle_coverage_at_far_budget(
    claims: Sequence[SciFactOpenClaim],
    scores_by_id: Mapping[str, float],
    winning_doc_by_id: Mapping[str, str | None],
    pool_doc_ids_by_id: Mapping[str, Collection[str]],
    *,
    max_cluster_far: float = 0.05,
    winning_nli_by_id: Mapping[str, NliScore | None] | None = None,
    exclude_claim_ids: Collection[str] = (),
) -> dict[str, Any]:
    """Find the lowest threshold achieving ``nei_cluster_far <= max_cluster_far``."""
    excluded = set(exclude_claim_ids)
    nei_claims = [c for c in claims if not c.answerable and c.claim_id not in excluded]
    nei_cluster_map = {c.claim_id: c.cluster_id for c in nei_claims}
    nei_scores = {c.claim_id: float(scores_by_id[c.claim_id]) for c in nei_claims}
    nei_units = component_unit_scores(nei_scores, nei_cluster_map)
    unit_vals = sorted(nei_units.values())
    n = len(unit_vals)
    # Candidate thresholds: all observed unit scores + nextafter(max)
    candidates = sorted(set(unit_vals))
    chosen_tau = math.nextafter(unit_vals[-1], math.inf) if unit_vals else 0.0
    for cand in candidates:
        false_cnt = sum(1 for v in unit_vals if v >= cand)
        if false_cnt / n <= max_cluster_far:
            chosen_tau = cand
            break
    return evaluate_scifact_open_gate(
        claims,
        scores_by_id,
        winning_doc_by_id,
        pool_doc_ids_by_id,
        threshold=chosen_tau,
        winning_nli_by_id=winning_nli_by_id,
        exclude_claim_ids=exclude_claim_ids,
    )


def _run_scifact_loco_nli(
    *,
    settings: Settings,
    data_dir: Path,
    split_dir: Path,
    cache_dir: Path,
    exp_c_path: Path,
    nli_model: str,
    nli_revision: str,
    nli_candidates: int,
    n_seeds: int,
    cal_fraction: float,
    alpha: float,
    delta: float,
    chunk_size: int,
    verifier_box: dict[str, TransformersNliVerifier],
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Run Experiment C LOCO protocol on BEIR SciFact for the NLI verifier.

    Returns ``(scifact_loco_report, frozen_thresholds_by_gate)`` where
    ``frozen_thresholds_by_gate[gate_name] = {"pac_ltt": tau_pac, "marginal": tau_marg}``.
    """
    scifact_dir = data_dir / "scifact"
    queries = load_queries(scifact_dir / "queries.jsonl")
    train_qrels = load_qrels(scifact_dir / "qrels/train.tsv")
    test_qrels = load_qrels(scifact_dir / "qrels/test.tsv")
    split = UnanswerableSplit.model_validate_json(
        (split_dir / "split.json").read_text(encoding="utf-8")
    )
    verify_zero_leakage(split, train_qrels, test_qrels)

    components = find_connected_components(train_qrels, test_qrels)
    train_map, test_map = map_queries_to_components(train_qrels, test_qrels)
    query_to_comp: dict[str, str] = {**train_map, **test_map}
    comp_docs: dict[str, frozenset[str]] = {}
    removed_comps: set[str] = set()
    unans_qids_set = set(split.train_unanswerable_qids) | set(split.test_unanswerable_qids)
    for idx, comp in enumerate(components):
        cid = f"comp_{idx:04d}"
        comp_docs[cid] = frozenset(comp.doc_ids)
        comp_qids = set(comp.train_qids) | set(comp.test_qids)
        if comp_qids and comp_qids.issubset(unans_qids_set):
            removed_comps.add(cid)
    all_comp_ids = sorted(comp_docs)
    all_qids = sorted(query_to_comp)
    unans_qids = sorted(unans_qids_set)
    answerable_qids = sorted(q for q in all_qids if q not in unans_qids_set)
    test_answerable_qids = sorted(split.test_answerable_qids)

    excluded_by_qid = {qid: comp_docs[query_to_comp[qid]] for qid in all_qids}
    label_noise_path = Path("evals/label_noise_audit.json")
    label_noise_qids = _load_label_noise_qids(label_noise_path)

    embedder = BgeEmbedder(
        model_name=settings.embedding_model,
        query_prefix=settings.bge_query_prefix,
        device=settings.inference_device,
        revision=settings.embedding_model_revision,
    )
    print(f"[scifact] embedding {len(all_qids)} queries on {embedder.device}...")
    q_vecs = embedder.embed_queries([queries[q] for q in all_qids])
    vec_by_qid = dict(zip(all_qids, q_vecs, strict=True))

    with connect(settings.database_url) as conn:
        full_docs = fetch_all_documents(conn, settings.default_index_name)
        abs_docs = fetch_all_documents(conn, settings.abstention_index_name)
        if count_embedded_documents(conn, settings.default_index_name) != len(full_docs):
            raise RuntimeError(f"Index {settings.default_index_name!r} is missing embeddings")
        if count_embedded_documents(conn, settings.abstention_index_name) != len(abs_docs):
            raise RuntimeError(f"Index {settings.abstention_index_name!r} is missing embeddings")

        corpus_sha = compute_corpus_sha256(full_docs)
        doc_texts = {
            d.doc_id: _format_candidate_text(
                ScoredDocument(doc_id=d.doc_id, score=0.0, title=d.title, text=d.text)
            )
            for d in full_docs
        }
        bm25_full = Bm25Retriever(full_docs)
        bm25_abs = Bm25Retriever(abs_docs)

        print(f"[scifact] retrieving RRF top-{nli_candidates} lists on scifact_full...")
        lists_full = _retrieve_lists(
            conn,
            settings.default_index_name,
            vec_by_qid,
            all_qids,
            queries,
            bm25_full,
            excluded_by_qid=excluded_by_qid,
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=nli_candidates,
        )
        print(f"[scifact] retrieving RRF top-{nli_candidates} lists on scifact_abstention...")
        lists_abs = _retrieve_lists(
            conn,
            settings.abstention_index_name,
            vec_by_qid,
            unans_qids,
            queries,
            bm25_abs,
            excluded_by_qid={},
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=nli_candidates,
        )

    pairs_needed: dict[str, set[str]] = {}
    for qid in all_qids:
        bag = pairs_needed.setdefault(qid, set())
        for hit in lists_full[qid]["rrf_full"]:
            bag.add(hit.doc_id)
        for hit in lists_full[qid]["rrf_virtual"]:
            bag.add(hit.doc_id)
    for qid in unans_qids:
        bag = pairs_needed.setdefault(qid, set())
        for hit in lists_abs[qid]["rrf_full"]:
            bag.add(hit.doc_id)

    nli_key = PairCacheKey(
        model_name=nli_model,
        model_revision=nli_revision,
        device=settings.inference_device,
        dtype=NLI_DTYPE,
        max_length=NLI_MAX_LENGTH,
        corpus_sha256=corpus_sha,
    )
    nli_cache_path = nli_pair_cache_path_for(cache_dir, nli_key)
    nli_cache = load_nli_pair_cache(nli_cache_path, nli_key)
    total_needed = sum(len(v) for v in pairs_needed.values())
    cached_already = sum(
        1 for qid, dids in pairs_needed.items() for d in dids if d in nli_cache.get(qid, {})
    )
    print(
        f"[scifact] NLI pairs needed={total_needed}, cached={cached_already}, "
        f"missing={total_needed - cached_already}"
    )

    if cached_already < total_needed:
        if "verifier" not in verifier_box:
            verifier_box["verifier"] = TransformersNliVerifier(
                model_name=nli_model,
                device=settings.inference_device,
                revision=nli_revision,
                max_length=NLI_MAX_LENGTH,
            )

        def _checkpoint(done: int, total: int) -> None:
            save_nli_pair_cache(nli_cache_path, nli_key, nli_cache)
            print(f"[scifact] NLI scored {done}/{total} pairs (saved -> {nli_cache_path.name})")

        score_missing_nli_pairs(
            verifier_box["verifier"],
            pairs_needed,
            nli_cache,
            (queries, doc_texts),
            chunk_size=chunk_size,
            on_chunk=_checkpoint,
        )
        save_nli_pair_cache(nli_cache_path, nli_key, nli_cache)

    variant_specs: list[tuple[str, int, ScoreMode]] = [
        ("nli_top10", nli_candidates, "answerability"),
        ("nli_top5", min(5, nli_candidates), "answerability"),
        ("nli_top10_max_decisive", nli_candidates, "max_decisive"),
    ]

    report_variants: dict[str, Any] = {}
    frozen_thresholds: dict[str, dict[str, float]] = {}

    for variant_name, top_k, mode in variant_specs:
        ans_full: dict[str, float] = {}
        virt_full: dict[str, float] = {}
        real_abs: dict[str, float] = {}
        for qid in all_qids:
            s_ans, _, _ = aggregate_nli_gate(
                lists_full[qid]["rrf_full"], nli_cache[qid], top_k=top_k, score_mode=mode
            )
            s_virt, _, _ = aggregate_nli_gate(
                lists_full[qid]["rrf_virtual"], nli_cache[qid], top_k=top_k, score_mode=mode
            )
            ans_full[qid] = s_ans
            virt_full[qid] = s_virt
        for qid in unans_qids:
            s_real, _, _ = aggregate_nli_gate(
                lists_abs[qid]["rrf_full"], nli_cache[qid], top_k=top_k, score_mode=mode
            )
            real_abs[qid] = s_real

        test_ans_scores = {qid: ans_full[qid] for qid in test_answerable_qids}

        e1 = _run_e1(virt_full, real_abs, removed_comps, query_to_comp)
        e2 = _run_e2(
            virt_full,
            real_abs,
            test_ans_scores,
            removed_comps,
            query_to_comp,
            alpha=alpha,
            delta=delta,
        )
        e3 = _run_e3(
            virt_full,
            ans_full,
            answerable_qids,
            all_comp_ids,
            query_to_comp,
            n_seeds=n_seeds,
            cal_fraction=cal_fraction,
            alpha=alpha,
            delta=delta,
        )
        e4, _ = _run_e4(
            virt_full,
            test_ans_scores,
            query_to_comp,
            alpha=alpha,
            delta=delta,
        )

        # Label-noise sensitivity (excluding 213, 214, 224)
        virt_clean = {q: s for q, s in virt_full.items() if q not in label_noise_qids}
        real_clean = {q: s for q, s in real_abs.items() if q not in label_noise_qids}
        e2_clean = _run_e2(
            virt_clean,
            real_clean,
            test_ans_scores,
            removed_comps,
            query_to_comp,
            alpha=alpha,
            delta=delta,
        )
        e4_clean, _ = _run_e4(
            virt_clean,
            test_ans_scores,
            query_to_comp,
            alpha=alpha,
            delta=delta,
        )

        real_units = component_unit_scores(real_abs, query_to_comp)
        auroc_q = compute_auroc(list(test_ans_scores.values()), list(real_abs.values()))
        auroc_c = compute_auroc(list(test_ans_scores.values()), list(real_units.values()))

        report_variants[variant_name] = {
            "top_k": top_k,
            "score_mode": mode,
            "auroc_test_vs_real_queries": auroc_q,
            "auroc_test_vs_real_components": auroc_c,
            "E1_distribution": e1,
            "E2_external_validation": e2,
            "E3_main_protocol": e3,
            "E4_deployment": e4,
            "sensitivity_label_noise": {
                "excluded_qids": sorted(label_noise_qids),
                "E2_external_validation": e2_clean,
                "E4_deployment": e4_clean,
            },
        }
        frozen_thresholds[variant_name] = {
            "pac_ltt": float(e4["rules"]["pac_ltt"]["tau"]),
            "marginal": float(e4["rules"]["marginal"]["tau"]),
        }

    # Post-hoc diagnostic two-stage relevance + NLI gates (reusing committed Experiment C
    # rerank pair cache — zero extra inference).
    sf_rerank_key = PairCacheKey(
        model_name=settings.reranker_model,
        model_revision=settings.reranker_model_revision,
        device=settings.inference_device,
        dtype=RERANKER_DTYPE,
        max_length=RERANKER_MAX_LENGTH,
        corpus_sha256=corpus_sha,
    )
    sf_rerank_cache = load_pair_cache(pair_cache_path_for(cache_dir, sf_rerank_key), sf_rerank_key)
    posthoc_two_stage: dict[str, Any] = {}
    two_stage_modes: tuple[TwoStageMode, ...] = ("rr1_nli", "rr1_prod", "max_prod")
    if sf_rerank_cache:
        for ts_mode in two_stage_modes:
            ans_f: dict[str, float] = {}
            virt_f: dict[str, float] = {}
            real_a: dict[str, float] = {}
            for qid in all_qids:
                s_a, _, _ = aggregate_two_stage_gate(
                    lists_full[qid]["rrf_full"],
                    sf_rerank_cache[qid],
                    nli_cache[qid],
                    top_k=nli_candidates,
                    mode=ts_mode,
                )
                s_v, _, _ = aggregate_two_stage_gate(
                    lists_full[qid]["rrf_virtual"],
                    sf_rerank_cache[qid],
                    nli_cache[qid],
                    top_k=nli_candidates,
                    mode=ts_mode,
                )
                ans_f[qid] = s_a
                virt_f[qid] = s_v
            for qid in unans_qids:
                s_r, _, _ = aggregate_two_stage_gate(
                    lists_abs[qid]["rrf_full"],
                    sf_rerank_cache[qid],
                    nli_cache[qid],
                    top_k=nli_candidates,
                    mode=ts_mode,
                )
                real_a[qid] = s_r

            ts_test_ans = {qid: ans_f[qid] for qid in test_answerable_qids}
            e1_ts = _run_e1(virt_f, real_a, removed_comps, query_to_comp)
            e2_ts = _run_e2(
                virt_f, real_a, ts_test_ans, removed_comps, query_to_comp, alpha=alpha, delta=delta
            )
            e3_ts = _run_e3(
                virt_f,
                ans_f,
                answerable_qids,
                all_comp_ids,
                query_to_comp,
                n_seeds=n_seeds,
                cal_fraction=cal_fraction,
                alpha=alpha,
                delta=delta,
            )
            e4_ts, _ = _run_e4(virt_f, ts_test_ans, query_to_comp, alpha=alpha, delta=delta)
            r_units_ts = component_unit_scores(real_a, query_to_comp)
            posthoc_two_stage[ts_mode] = {
                "posthoc_diagnostic": True,
                "auroc_test_vs_real_queries": compute_auroc(
                    list(ts_test_ans.values()), list(real_a.values())
                ),
                "auroc_test_vs_real_components": compute_auroc(
                    list(ts_test_ans.values()), list(r_units_ts.values())
                ),
                "E1_distribution": e1_ts,
                "E2_external_validation": e2_ts,
                "E3_main_protocol": e3_ts,
                "E4_deployment": e4_ts,
            }
            frozen_thresholds[ts_mode] = {
                "pac_ltt": float(e4_ts["rules"]["pac_ltt"]["tau"]),
                "marginal": float(e4_ts["rules"]["marginal"]["tau"]),
            }

    # Include Experiment C dense & rerank frozen thresholds and summary for direct comparison
    exp_c_ref: dict[str, Any] = {}
    if exp_c_path.exists():
        exp_c = json.loads(exp_c_path.read_text(encoding="utf-8"))
        for gate_name in ("dense", "rerank"):
            e4_g = exp_c["results"][gate_name]["E4_deployment"]["rules"]
            e2_g = exp_c["results"][gate_name]["E2_external_validation"]["rules"]
            e3_g = exp_c["results"][gate_name]["E3_main_protocol"]["rules"]
            frozen_thresholds[gate_name] = {
                "pac_ltt": float(e4_g["pac_ltt"]["tau"]),
                "marginal": float(e4_g["marginal"]["tau"]),
            }
            qs = exp_c["query_scores"][gate_name]
            t_ans = [float(qs["answerable_full"][q]) for q in test_answerable_qids]
            r_abs = [float(v) for v in qs["real_abstention"].values()]
            exp_c_ref[gate_name] = {
                "auroc_test_vs_real_queries": compute_auroc(t_ans, r_abs),
                "E2_pac_real_far": e2_g["pac_ltt"]["eval"]["component_far"],
                "E3_pac_coverage_median": e3_g["pac_ltt"]["coverage"]["median"],
                "E4_pac_tau": e4_g["pac_ltt"]["tau"],
                "E4_pac_coverage": e4_g["pac_ltt"]["eval_on_all_virtual_units"]["coverage"],
                "E4_marginal_tau": e4_g["marginal"]["tau"],
                "E4_marginal_coverage": e4_g["marginal"]["eval_on_all_virtual_units"]["coverage"],
            }

    return (
        {
            "corpus_sha256": corpus_sha,
            "nli_cache_file": str(nli_cache_path),
            "n_components": len(all_comp_ids),
            "n_real_removed_components": len(removed_comps),
            "n_test_answerable": len(test_answerable_qids),
            "baselines_from_experiment_c": exp_c_ref,
            "variants": report_variants,
            "posthoc_two_stage_diagnostics": posthoc_two_stage,
        },
        frozen_thresholds,
    )


def _run_scifact_open_eval(
    *,
    settings: Settings,
    data_dir: Path,
    cache_dir: Path,
    scifact_open_index: str,
    frozen_thresholds: Mapping[str, Mapping[str, float]],
    nli_model: str,
    nli_revision: str,
    nli_candidates: int,
    n_seeds: int,
    cal_fraction: float,
    alpha: float,
    delta: float,
    chunk_size: int,
    verifier_box: dict[str, TransformersNliVerifier],
) -> dict[str, Any]:
    """Evaluate zero-shot BEIR->SciFact-Open transfer and in-domain calibration on SciFact-Open."""
    sfo_dir = data_dir / "scifact_open/data"
    claims = load_scifact_open_claims(
        sfo_dir / "claims.jsonl",
        sfo_dir / "claims_metadata.jsonl",
    )
    claim_by_id = {c.claim_id: c for c in claims}
    claim_texts = {c.claim_id: c.text for c in claims}
    all_cids = sorted(claim_by_id.keys())
    ans_claims = [c for c in claims if c.answerable]
    nei_claims = [c for c in claims if not c.answerable]

    # Identify exact text overlap with BEIR SciFact queries (sensitivity check)
    beir_queries_path = data_dir / "scifact/queries.jsonl"
    overlap_cids: list[str] = []
    if beir_queries_path.exists():
        beir_texts = {t.strip().lower() for t in load_queries(beir_queries_path).values()}
        overlap_cids = sorted(
            c.claim_id for c in claims if c.text.strip().lower() in beir_texts
        )

    claim_to_comp, comp_to_docs = build_scifact_open_components(claims)
    excluded_by_cid = {cid: comp_to_docs[claim_to_comp[cid]] for cid in all_cids}

    embedder = BgeEmbedder(
        model_name=settings.embedding_model,
        query_prefix=settings.bge_query_prefix,
        device=settings.inference_device,
        revision=settings.embedding_model_revision,
    )
    print(f"[scifact_open] embedding {len(all_cids)} claims on {embedder.device}...")
    vecs = embedder.embed_queries([claim_texts[c] for c in all_cids])
    vec_by_cid = dict(zip(all_cids, vecs, strict=True))

    with connect(settings.database_url) as conn:
        docs = fetch_all_documents(conn, scifact_open_index)
        if count_embedded_documents(conn, scifact_open_index) != len(docs):
            raise RuntimeError(
                f"Index {scifact_open_index!r} is missing embeddings "
                f"(run: python -m epoche.embeddings --index {scifact_open_index})"
            )
        corpus_sha = compute_corpus_sha256(docs)
        doc_texts = {
            d.doc_id: _format_candidate_text(
                ScoredDocument(doc_id=d.doc_id, score=0.0, title=d.title, text=d.text)
            )
            for d in docs
        }
        bm25 = Bm25Retriever(docs)

        print(f"[scifact_open] retrieving dense + BM25 + RRF lists over {len(docs)} abstracts...")
        dense_full: dict[str, list[ScoredDocument]] = {}
        dense_virt: dict[str, list[ScoredDocument]] = {}
        rrf_full: dict[str, list[ScoredDocument]] = {}
        rrf_virt: dict[str, list[ScoredDocument]] = {}
        for cid in all_cids:
            excl = excluded_by_cid[cid]
            fetch_k = settings.retrieval_candidates + len(excl)
            d_all = search_dense(
                conn, scifact_open_index, vec_by_cid[cid], top_k=fetch_k, exact=True
            )
            b_full = bm25.search(claim_texts[cid], top_k=settings.retrieval_candidates)
            d_f = d_all[: settings.retrieval_candidates]
            dense_full[cid] = d_f
            rrf_full[cid] = reciprocal_rank_fusion(
                [d_f, b_full], k=settings.rrf_k, top_k=settings.retrieval_candidates
            )
            if excl:
                b_all = bm25.search(claim_texts[cid], top_k=fetch_k)
                d_v = exclude_docs(d_all, excl, settings.retrieval_candidates)
                b_v = exclude_docs(b_all, excl, settings.retrieval_candidates)
                dense_virt[cid] = d_v
                rrf_virt[cid] = reciprocal_rank_fusion(
                    [d_v, b_v], k=settings.rrf_k, top_k=settings.retrieval_candidates
                )
            else:
                dense_virt[cid] = d_f
                rrf_virt[cid] = rrf_full[cid]

    # Retrieval metrics on the 206 answerable claims
    qrels_sfo = {
        c.claim_id: {did: 1 for did in c.evidence}
        for c in ans_claims
    }
    rrf_run = {cid: [d.doc_id for d in rrf_full[cid]] for cid in qrels_sfo}
    dense_run = {cid: [d.doc_id for d in dense_full[cid]] for cid in qrels_sfo}
    rrf_metrics = {
        "ndcg_at_10": ndcg_at_k(qrels_sfo, rrf_run, k=10),
        "mrr_at_10": mrr_at_k(qrels_sfo, rrf_run, k=10),
        "recall_at_5": recall_at_k(qrels_sfo, rrf_run, k=5),
        "recall_at_10": recall_at_k(qrels_sfo, rrf_run, k=10),
        "recall_at_20": recall_at_k(qrels_sfo, rrf_run, k=20),
        "recall_at_100": recall_at_k(qrels_sfo, rrf_run, k=100),
    }
    retrieval_metrics: dict[str, Any] = {
        "n_answerable_claims": len(qrels_sfo),
        "dense": {
            "ndcg_at_10": ndcg_at_k(qrels_sfo, dense_run, k=10),
            "mrr_at_10": mrr_at_k(qrels_sfo, dense_run, k=10),
            "recall_at_5": recall_at_k(qrels_sfo, dense_run, k=5),
            "recall_at_10": recall_at_k(qrels_sfo, dense_run, k=10),
            "recall_at_20": recall_at_k(qrels_sfo, dense_run, k=20),
            "recall_at_100": recall_at_k(qrels_sfo, dense_run, k=100),
        },
        "hybrid_rrf": rrf_metrics,
    }
    print(
        f"[scifact_open] RRF Recall@5={rrf_metrics['recall_at_5']:.3f} "
        f"Recall@10={rrf_metrics['recall_at_10']:.3f} "
        f"Recall@20={rrf_metrics['recall_at_20']:.3f} "
        f"nDCG@10={rrf_metrics['ndcg_at_10']:.3f}"
    )

    # 1. Reranker pair cache on SciFact-Open (RRF top-20 full + virtual)
    rerank_pairs: dict[str, set[str]] = {}
    for cid in all_cids:
        bag = rerank_pairs.setdefault(cid, set())
        for h in rrf_full[cid][: settings.rerank_candidates]:
            bag.add(h.doc_id)
        for h in rrf_virt[cid][: settings.rerank_candidates]:
            bag.add(h.doc_id)
    rerank_key = PairCacheKey(
        model_name=settings.reranker_model,
        model_revision=settings.reranker_model_revision,
        device=settings.inference_device,
        dtype=RERANKER_DTYPE,
        max_length=RERANKER_MAX_LENGTH,
        corpus_sha256=corpus_sha,
    )
    rerank_cache_path = pair_cache_path_for(cache_dir, rerank_key)
    rerank_cache = load_pair_cache(rerank_cache_path, rerank_key)
    rr_needed = sum(len(v) for v in rerank_pairs.values())
    rr_have = sum(
        1 for cid, dids in rerank_pairs.items() for d in dids if d in rerank_cache.get(cid, {})
    )
    print(
        f"[scifact_open] rerank pairs needed={rr_needed}, cached={rr_have}, "
        f"missing={rr_needed - rr_have}"
    )
    if rr_have < rr_needed:
        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
            device=settings.inference_device,
            revision=settings.reranker_model_revision,
            max_length=RERANKER_MAX_LENGTH,
        )

        def _rr_ckpt(done: int, total: int) -> None:
            save_pair_cache(rerank_cache_path, rerank_key, rerank_cache)
            print(f"[scifact_open] rerank scored {done}/{total} pairs")

        score_missing_pairs(
            reranker,
            rerank_pairs,
            rerank_cache,
            (claim_texts, doc_texts),
            chunk_size=chunk_size,
            on_chunk=_rr_ckpt,
        )
        save_pair_cache(rerank_cache_path, rerank_key, rerank_cache)

    # 2. NLI pair cache on SciFact-Open (RRF top-nli_candidates full + virtual)
    nli_pairs: dict[str, set[str]] = {}
    for cid in all_cids:
        bag = nli_pairs.setdefault(cid, set())
        for h in rrf_full[cid][:nli_candidates]:
            bag.add(h.doc_id)
        for h in rrf_virt[cid][:nli_candidates]:
            bag.add(h.doc_id)
    nli_key = PairCacheKey(
        model_name=nli_model,
        model_revision=nli_revision,
        device=settings.inference_device,
        dtype=NLI_DTYPE,
        max_length=NLI_MAX_LENGTH,
        corpus_sha256=corpus_sha,
    )
    nli_cache_path = nli_pair_cache_path_for(cache_dir, nli_key)
    nli_cache = load_nli_pair_cache(nli_cache_path, nli_key)
    nli_needed = sum(len(v) for v in nli_pairs.values())
    nli_have = sum(
        1 for cid, dids in nli_pairs.items() for d in dids if d in nli_cache.get(cid, {})
    )
    print(
        f"[scifact_open] NLI pairs needed={nli_needed}, cached={nli_have}, "
        f"missing={nli_needed - nli_have}"
    )
    if nli_have < nli_needed:
        if "verifier" not in verifier_box:
            verifier_box["verifier"] = TransformersNliVerifier(
                model_name=nli_model,
                device=settings.inference_device,
                revision=nli_revision,
                max_length=NLI_MAX_LENGTH,
            )

        def _nli_ckpt(done: int, total: int) -> None:
            save_nli_pair_cache(nli_cache_path, nli_key, nli_cache)
            print(f"[scifact_open] NLI scored {done}/{total} pairs")

        score_missing_nli_pairs(
            verifier_box["verifier"],
            nli_pairs,
            nli_cache,
            (claim_texts, doc_texts),
            chunk_size=chunk_size,
            on_chunk=_nli_ckpt,
        )
        save_nli_pair_cache(nli_cache_path, nli_key, nli_cache)

    # Assemble per-gate score maps, winning docs, candidate pools, and virtual LOCO scores
    gate_data: dict[str, dict[str, Any]] = {}

    # dense
    gate_data["dense"] = {
        "scores": {c: dense_full[c][0].score for c in all_cids},
        "virtual_scores": {c: dense_virt[c][0].score for c in all_cids},
        "winning_doc": {c: dense_full[c][0].doc_id for c in all_cids},
        "pool_ids": {c: [d.doc_id for d in rrf_full[c][:5]] for c in all_cids},
        "winning_nli": None,
    }

    # rerank
    rr_scores: dict[str, float] = {}
    rr_virt_scores: dict[str, float] = {}
    rr_win: dict[str, str | None] = {}
    rr_pool: dict[str, list[str]] = {}
    for cid in all_cids:
        pool_f = rrf_full[cid][: settings.rerank_candidates]
        best_doc = max(pool_f, key=lambda d: (rerank_cache[cid][d.doc_id], d.doc_id))
        rr_scores[cid] = rerank_cache[cid][best_doc.doc_id]
        rr_win[cid] = best_doc.doc_id
        rr_pool[cid] = [d.doc_id for d in pool_f]
        pool_v = rrf_virt[cid][: settings.rerank_candidates]
        rr_virt_scores[cid] = max(rerank_cache[cid][d.doc_id] for d in pool_v)
    gate_data["rerank"] = {
        "scores": rr_scores,
        "virtual_scores": rr_virt_scores,
        "winning_doc": rr_win,
        "pool_ids": rr_pool,
        "winning_nli": None,
    }

    # NLI variants
    nli_variants: tuple[tuple[str, int, ScoreMode], ...] = (
        ("nli_top10", nli_candidates, "answerability"),
        ("nli_top5", min(5, nli_candidates), "answerability"),
        ("nli_top10_max_decisive", nli_candidates, "max_decisive"),
    )
    for vname, top_k, mode in nli_variants:
        sc_f: dict[str, float] = {}
        sc_v: dict[str, float] = {}
        win_d: dict[str, str | None] = {}
        win_nli: dict[str, NliScore | None] = {}
        pool_ids: dict[str, list[str]] = {}
        for cid in all_cids:
            s, d_id, nli = aggregate_nli_gate(
                rrf_full[cid], nli_cache[cid], top_k=top_k, score_mode=mode
            )
            sv, _, _ = aggregate_nli_gate(
                rrf_virt[cid], nli_cache[cid], top_k=top_k, score_mode=mode
            )
            sc_f[cid] = s
            sc_v[cid] = sv
            win_d[cid] = d_id
            win_nli[cid] = nli
            pool_ids[cid] = [d.doc_id for d in rrf_full[cid][:top_k]]
        gate_data[vname] = {
            "scores": sc_f,
            "virtual_scores": sc_v,
            "winning_doc": win_d,
            "pool_ids": pool_ids,
            "winning_nli": win_nli,
        }

    # Post-hoc two-stage relevance + NLI diagnostic variants on SciFact-Open
    sfo_two_stage: tuple[TwoStageMode, ...] = ("rr1_nli", "rr1_prod", "max_prod")
    for ts_mode in sfo_two_stage:
        ts_f: dict[str, float] = {}
        ts_v: dict[str, float] = {}
        ts_win_d: dict[str, str | None] = {}
        ts_win_nli: dict[str, NliScore | None] = {}
        ts_pool: dict[str, list[str]] = {}
        for cid in all_cids:
            s, d_id, nli = aggregate_two_stage_gate(
                rrf_full[cid], rerank_cache[cid], nli_cache[cid], top_k=nli_candidates, mode=ts_mode
            )
            sv, _, _ = aggregate_two_stage_gate(
                rrf_virt[cid], rerank_cache[cid], nli_cache[cid], top_k=nli_candidates, mode=ts_mode
            )
            ts_f[cid] = s
            ts_v[cid] = sv
            ts_win_d[cid] = d_id
            ts_win_nli[cid] = nli
            ts_pool[cid] = [d.doc_id for d in rrf_full[cid][:nli_candidates]]
        gate_data[ts_mode] = {
            "scores": ts_f,
            "virtual_scores": ts_v,
            "winning_doc": ts_win_d,
            "pool_ids": ts_pool,
            "winning_nli": ts_win_nli,
        }

    # D1: Zero-shot transfer from BEIR SciFact frozen thresholds -> SciFact-Open
    d1_transfer: dict[str, Any] = {}
    d2_oracle: dict[str, Any] = {}
    d2_indomain: dict[str, Any] = {}

    all_sfo_comps = sorted(set(claim_to_comp.values()))
    ans_cids = [c.claim_id for c in ans_claims]
    nei_cluster_ids = {c.cluster_id for c in nei_claims}
    oracle_band_nei = oracle_far_quantile(len(nei_cluster_ids), true_far=alpha)

    for gname, gdata in gate_data.items():
        if gname in frozen_thresholds:
            d1_transfer[gname] = {}
            for rule_name, tau in frozen_thresholds[gname].items():
                d1_transfer[gname][rule_name] = evaluate_scifact_open_gate(
                    claims,
                    gdata["scores"],
                    gdata["winning_doc"],
                    gdata["pool_ids"],
                    threshold=tau,
                    winning_nli_by_id=gdata["winning_nli"],
                )
                if overlap_cids:
                    d1_transfer[gname][f"{rule_name}_dedup_no_overlap"] = (
                        evaluate_scifact_open_gate(
                            claims,
                            gdata["scores"],
                            gdata["winning_doc"],
                            gdata["pool_ids"],
                            threshold=tau,
                            winning_nli_by_id=gdata["winning_nli"],
                            exclude_claim_ids=overlap_cids,
                        )
                    )

        # D2a: Oracle <= 5% NEI cluster FAR ceiling on SciFact-Open
        d2_oracle[gname] = oracle_coverage_at_far_budget(
            claims,
            gdata["scores"],
            gdata["winning_doc"],
            gdata["pool_ids"],
            max_cluster_far=alpha,
            winning_nli_by_id=gdata["winning_nli"],
        )

        # D2b: In-domain 200-seed LOCO + natural NEI calibration on SciFact-Open
        partitions = repeated_component_partitions(
            all_sfo_comps,
            n_seeds=n_seeds,
            cal_fraction=cal_fraction,
            base_seed=0,
        )
        series: dict[str, dict[str, list[float]]] = {
            r: {"tau": [], "coverage": [], "component_far": []} for r in RULE_NAMES
        }
        for cal, ev in partitions:
            cal_q = {
                cid: gdata["virtual_scores"][cid]
                for cid in all_cids
                if claim_to_comp[cid] in cal
            }
            ev_unans = {
                cid: gdata["virtual_scores"][cid]
                for cid in all_cids
                if claim_to_comp[cid] in ev
            }
            ev_ans = {cid: gdata["scores"][cid] for cid in ans_cids if claim_to_comp[cid] in ev}
            rules = calibrate_rules(cal_q, claim_to_comp, alpha=alpha, delta=delta)
            for rname in RULE_NAMES:
                tau = rule_threshold(rules[rname])
                ev_m = evaluate_threshold(
                    tau,
                    unans_query_scores=ev_unans,
                    query_to_component=claim_to_comp,
                    answerable_scores=ev_ans,
                )
                series[rname]["tau"].append(tau)
                series[rname]["coverage"].append(ev_m["coverage"])
                series[rname]["component_far"].append(ev_m["component_far"])

        # Calibrate on answerable LOCO components only and evaluate on natural NEI clusters
        ans_only_comps = {claim_to_comp[c.claim_id] for c in ans_claims} - {
            claim_to_comp[c.claim_id] for c in nei_claims
        }
        loco_cal_q = {
            cid: gdata["virtual_scores"][cid]
            for cid in all_cids
            if claim_to_comp[cid] in ans_only_comps
        }
        loco_rules = calibrate_rules(loco_cal_q, claim_to_comp, alpha=alpha, delta=delta)
        loco_to_nei: dict[str, Any] = {}
        for rname in ("pac_ltt", "marginal"):
            r_obj = loco_rules[rname]
            tau_loco = rule_threshold(r_obj)
            ev_nei = evaluate_scifact_open_gate(
                claims,
                gdata["scores"],
                gdata["winning_doc"],
                gdata["pool_ids"],
                threshold=tau_loco,
                winning_nli_by_id=gdata["winning_nli"],
            )
            entry: dict[str, Any] = {"tau": tau_loco, "eval_on_natural_nei": ev_nei}
            if isinstance(r_obj, ConformalCalibrationResult):
                entry["calibration"] = r_obj.model_dump(mode="json")
            loco_to_nei[rname] = entry

        d2_indomain[gname] = {
            "n_total_components": len(all_sfo_comps),
            "n_ans_only_loco_components": len(ans_only_comps),
            "loco_cal_eval_on_natural_nei": loco_to_nei,
            "repeated_200_seeds": {
                rname: {
                    "tau": quantile_summary(series[rname]["tau"]),
                    "coverage": quantile_summary(series[rname]["coverage"]),
                    "component_far": quantile_summary(series[rname]["component_far"]),
                    "mean_component_far": (
                        sum(series[rname]["component_far"]) / len(series[rname]["component_far"])
                    ),
                }
                for rname in RULE_NAMES
            },
        }

    return {
        "index_name": scifact_open_index,
        "corpus_docs": len(docs),
        "corpus_sha256": corpus_sha,
        "counts": {
            "n_claims": len(claims),
            "n_answerable": len(ans_claims),
            "n_nei_queries": len(nei_claims),
            "n_nei_clusters": len(nei_cluster_ids),
            "n_total_components": len(all_sfo_comps),
            "beir_text_overlap_claim_ids": overlap_cids,
            "oracle_far_quantile_95_on_nei_clusters": oracle_band_nei,
        },
        "caches": {
            "rerank": str(rerank_cache_path),
            "nli": str(nli_cache_path),
        },
        "retrieval": retrieval_metrics,
        "D1_zero_shot_transfer_from_beir_scifact": d1_transfer,
        "D2_oracle_at_5pct_nei_cluster_far": d2_oracle,
        "D2_indomain_scifact_open_calibration": d2_indomain,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment D: NLI semantic verifier on BEIR SciFact (LOCO) & SciFact-Open."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/scifact_abstention"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/score_cache"))
    parser.add_argument("--exp-c", type=Path, default=Path("artifacts/experiment_c_loco.json"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/experiment_d_nli.json"))
    parser.add_argument("--scifact-open-index", type=str, default="scifact_open")
    parser.add_argument("--nli-model", type=str, default=DEFAULT_NLI_MODEL)
    parser.add_argument("--nli-revision", type=str, default=DEFAULT_NLI_REVISION)
    parser.add_argument("--nli-candidates", type=int, default=DEFAULT_NLI_CANDIDATES)
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument("--cal-fraction", type=float, default=2.0 / 3.0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--chunk-size", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    settings = Settings()
    verifier_box: dict[str, TransformersNliVerifier] = {}

    scifact_report, frozen_thresholds = _run_scifact_loco_nli(
        settings=settings,
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        cache_dir=args.cache_dir,
        exp_c_path=args.exp_c,
        nli_model=args.nli_model,
        nli_revision=args.nli_revision,
        nli_candidates=args.nli_candidates,
        n_seeds=args.n_seeds,
        cal_fraction=args.cal_fraction,
        alpha=args.alpha,
        delta=args.delta,
        chunk_size=args.chunk_size,
        verifier_box=verifier_box,
    )

    scifact_open_report = _run_scifact_open_eval(
        settings=settings,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        scifact_open_index=args.scifact_open_index,
        frozen_thresholds=frozen_thresholds,
        nli_model=args.nli_model,
        nli_revision=args.nli_revision,
        nli_candidates=args.nli_candidates,
        n_seeds=args.n_seeds,
        cal_fraction=args.cal_fraction,
        alpha=args.alpha,
        delta=args.delta,
        chunk_size=args.chunk_size,
        verifier_box=verifier_box,
    )

    payload: dict[str, Any] = {
        "experiment": "D_nli_semantic_verifier",
        "primary_preregistered_gate": {
            "name": "nli_top10",
            "model": args.nli_model,
            "revision": args.nli_revision,
            "device": settings.inference_device,
            "dtype": NLI_DTYPE,
            "max_length": NLI_MAX_LENGTH,
            "truncation": "only_first",
            "candidate_pool": f"rrf_top_{args.nli_candidates}",
            "score_formula": "max_d (1 - P(neutral | d, claim))",
            "calibration": "pac_ltt on 572 BEIR SciFact LOCO virtual components (alpha=delta=5%)",
        },
        "metadata": {
            "hardware": detect_hardware(settings.inference_device),
            "device": settings.inference_device,
            "alpha": args.alpha,
            "delta": args.delta,
            "n_seeds": args.n_seeds,
            "cal_fraction": round(args.cal_fraction, 4),
            "embedding_model": settings.embedding_model,
            "embedding_model_revision": settings.embedding_model_revision,
            "reranker_model": settings.reranker_model,
            "reranker_model_revision": settings.reranker_model_revision,
            "nli_model": args.nli_model,
            "nli_model_revision": args.nli_revision,
            "exact_dense_search": settings.exact_dense_search,
            "rrf_k": settings.rrf_k,
            "retrieval_candidates": settings.retrieval_candidates,
            "rerank_candidates": settings.rerank_candidates,
            "nli_candidates": args.nli_candidates,
        },
        "frozen_thresholds_from_beir_scifact": frozen_thresholds,
        "scifact_loco": scifact_report,
        "scifact_open": scifact_open_report,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n[experiment_d] wrote {args.out}")


if __name__ == "__main__":
    main()
