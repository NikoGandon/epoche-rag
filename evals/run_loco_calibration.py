"""Experiment C: calibration on leave-one-component-out (LOCO) virtual unanswerable units.

For EVERY connected component c of the bipartite query/document graph (572 of them),
the documents of c (``docs(c)``) are virtually excluded from the result lists served by
the ``scifact_full`` index, yielding 572 virtual "unanswerable" calibration units on the
really served index (instead of only the 172 truly removed ones). Validation then happens
on the 172 really removed components (``scifact_abstention`` index).

Two fixed-score gates (no learning):
- ``dense``: cosine of the exact dense top-1 (API profile ``fast``)
- ``rerank``: max ``BAAI/bge-reranker-base`` score over the RRF top-20 candidates
  (dense top-100 + BM25 top-100, RRF k=60) (API profile ``rerank``)

Analyses per gate:
- E1 distribution: KS distance / permutation p-value between virtual units restricted to
  the 400 non-removed components (N) and the 172 real units (R), plus quantiles.
- E2 external validation: calibrate the 3 rules on V restricted to N, apply tau to R.
- E3 main protocol: repeated random component partitions over all 572 components;
  calibrate on V(cal), evaluate on V(eval) + coverage on answerable queries of eval.
- E4 deployment: calibrate the 3 rules on all 572 virtual units, write CalibrationManifests.

A ``sensitivity_label_noise`` block recomputes E2/E3/E4 after removing the high-confidence
label-noise query ids (``evals/label_noise_audit.json``) from the unanswerable sets.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import psycopg

from epoche.calibration import CalibrationManifest, compute_corpus_sha256
from epoche.config import Settings
from epoche.db import (
    connect,
    count_embedded_documents,
    fetch_all_documents,
    load_corpus_jsonl,
    search_dense,
)
from epoche.embeddings import BgeEmbedder
from epoche.fusion import reciprocal_rank_fusion
from epoche.gate import ConformalCalibrationResult, oracle_far_quantile
from epoche.lexical import Bm25Retriever
from epoche.reranker import CrossEncoderReranker, _format_candidate_text
from epoche.schemas import GuaranteeType, QueryProfile, ScoredDocument
from evals.download_scifact import load_qrels, load_queries
from evals.loco import (
    RULE_NAMES,
    calibrate_rules,
    clopper_pearson_two_sided,
    component_unit_scores,
    evaluate_threshold,
    exclude_docs,
    ks_distance,
    ks_permutation_pvalue,
    linear_quantile,
    quantile_summary,
    repeated_component_partitions,
    rule_threshold,
    sanitize_for_json,
)
from evals.pair_cache import (
    PairCacheKey,
    load_pair_cache,
    pair_cache_path_for,
    save_pair_cache,
    score_missing_pairs,
)
from evals.run_retrieval import detect_hardware
from evals.split_unanswerable import (
    UnanswerableSplit,
    find_connected_components,
    map_queries_to_components,
    verify_zero_leakage,
)

GATE_NAMES: tuple[str, ...] = ("dense", "rerank")
PROFILE_BY_GATE: dict[str, QueryProfile] = {
    "dense": QueryProfile.FAST,
    "rerank": QueryProfile.RERANK,
}
# CrossEncoderReranker defaults: torch float32, max_length=512 (see its __init__).
RERANKER_DTYPE = "float32"
RERANKER_MAX_LENGTH = 512
E1_QUANTILES: tuple[float, ...] = (0.50, 0.90, 0.95, 0.98, 0.99)
KS_N_PERMUTATIONS = 10_000
KS_SEED = 0
PARTITION_BASE_SEED = 0

ScoreMap = dict[str, float]


def _top1_score(hits: Sequence[ScoredDocument]) -> float:
    """Top-1 score of a ranked list, ``-inf`` when empty."""
    return hits[0].score if hits else float("-inf")


def _retrieve_lists(
    conn: psycopg.Connection[Any],
    index_name: str,
    vec_by_qid: Mapping[str, Sequence[float]],
    qids: Sequence[str],
    queries: Mapping[str, str],
    bm25: Bm25Retriever,
    *,
    excluded_by_qid: Mapping[str, Collection[str]],
    retrieval_candidates: int,
    rrf_k: int,
    rerank_candidates: int,
) -> dict[str, dict[str, list[ScoredDocument]]]:
    """Retrieve dense + BM25 + RRF lists per query, with optional per-query doc exclusion.

    Fetches ``retrieval_candidates + len(excluded)`` hits so that after removing the
    excluded docs (the component's own documents) exactly ``retrieval_candidates``
    remain. Returns per qid: unfiltered ("full") and excluded ("virtual") dense/BM25
    lists of length ``retrieval_candidates``, plus RRF top-``rerank_candidates`` of each.
    """
    out: dict[str, dict[str, list[ScoredDocument]]] = {}
    for qid in qids:
        excluded = excluded_by_qid.get(qid, frozenset())
        fetch_k = retrieval_candidates + len(excluded)
        d_hits = search_dense(
            conn, index_name, vec_by_qid[qid], top_k=fetch_k, exact=True
        )
        # The unfiltered ("answerable") BM25 list needs its own call at exactly the
        # served top_k: bm25s orders equal scores depending on k, so truncating a
        # longer fetch does NOT reproduce the API list (measured: search(q, 100)
        # != search(q, 101)[:100] for some queries). The longer fetch is used only
        # to build the exclusion-filtered list. Dense can stay truncated: exact
        # search breaks ties on doc_id, so the top-retrieval_candidates prefix of a
        # longer fetch is identical to a dedicated call.
        b_full = bm25.search(queries[qid], top_k=retrieval_candidates)
        b_hits = bm25.search(queries[qid], top_k=fetch_k)
        d_full = d_hits[:retrieval_candidates]
        d_virt = exclude_docs(d_hits, excluded, retrieval_candidates)
        b_virt = exclude_docs(b_hits, excluded, retrieval_candidates)
        out[qid] = {
            "dense_full": d_full,
            "bm25_full": b_full,
            "dense_virtual": d_virt,
            "bm25_virtual": b_virt,
            "rrf_full": reciprocal_rank_fusion(
                [d_full, b_full], k=rrf_k, top_k=rerank_candidates
            ),
            "rrf_virtual": reciprocal_rank_fusion(
                [d_virt, b_virt], k=rrf_k, top_k=rerank_candidates
            ),
        }
    return out


def _run_e1(
    virtual_scores: Mapping[str, float],
    real_scores: Mapping[str, float],
    removed_comps: Collection[str],
    query_to_component: Mapping[str, str],
) -> dict[str, Any]:
    """E1: KS comparison of virtual units restricted to non-removed comps (N) vs real (R)."""
    v_units = component_unit_scores(virtual_scores, query_to_component)
    r_units = component_unit_scores(real_scores, query_to_component)
    removed = set(removed_comps)
    vn_values = [v_units[cid] for cid in sorted(v_units) if cid not in removed]
    r_values = [r_units[cid] for cid in sorted(r_units)]
    return {
        "ks_distance": ks_distance(vn_values, r_values),
        "ks_permutation_pvalue": ks_permutation_pvalue(
            vn_values, r_values, n_permutations=KS_N_PERMUTATIONS, seed=KS_SEED
        ),
        "n_virtual_nonremoved": len(vn_values),
        "n_real": len(r_values),
        "quantiles_virtual_nonremoved": {
            f"q{q:g}": linear_quantile(vn_values, q) for q in E1_QUANTILES
        },
        "quantiles_real": {f"q{q:g}": linear_quantile(r_values, q) for q in E1_QUANTILES},
    }


def _run_e2(
    virtual_scores: Mapping[str, float],
    real_scores: Mapping[str, float],
    test_answerable_scores: Mapping[str, float],
    removed_comps: Collection[str],
    query_to_component: Mapping[str, str],
    *,
    alpha: float,
    delta: float,
) -> dict[str, Any]:
    """E2: calibrate the 3 rules on V restricted to the non-removed comps (N), apply to R."""
    v_units = component_unit_scores(virtual_scores, query_to_component)
    removed = set(removed_comps)
    n_comps = {cid for cid in v_units if cid not in removed}
    cal_query_scores = {
        qid: s for qid, s in virtual_scores.items() if query_to_component[qid] in n_comps
    }
    rules = calibrate_rules(cal_query_scores, query_to_component, alpha=alpha, delta=delta)
    n_real_units = len(component_unit_scores(real_scores, query_to_component))
    result: dict[str, Any] = {
        "n_cal_components": len(n_comps),
        "n_real_units": n_real_units,
        "oracle_far_quantile_95": (
            oracle_far_quantile(n_real_units, true_far=alpha) if n_real_units else None
        ),
        "rules": {},
    }
    for rule_name in RULE_NAMES:
        rule_result = rules[rule_name]
        tau = rule_threshold(rule_result)
        ev = evaluate_threshold(
            tau,
            unans_query_scores=real_scores,
            query_to_component=query_to_component,
            answerable_scores=test_answerable_scores,
        )
        lo, hi = clopper_pearson_two_sided(ev["component_false"], ev["n_components"])
        entry: dict[str, Any] = {"tau": tau, "eval": ev, "component_far_ci95": [lo, hi]}
        if isinstance(rule_result, ConformalCalibrationResult):
            entry["calibration"] = rule_result.model_dump(mode="json")
        result["rules"][rule_name] = entry
    return result


def _run_e3(
    virtual_scores: Mapping[str, float],
    answerable_scores: Mapping[str, float],
    answerable_qids: Collection[str],
    all_component_ids: Collection[str],
    query_to_component: Mapping[str, str],
    *,
    n_seeds: int,
    cal_fraction: float,
    alpha: float,
    delta: float,
) -> dict[str, Any]:
    """E3: repeated component partitions; calibrate on V(cal), evaluate on V(eval).

    The oracle band is recomputed for EACH seed on the real number of evaluated
    units (``ev_metrics["n_components"]``): a component may have no scored query
    left (e.g. under label noise), so the evaluated unit count is not always the
    partition size. ``n_cal_components`` / ``n_eval_components`` are therefore
    ``quantile_summary`` of the per-seed unit counts, and ``oracle_far_quantile_95``
    is the (min, max) range of the per-seed oracles.
    """
    partitions = repeated_component_partitions(
        all_component_ids,
        n_seeds=n_seeds,
        cal_fraction=cal_fraction,
        base_seed=PARTITION_BASE_SEED,
    )
    series: dict[str, dict[str, list[float]]] = {
        rule: {"tau": [], "coverage": [], "component_far": [], "query_far": []}
        for rule in RULE_NAMES
    }
    above_oracle: dict[str, list[bool]] = {rule: [] for rule in RULE_NAMES}
    n_cal_per_seed: list[float] = []
    n_eval_per_seed: list[float] = []
    oracle_per_seed: list[float] = []
    answerable_set = set(answerable_qids)
    for cal, ev in partitions:
        cal_query_scores = {
            qid: s for qid, s in virtual_scores.items() if query_to_component[qid] in cal
        }
        n_cal_per_seed.append(
            float(len(component_unit_scores(cal_query_scores, query_to_component)))
        )
        rules = calibrate_rules(cal_query_scores, query_to_component, alpha=alpha, delta=delta)
        eval_unans = {
            qid: s for qid, s in virtual_scores.items() if query_to_component[qid] in ev
        }
        eval_answerable = {
            qid: s
            for qid, s in answerable_scores.items()
            if qid in answerable_set and query_to_component[qid] in ev
        }
        for rule_name in RULE_NAMES:
            tau = rule_threshold(rules[rule_name])
            ev_metrics = evaluate_threshold(
                tau,
                unans_query_scores=eval_unans,
                query_to_component=query_to_component,
                answerable_scores=eval_answerable,
            )
            n_components = ev_metrics["n_components"]
            oracle_s = (
                oracle_far_quantile(n_components, true_far=alpha) if n_components > 0 else None
            )
            if rule_name == RULE_NAMES[0]:
                # All rules share the same eval units within a seed: record once.
                n_eval_per_seed.append(float(n_components))
                if oracle_s is not None:
                    oracle_per_seed.append(oracle_s)
            above_oracle[rule_name].append(
                oracle_s is not None and ev_metrics["component_far"] > oracle_s
            )
            bucket = series[rule_name]
            bucket["tau"].append(tau)
            bucket["coverage"].append(ev_metrics["coverage"])
            bucket["component_far"].append(ev_metrics["component_far"])
            bucket["query_far"].append(ev_metrics["query_far"])

    rules_out: dict[str, Any] = {}
    for rule_name in RULE_NAMES:
        bucket = series[rule_name]
        far_values = bucket["component_far"]
        n = len(far_values)
        above = above_oracle[rule_name]
        rules_out[rule_name] = {
            "tau": quantile_summary(bucket["tau"]) if bucket["tau"] else None,
            "coverage": quantile_summary(bucket["coverage"]) if bucket["coverage"] else None,
            "component_far": quantile_summary(far_values) if far_values else None,
            "query_far": quantile_summary(bucket["query_far"]) if bucket["query_far"] else None,
            "mean_component_far": (sum(far_values) / n) if n else 0.0,
            "fraction_seeds_component_far_above_oracle": (sum(above) / n) if n else 0.0,
        }
    return {
        "n_seeds": n_seeds,
        "cal_fraction": cal_fraction,
        "n_cal_components": quantile_summary(n_cal_per_seed) if n_cal_per_seed else None,
        "n_eval_components": quantile_summary(n_eval_per_seed) if n_eval_per_seed else None,
        "oracle_far_quantile_95": (
            {"min": min(oracle_per_seed), "max": max(oracle_per_seed)}
            if oracle_per_seed
            else None
        ),
        "rules": rules_out,
    }


def _run_e4(
    virtual_scores: Mapping[str, float],
    test_answerable_scores: Mapping[str, float],
    query_to_component: Mapping[str, str],
    *,
    alpha: float,
    delta: float,
) -> tuple[dict[str, Any], dict[str, ConformalCalibrationResult | float]]:
    """E4: calibrate the 3 rules on ALL virtual units; coverage on the test answerable."""
    rules = calibrate_rules(virtual_scores, query_to_component, alpha=alpha, delta=delta)
    n_units = len(component_unit_scores(virtual_scores, query_to_component))
    rules_out: dict[str, Any] = {}
    for rule_name in RULE_NAMES:
        rule_result = rules[rule_name]
        tau = rule_threshold(rule_result)
        ev = evaluate_threshold(
            tau,
            unans_query_scores=virtual_scores,
            query_to_component=query_to_component,
            answerable_scores=test_answerable_scores,
        )
        entry: dict[str, Any] = {"tau": tau, "eval_on_all_virtual_units": ev}
        if isinstance(rule_result, ConformalCalibrationResult):
            entry["calibration"] = rule_result.model_dump(mode="json")
        rules_out[rule_name] = entry
    return {"n_units": n_units, "rules": rules_out}, rules


def _write_manifests(
    calibration_dir: Path,
    gate: str,
    rules: Mapping[str, ConformalCalibrationResult | float],
    *,
    settings: Settings,
    device: str,
    alpha: float,
    delta: float,
    corpus_sha256: str,
) -> dict[str, str]:
    """Write one CalibrationManifest per (gate, rule) for ``pac_ltt`` and ``marginal``.

    A manifest is NEVER written for a non-certified rule, nor with a non-finite
    threshold (split conformal may be non-certifiable, i.e. ``math.inf``): an
    explicit error is raised instead.
    """
    profile = PROFILE_BY_GATE[gate]
    if gate == "dense":
        gate_name = "dense_cosine_top1"
    else:
        gate_name = (
            settings.reranker_model.split("/")[-1].replace("-", "_").lower() + "_top1"
        )
    paths: dict[str, str] = {}
    for rule_name in ("pac_ltt", "marginal"):
        rule_result = rules[rule_name]
        if not isinstance(rule_result, ConformalCalibrationResult):
            raise RuntimeError(f"rule {rule_name!r} did not produce a conformal result")
        if not rule_result.certified:
            raise RuntimeError(
                f"refusing to write manifest for gate={gate!r} rule={rule_name!r}: "
                f"calibration result is not certified (threshold={rule_result.threshold})"
            )
        tau = rule_result.threshold
        if not math.isfinite(tau):
            raise RuntimeError(
                f"refusing to write manifest for gate={gate!r} rule={rule_name!r}: "
                f"non-finite threshold {tau}"
            )
        manifest = CalibrationManifest(
            profile=profile,
            gate=gate_name,
            threshold=tau,
            guarantee=(
                GuaranteeType.PAC_LTT if rule_name == "pac_ltt" else GuaranteeType.MARGINAL
            ),
            alpha=alpha,
            delta=delta if rule_name == "pac_ltt" else None,
            calibration_unit=rule_result.calibration_unit,
            n_units=rule_result.n_calibration,
            false_answers=rule_result.false_answers,
            protocol="loco_virtual_v1",
            index_name=settings.default_index_name,
            corpus_sha256=corpus_sha256,
            embedding_model=settings.embedding_model,
            embedding_model_revision=settings.embedding_model_revision,
            reranker_model=settings.reranker_model if gate == "rerank" else None,
            reranker_model_revision=(
                settings.reranker_model_revision if gate == "rerank" else None
            ),
            inference_device=device,
            exact_dense_search=settings.exact_dense_search,
            rrf_k=settings.rrf_k,
            retrieval_candidates=settings.retrieval_candidates,
            rerank_candidates=settings.rerank_candidates,
        )
        path = calibration_dir / f"{profile.value}.{rule_name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        paths[rule_name] = str(path)
    return paths


def _load_label_noise_qids(path: Path | None) -> set[str]:
    """Read ``high_confidence_label_noise`` query ids from the audit JSON (``None`` = off)."""
    if path is None:
        return set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(qid) for qid in raw["high_confidence_label_noise"]}


def run_loco_calibration(
    *,
    data_dir: Path,
    output_path: Path,
    cache_dir: Path,
    calibration_dir: Path,
    gates: Sequence[str],
    n_seeds: int,
    cal_fraction: float,
    alpha: float,
    delta: float,
    device: str,
    label_noise_file: Path | None,
) -> dict[str, Any]:
    """Execute Experiment C end-to-end (requires Postgres + embedding/reranker models)."""
    settings = Settings()
    if not settings.exact_dense_search:
        # Retrieval here is ALWAYS exact (search_dense(..., exact=True)); the manifests
        # record settings.exact_dense_search, so running with False would make them lie.
        raise RuntimeError(
            "Experiment C requires exact dense search: retrieval is always performed "
            f"with exact=True but settings.exact_dense_search={settings.exact_dense_search}"
        )
    scifact_dir = data_dir / "scifact"
    queries = load_queries(scifact_dir / "queries.jsonl")
    train_qrels = load_qrels(scifact_dir / "qrels" / "train.tsv")
    test_qrels = load_qrels(scifact_dir / "qrels" / "test.tsv")
    split = UnanswerableSplit.model_validate_json(
        (data_dir / "scifact_abstention" / "split.json").read_text(encoding="utf-8")
    )
    verify_zero_leakage(split, train_qrels, test_qrels)

    components = find_connected_components(train_qrels, test_qrels)
    train_map, test_map = map_queries_to_components(train_qrels, test_qrels)
    query_to_component: dict[str, str] = {**train_map, **test_map}
    comp_docs: dict[str, frozenset[str]] = {}
    removed_comps: set[str] = set()
    unans_qids = set(split.train_unanswerable_qids) | set(split.test_unanswerable_qids)
    for idx, comp in enumerate(components):
        cid = f"comp_{idx:04d}"
        comp_docs[cid] = frozenset(comp.doc_ids)
        comp_qids = set(comp.train_qids) | set(comp.test_qids)
        if comp_qids and comp_qids.issubset(unans_qids):
            removed_comps.add(cid)
    if len(components) != 572:
        raise AssertionError(f"expected 572 connected components, got {len(components)}")
    if len(removed_comps) != 172:
        raise AssertionError(f"expected 172 removed components, got {len(removed_comps)}")
    if len(query_to_component) != 1109:
        raise AssertionError(f"expected 1109 queries, got {len(query_to_component)}")

    all_qids = sorted(query_to_component)
    answerable_qids = sorted(q for q in all_qids if q not in unans_qids)
    test_answerable_qids = sorted(split.test_answerable_qids)
    all_comp_ids = sorted(comp_docs)

    noise_qids = _load_label_noise_qids(label_noise_file)
    stray_noise_qids = sorted(noise_qids - unans_qids)
    if stray_noise_qids:
        raise ValueError(
            "label-noise qids must be unanswerable qids; unexpected ids: "
            f"{stray_noise_qids}"
        )

    embedder = BgeEmbedder(
        settings.embedding_model,
        query_prefix=settings.bge_query_prefix,
        device=device,
        revision=settings.embedding_model_revision,
    )
    hardware = detect_hardware(embedder.device)

    with connect(settings.database_url) as conn:
        docs_full = fetch_all_documents(conn, settings.default_index_name)
        if count_embedded_documents(conn, settings.default_index_name) != len(docs_full):
            raise RuntimeError(
                f"Index {settings.default_index_name!r} is not fully embedded."
            )
        docs_abstention = fetch_all_documents(conn, settings.abstention_index_name)
        if count_embedded_documents(conn, settings.abstention_index_name) != len(
            docs_abstention
        ):
            raise RuntimeError(
                f"Index {settings.abstention_index_name!r} is not fully embedded."
            )
        bm25_full = Bm25Retriever(docs_full)
        bm25_abstention = Bm25Retriever(docs_abstention)

        vec_by_qid = dict(
            zip(
                all_qids,
                embedder.embed_queries([queries[q] for q in all_qids]),
                strict=True,
            )
        )

        print(f"[loco] retrieving on {settings.default_index_name} ({len(all_qids)} queries)")
        full_lists = _retrieve_lists(
            conn,
            settings.default_index_name,
            vec_by_qid,
            all_qids,
            queries,
            bm25_full,
            excluded_by_qid={q: comp_docs[query_to_component[q]] for q in all_qids},
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
        )
        real_qids = sorted(unans_qids)
        print(
            f"[loco] retrieving on {settings.abstention_index_name} ({len(real_qids)} queries)"
        )
        real_lists = _retrieve_lists(
            conn,
            settings.abstention_index_name,
            vec_by_qid,
            real_qids,
            queries,
            bm25_abstention,
            excluded_by_qid={},
            retrieval_candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
            rerank_candidates=settings.rerank_candidates,
        )

    corpus_sha256 = compute_corpus_sha256(docs_full)
    corpus_sha256_file = compute_corpus_sha256(
        load_corpus_jsonl(scifact_dir / "corpus.jsonl")
    )
    # The pair-score cache key is tied to the corpus.jsonl hash, but the scored texts
    # come from docs_full (DB) and the scifact_abstention candidates are scored with
    # scifact_full texts: the two hashes must agree, and every abstention doc must be
    # present in scifact_full with identical (title, text).
    if corpus_sha256 != corpus_sha256_file:
        raise RuntimeError(
            f"corpus hash mismatch: {settings.default_index_name!r} documents (DB) hash "
            f"to {corpus_sha256} but data/scifact/corpus.jsonl hashes to "
            f"{corpus_sha256_file}; refusing to score with mismatched texts"
        )
    full_title_text = {doc.doc_id: (doc.title, doc.text) for doc in docs_full}
    abstention_mismatches = sorted(
        doc.doc_id
        for doc in docs_abstention
        if full_title_text.get(doc.doc_id) != (doc.title, doc.text)
    )
    if abstention_mismatches:
        raise RuntimeError(
            f"{len(abstention_mismatches)} documents of "
            f"{settings.abstention_index_name!r} are missing from "
            f"{settings.default_index_name!r} or differ in (title, text); first "
            f"offending doc_ids: {abstention_mismatches[:10]}"
        )

    # --- Fixed-score gates ---
    dense_answerable: ScoreMap = {q: _top1_score(full_lists[q]["dense_full"]) for q in all_qids}
    dense_virtual: ScoreMap = {
        q: _top1_score(full_lists[q]["dense_virtual"]) for q in all_qids
    }
    dense_real: ScoreMap = {q: _top1_score(real_lists[q]["dense_full"]) for q in real_qids}

    gate_scores: dict[str, dict[str, ScoreMap]] = {
        "dense": {
            "answerable_full": dense_answerable,
            "virtual_full": dense_virtual,
            "real_abstention": dense_real,
        }
    }

    if "rerank" in gates:
        doc_texts = {
            doc.doc_id: _format_candidate_text(
                ScoredDocument(doc_id=doc.doc_id, score=0.0, title=doc.title, text=doc.text)
            )
            for doc in docs_full
        }
        pairs_needed: dict[str, set[str]] = {}
        for qid in all_qids:
            needed = {d.doc_id for d in full_lists[qid]["rrf_full"]}
            needed.update(d.doc_id for d in full_lists[qid]["rrf_virtual"])
            if qid in real_lists:
                needed.update(d.doc_id for d in real_lists[qid]["rrf_full"])
            pairs_needed[qid] = needed

        pair_key = PairCacheKey(
            model_name=settings.reranker_model,
            model_revision=settings.reranker_model_revision,
            device=embedder.device,
            dtype=RERANKER_DTYPE,
            max_length=RERANKER_MAX_LENGTH,
            corpus_sha256=corpus_sha256_file,
        )
        pair_path = pair_cache_path_for(cache_dir, pair_key)
        pair_cache = load_pair_cache(pair_path, pair_key)
        n_missing = sum(
            1
            for qid, doc_ids in pairs_needed.items()
            for doc_id in doc_ids
            if doc_id not in pair_cache.get(qid, {})
        )
        print(f"[loco] rerank pair cache: {pair_path.name}, {n_missing} missing pairs")
        if n_missing:
            reranker = CrossEncoderReranker(
                model_name=settings.reranker_model,
                device=device,
                revision=settings.reranker_model_revision,
            )

            def _on_chunk(done: int, total: int) -> None:
                # Persist after each chunk: an interruption loses at most one chunk
                # (~minutes of reranker compute) instead of the whole run.
                save_pair_cache(pair_path, pair_key, pair_cache)
                print(f"[loco] rerank pairs: {done}/{total} scored (cache saved)")

            computed = score_missing_pairs(
                reranker,
                pairs_needed,
                pair_cache,
                (queries, doc_texts),
                on_chunk=_on_chunk,
            )
            print(f"[loco] scored {computed} new pairs with {settings.reranker_model}")
            save_pair_cache(pair_path, pair_key, pair_cache)

        def _rerank_max(qid: str, candidates: Sequence[ScoredDocument]) -> float:
            return max(
                (pair_cache[qid][d.doc_id] for d in candidates),
                default=float("-inf"),
            )

        rerank_answerable = {q: _rerank_max(q, full_lists[q]["rrf_full"]) for q in all_qids}
        rerank_virtual = {q: _rerank_max(q, full_lists[q]["rrf_virtual"]) for q in all_qids}
        rerank_real = {q: _rerank_max(q, real_lists[q]["rrf_full"]) for q in real_qids}
        gate_scores["rerank"] = {
            "answerable_full": rerank_answerable,
            "virtual_full": rerank_virtual,
            "real_abstention": rerank_real,
        }

    active_gates = [g for g in GATE_NAMES if g in set(gates)]

    # --- Analyses per gate ---
    results: dict[str, Any] = {}
    manifests: dict[str, dict[str, str]] = {}
    for gate in active_gates:
        scores = gate_scores[gate]
        virtual = scores["virtual_full"]
        real = scores["real_abstention"]
        answerable_full = scores["answerable_full"]
        test_answerable_scores = {q: answerable_full[q] for q in test_answerable_qids}

        gate_result: dict[str, Any] = {
            "E1_distribution": _run_e1(virtual, real, removed_comps, query_to_component),
            "E2_external_validation": _run_e2(
                virtual,
                real,
                test_answerable_scores,
                removed_comps,
                query_to_component,
                alpha=alpha,
                delta=delta,
            ),
            "E3_main_protocol": _run_e3(
                virtual,
                answerable_full,
                answerable_qids,
                all_comp_ids,
                query_to_component,
                n_seeds=n_seeds,
                cal_fraction=cal_fraction,
                alpha=alpha,
                delta=delta,
            ),
        }
        e4_result, e4_rules = _run_e4(
            virtual, test_answerable_scores, query_to_component, alpha=alpha, delta=delta
        )
        gate_result["E4_deployment"] = e4_result
        manifests[gate] = _write_manifests(
            calibration_dir,
            gate,
            e4_rules,
            settings=settings,
            device=embedder.device,
            alpha=alpha,
            delta=delta,
            corpus_sha256=corpus_sha256,
        )

        if noise_qids:
            virtual_sens = {q: s for q, s in virtual.items() if q not in noise_qids}
            real_sens = {q: s for q, s in real.items() if q not in noise_qids}
            gate_result["sensitivity_label_noise"] = {
                "excluded_qids": sorted(noise_qids),
                "E2_external_validation": _run_e2(
                    virtual_sens,
                    real_sens,
                    test_answerable_scores,
                    removed_comps,
                    query_to_component,
                    alpha=alpha,
                    delta=delta,
                ),
                "E3_main_protocol": _run_e3(
                    virtual_sens,
                    answerable_full,
                    answerable_qids,
                    all_comp_ids,
                    query_to_component,
                    n_seeds=n_seeds,
                    cal_fraction=cal_fraction,
                    alpha=alpha,
                    delta=delta,
                ),
                "E4_deployment": _run_e4(
                    virtual_sens,
                    test_answerable_scores,
                    query_to_component,
                    alpha=alpha,
                    delta=delta,
                )[0],
            }
        results[gate] = gate_result

    payload: dict[str, Any] = {
        "experiment": "C_loco_virtual_calibration",
        "dataset": "BEIR SciFact",
        "protocol": "loco_virtual_v1",
        "metadata": {
            "hardware": hardware,
            "device": embedder.device,
            "gates": active_gates,
            "n_seeds": n_seeds,
            "cal_fraction": cal_fraction,
            "alpha": alpha,
            "delta": delta,
            "ks_n_permutations": KS_N_PERMUTATIONS,
            "ks_seed": KS_SEED,
            "partition_base_seed": PARTITION_BASE_SEED,
            "settings": {
                "database_index_full": settings.default_index_name,
                "database_index_abstention": settings.abstention_index_name,
                "embedding_model": settings.embedding_model,
                "embedding_model_revision": settings.embedding_model_revision,
                "reranker_model": settings.reranker_model,
                "reranker_model_revision": settings.reranker_model_revision,
                "bge_query_prefix": settings.bge_query_prefix,
                "inference_device": settings.inference_device,
                "exact_dense_search": settings.exact_dense_search,
                "rrf_k": settings.rrf_k,
                "retrieval_candidates": settings.retrieval_candidates,
                "rerank_candidates": settings.rerank_candidates,
            },
            "label_noise": {
                "file": str(label_noise_file) if label_noise_file is not None else None,
                "n_excluded_qids": len(noise_qids),
                "excluded_qids": sorted(noise_qids),
            },
        },
        "counts": {
            "n_components": len(components),
            "n_removed_components": len(removed_comps),
            "n_non_removed_components": len(all_comp_ids) - len(removed_comps),
            "n_queries": len(all_qids),
            "n_unanswerable_queries": len(unans_qids),
            "n_answerable_queries": len(answerable_qids),
            "n_train_answerable": len(split.train_answerable_qids),
            "n_test_answerable": len(test_answerable_qids),
            "index_full_docs": len(docs_full),
            "index_abstention_docs": len(docs_abstention),
            "corpus_sha256": corpus_sha256,
        },
        "results": results,
        "manifests": manifests,
        "query_scores": {
            gate: {
                kind: {qid: round(score, 6) for qid, score in score_map.items()}
                for kind, score_map in gate_scores[gate].items()
            }
            for gate in active_gates
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = sanitize_for_json(payload)
    output_path.write_text(
        json.dumps(sanitized, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    """Print a human-readable summary of Experiment C."""
    meta = payload["metadata"]
    counts = payload["counts"]
    print("\n=== Experiment C — LOCO virtual unanswerable calibration ===")
    print(
        f"device={meta['device']} | components={counts['n_components']} "
        f"(removed={counts['n_removed_components']}, non-removed="
        f"{counts['n_non_removed_components']}) | queries={counts['n_queries']} "
        f"(unanswerable={counts['n_unanswerable_queries']})"
    )
    print(
        f"n_seeds={meta['n_seeds']} cal_fraction={meta['cal_fraction']} "
        f"alpha={meta['alpha']} delta={meta['delta']}"
    )
    for gate, gate_result in payload["results"].items():
        print(f"\n--- gate: {gate} ---")
        e1 = gate_result["E1_distribution"]
        print(
            f"  E1 KS(V|N, R): D={e1['ks_distance']:.4f} "
            f"p={e1['ks_permutation_pvalue']:.4f} "
            f"(N={e1['n_virtual_nonremoved']}, R={e1['n_real']})"
        )
        e2 = gate_result["E2_external_validation"]
        for rule_name, entry in e2["rules"].items():
            ev = entry["eval"]
            lo, hi = entry["component_far_ci95"]
            tau = entry["tau"]
            tau_str = "inf" if not math.isfinite(tau) else f"{tau:.6f}"
            print(
                f"  E2[{rule_name}] tau={tau_str} component_far={ev['component_far']:.4f} "
                f"CI95=[{lo:.4f}, {hi:.4f}] query_far={ev['query_far']:.4f} "
                f"coverage(test)={ev['coverage']:.4f} "
                f"(oracle95={e2['oracle_far_quantile_95']:.4f})"
            )
        e3 = gate_result["E3_main_protocol"]
        oracle = e3["oracle_far_quantile_95"]
        oracle_str = f"[{oracle['min']:.4f}, {oracle['max']:.4f}]" if oracle else "n/a"
        n_eval = e3["n_eval_components"]
        n_eval_str = (
            f"median={n_eval['median']:.0f} min={n_eval['min']:.0f} max={n_eval['max']:.0f}"
            if n_eval
            else "n/a"
        )
        for rule_name, entry in e3["rules"].items():
            print(
                f"  E3[{rule_name}] mean_component_far={entry['mean_component_far']:.4f} "
                f"frac_above_oracle={entry['fraction_seeds_component_far_above_oracle']:.3f} "
                f"(oracle95={oracle_str}, n_eval: {n_eval_str})"
            )
        e4 = gate_result["E4_deployment"]
        for rule_name, entry in e4["rules"].items():
            tau = entry["tau"]
            tau_str = "inf" if not math.isfinite(tau) else f"{tau:.6f}"
            ev = entry["eval_on_all_virtual_units"]
            print(
                f"  E4[{rule_name}] tau={tau_str} coverage(test)={ev['coverage']:.4f} "
                f"component_far(virtual, in-sample)={ev['component_far']:.4f}"
            )
        for rule_name, path in payload["manifests"].get(gate, {}).items():
            print(f"  manifest {gate}.{rule_name}: {path}")


def _parse_args() -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Run Experiment C: LOCO calibration on virtual unanswerable components."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/experiment_c_loco.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/score_cache"))
    parser.add_argument("--calibration-dir", type=Path, default=Path("calibration"))
    parser.add_argument("--gates", nargs="+", choices=GATE_NAMES, default=list(GATE_NAMES))
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument("--cal-fraction", type=float, default=0.6667)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--device", type=str, default=settings.inference_device)
    parser.add_argument(
        "--label-noise-file",
        type=str,
        default="evals/label_noise_audit.json",
        help="Label-noise audit JSON, or 'none' to disable the sensitivity block.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    label_noise_file: Path | None = (
        None if args.label_noise_file.lower() == "none" else Path(args.label_noise_file)
    )
    payload = run_loco_calibration(
        data_dir=args.data_dir,
        output_path=args.output,
        cache_dir=args.cache_dir,
        calibration_dir=args.calibration_dir,
        gates=args.gates,
        n_seeds=args.n_seeds,
        cal_fraction=args.cal_fraction,
        alpha=args.alpha,
        delta=args.delta,
        device=args.device,
        label_noise_file=label_noise_file,
    )
    _print_summary(payload)
    print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
