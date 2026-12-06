"""Experiment E: confirmatory rerank -> NLI gate test on CLIMATE-FEVER.

Executes the pre-registered experiment of ``docs/preregistration_experiment_e.md``: retrieve
over the ``climate_fever`` pgvector index (exact dense top-100 + BM25 top-100, RRF k=60),
score rerank and NLI pairs through the on-disk pair caches, compute the four gates
(``dense``, ``rerank``, ``rr1_prod``, ``rr1_nli``), evaluate them at the thresholds frozen on
BEIR SciFact (Experiment D), run the paired bootstrap and the pre-registered verdict, and
write ``artifacts/experiment_e_climate_fever.json``.

No threshold is ever derived from CLIMATE-FEVER data. All pure logic (gate aggregation,
cache bookkeeping, statistics, verdict) is importable and unit-tested offline with injected
fake models; only ``main()`` touches the database and the models.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from epoche.calibration import compute_corpus_sha256
from epoche.config import Settings
from epoche.db import connect, count_embedded_documents, fetch_all_documents, search_dense
from epoche.embeddings import BgeEmbedder
from epoche.fusion import reciprocal_rank_fusion
from epoche.lexical import Bm25Retriever
from epoche.nli import (
    DEFAULT_NLI_MODEL,
    DEFAULT_NLI_REVISION,
    NliScore,
    NliVerifier,
    TransformersNliVerifier,
)
from epoche.reranker import CrossEncoderReranker, _format_candidate_text
from epoche.schemas import ScoredDocument
from evals.download_climate_fever import (
    CLIMATE_FEVER_COMMIT,
    CLIMATE_FEVER_SHA256,
    CLIMATE_FEVER_URL,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_COUNTS,
    ClimateFeverClaim,
    UnitScheme,
    _observed_counts,
    load_climate_fever_claims,
    to_gate_claims,
    verify_sha256,
)
from evals.download_scifact_open import SciFactOpenClaim
from evals.experiment_e_stats import (
    GateDecisionInputs,
    binomial_upper_tail,
    cp_verified_max_false,
    min_detectable_far,
    paired_bootstrap_auroc_differences,
    preregistered_verdict,
    verify_frozen_thresholds,
)
from evals.loco import sanitize_for_json
from evals.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from evals.nli_pair_cache import (
    NliTriplet,
    load_nli_pair_cache,
    nli_pair_cache_path_for,
    save_nli_pair_cache,
    score_missing_nli_pairs,
)
from evals.pair_cache import (
    PairCacheKey,
    load_pair_cache,
    pair_cache_path_for,
    save_pair_cache,
    score_missing_pairs,
)
from evals.run_loco_calibration import RERANKER_DTYPE, RERANKER_MAX_LENGTH
from evals.run_nli_experiment import (
    NLI_DTYPE,
    NLI_MAX_LENGTH,
    aggregate_two_stage_gate,
    evaluate_scifact_open_gate,
    oracle_coverage_at_far_budget,
)
from evals.run_retrieval import detect_hardware
from evals.score_cache import BatchPairScorer

PREREG_PATH = Path("docs/preregistration_experiment_e.md")
DEFAULT_INDEX = "climate_fever"
RRF_POOL_FOR_TWO_STAGE = 10  # RRF top-10 for rr1_* (top_k passed to aggregate_two_stage_gate)
DENSE_POOL_FOR_GROUNDING = 5  # pool_ids for the dense gate (as in Experiment D)
PRIMARY_GATES: tuple[str, ...] = ("rr1_prod", "rr1_nli")
ALL_GATES: tuple[str, ...] = ("dense", "rerank", "rr1_prod", "rr1_nli")
FROZEN_THRESHOLDS: dict[str, dict[str, float]] = {
    "rr1_prod": {"pac_ltt": 0.9443267480671406, "marginal": 0.8959316204361917},
    "rr1_nli": {"pac_ltt": 0.997333, "marginal": 0.9954700000000001},
    "rerank": {"pac_ltt": 0.9908207058906555, "marginal": 0.9794397950172425},
    "dense": {"pac_ltt": 0.8526199968230738, "marginal": 0.8483973326209449},
}
N_BOOT = 10_000
BOOT_SEED = 0
S2_CONFIDENCE = 0.975
SECONDARY_CONFIDENCE = 0.95
COVERAGE_FLOOR = 0.10
NONINFERIORITY_MARGIN = 0.05
ALPHA = 0.05
DELTA = 0.05
BOOTSTRAP_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("rr1_prod", "rerank"),
    ("rr1_nli", "rerank"),
    ("rr1_prod", "dense"),
    ("rr1_nli", "dense"),
)

_UNIT_SCHEMES: tuple[UnitScheme, ...] = ("component", "nei_component", "claim")
_SENSITIVITY_SCHEMES: tuple[UnitScheme, ...] = ("nei_component", "claim")


@dataclass(frozen=True)
class GateScores:
    """Per-claim outputs of one gate: scores, winning passage, candidate pool, NLI score."""

    scores: dict[str, float]  # claim_id -> gate score
    winning_doc: dict[str, str | None]  # claim_id -> winning passage id
    pool_ids: dict[str, list[str]]  # claim_id -> candidate pool ids (pool grounding coverage)
    winning_nli: dict[str, NliScore | None] | None  # None for dense/rerank


def required_pairs(
    rrf_lists: Mapping[str, Sequence[ScoredDocument]], *, top_k: int
) -> dict[str, set[str]]:
    """Return ``{claim_id: {doc ids of rrf_lists[claim_id][:top_k]}}``."""
    return {cid: {d.doc_id for d in rrf_lists[cid][:top_k]} for cid in sorted(rrf_lists)}


def compute_gate_scores(
    claim_ids: Sequence[str],
    dense_lists: Mapping[str, Sequence[ScoredDocument]],
    rrf_lists: Mapping[str, Sequence[ScoredDocument]],
    rerank_cache: Mapping[str, Mapping[str, float]],
    nli_cache: Mapping[str, Mapping[str, NliTriplet]],
    *,
    rerank_candidates: int,
    two_stage_top_k: int = RRF_POOL_FOR_TWO_STAGE,
) -> dict[str, GateScores]:
    """Compute all four gates for every claim; returns keys exactly ``ALL_GATES``.

    - ``dense``: score of the top-1 exact dense hit; pool = first ``DENSE_POOL_FOR_GROUNDING``
      RRF ids.
    - ``rerank``: max rerank score over the RRF top-``rerank_candidates`` (tie-break on
      ``doc_id``), as in Experiment D.
    - ``rr1_prod`` / ``rr1_nli``: :func:`aggregate_two_stage_gate` over the RRF
      top-``two_stage_top_k``; pool = those ids; ``winning_nli`` filled.
    """
    scores: dict[str, dict[str, float]] = {g: {} for g in ALL_GATES}
    winning_doc: dict[str, dict[str, str | None]] = {g: {} for g in ALL_GATES}
    pool_ids: dict[str, dict[str, list[str]]] = {g: {} for g in ALL_GATES}
    winning_nli: dict[str, dict[str, NliScore | None]] = {g: {} for g in ALL_GATES}

    for cid in claim_ids:
        rrf = rrf_lists[cid]
        top_dense = dense_lists[cid][0]
        scores["dense"][cid] = top_dense.score
        winning_doc["dense"][cid] = top_dense.doc_id
        pool_ids["dense"][cid] = [d.doc_id for d in rrf[:DENSE_POOL_FOR_GROUNDING]]

        pool_rr = rrf[:rerank_candidates]
        best_rr = max(pool_rr, key=lambda d: (rerank_cache[cid][d.doc_id], d.doc_id))
        scores["rerank"][cid] = rerank_cache[cid][best_rr.doc_id]
        winning_doc["rerank"][cid] = best_rr.doc_id
        pool_ids["rerank"][cid] = [d.doc_id for d in pool_rr]

        pool_ts_ids = [d.doc_id for d in rrf[:two_stage_top_k]]
        s_prod, w_prod, n_prod = aggregate_two_stage_gate(
            rrf, rerank_cache[cid], nli_cache[cid], top_k=two_stage_top_k, mode="rr1_prod"
        )
        s_nli, w_nli, n_nli = aggregate_two_stage_gate(
            rrf, rerank_cache[cid], nli_cache[cid], top_k=two_stage_top_k, mode="rr1_nli"
        )
        scores["rr1_prod"][cid] = s_prod
        winning_doc["rr1_prod"][cid] = w_prod
        pool_ids["rr1_prod"][cid] = list(pool_ts_ids)
        winning_nli["rr1_prod"][cid] = n_prod
        scores["rr1_nli"][cid] = s_nli
        winning_doc["rr1_nli"][cid] = w_nli
        pool_ids["rr1_nli"][cid] = list(pool_ts_ids)
        winning_nli["rr1_nli"][cid] = n_nli

    return {
        g: GateScores(
            scores=scores[g],
            winning_doc=winning_doc[g],
            pool_ids=pool_ids[g],
            winning_nli=winning_nli[g] if g in ("rr1_prod", "rr1_nli") else None,
        )
        for g in ALL_GATES
    }


def ensure_rerank_scores(
    cache_path: Path,
    key: PairCacheKey,
    pairs_needed: Mapping[str, Collection[str]],
    texts: tuple[Mapping[str, str], Mapping[str, str]],
    scorer_factory: Callable[[], BatchPairScorer],
    *,
    chunk_size: int,
) -> dict[str, dict[str, float]]:
    """Load the rerank pair cache, score only missing pairs, persist, and return the cache.

    The factory is called at most once and only when at least one needed pair is missing;
    the cache is saved after every chunk and at the end. Raises ``RuntimeError`` if a needed
    pair is still absent afterwards.
    """
    cache = load_pair_cache(cache_path, key)
    n_missing = sum(
        1
        for cid, doc_ids in pairs_needed.items()
        for doc_id in doc_ids
        if doc_id not in cache.get(cid, {})
    )
    if n_missing:
        scorer = scorer_factory()

        def _checkpoint(done: int, total: int) -> None:
            save_pair_cache(cache_path, key, cache)

        computed = score_missing_pairs(
            scorer, pairs_needed, cache, texts, chunk_size=chunk_size, on_chunk=_checkpoint
        )
        save_pair_cache(cache_path, key, cache)
        # Reload so the returned cache (and the still-missing check below) uses exactly the
        # persisted values, not the in-memory full-precision ones.
        cache = load_pair_cache(cache_path, key)
        print(f"[cache] scored {computed}/{n_missing} new rerank pairs -> {cache_path.name}")
    absent = [
        (cid, doc_id)
        for cid, doc_ids in pairs_needed.items()
        for doc_id in doc_ids
        if doc_id not in cache.get(cid, {})
    ]
    if absent:
        raise RuntimeError(
            f"{len(absent)} required rerank pairs still missing from {cache_path}: {absent[:5]}"
        )
    return cache


def ensure_nli_scores(
    cache_path: Path,
    key: PairCacheKey,
    pairs_needed: Mapping[str, Collection[str]],
    texts: tuple[Mapping[str, str], Mapping[str, str]],
    verifier_factory: Callable[[], NliVerifier],
    *,
    chunk_size: int,
) -> dict[str, dict[str, NliTriplet]]:
    """Load the NLI pair cache, score only missing pairs, persist, and return the cache.

    Same contract as :func:`ensure_rerank_scores`; pairs are sent to the verifier as
    ``(premise=doc text, hypothesis=claim text)``.
    """
    cache = load_nli_pair_cache(cache_path, key)
    n_missing = sum(
        1
        for cid, doc_ids in pairs_needed.items()
        for doc_id in doc_ids
        if doc_id not in cache.get(cid, {})
    )
    if n_missing:
        verifier = verifier_factory()

        def _checkpoint(done: int, total: int) -> None:
            save_nli_pair_cache(cache_path, key, cache)

        computed = score_missing_nli_pairs(
            verifier, pairs_needed, cache, texts, chunk_size=chunk_size, on_chunk=_checkpoint
        )
        save_nli_pair_cache(cache_path, key, cache)
        # Reload so the returned cache (and the still-missing check below) uses exactly the
        # persisted (6-decimal rounded) values the frozen thresholds were calibrated with,
        # not the in-memory full-precision ones.
        cache = load_nli_pair_cache(cache_path, key)
        print(f"[cache] scored {computed}/{n_missing} new NLI pairs -> {cache_path.name}")
    absent = [
        (cid, doc_id)
        for cid, doc_ids in pairs_needed.items()
        for doc_id in doc_ids
        if doc_id not in cache.get(cid, {})
    ]
    if absent:
        raise RuntimeError(
            f"{len(absent)} required NLI pairs still missing from {cache_path}: {absent[:5]}"
        )
    return cache


def preregistration_commit(prereg_path: Path, *, repo_dir: Path = Path(".")) -> str:
    """Return the oldest commit that added ``prereg_path`` (the pre-registration commit).

    Raises ``RuntimeError`` when the file was never committed: the pre-registration must be
    committed before the experiment runs.
    """
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "log",
            "--diff-filter=A",
            "--format=%H",
            "--",
            str(prereg_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(
            f"Pre-registration {prereg_path} is not committed in {repo_dir}: "
            "commit it before running the experiment"
        )
    return lines[-1]


def check_expected_counts(claims: Sequence[ClimateFeverClaim]) -> dict[str, int]:
    """Abort unless the observed counts equal the pre-registered ``EXPECTED_COUNTS`` (§3).

    Returns the observed counts on an exact match; otherwise raises ``RuntimeError``
    listing every mismatch as ``"key: expected X, got Y"``.
    """
    counts = _observed_counts(claims)
    mismatches = [
        f"{key}: expected {EXPECTED_COUNTS.get(key)}, got {counts.get(key)}"
        for key in sorted(set(EXPECTED_COUNTS) | set(counts))
        if EXPECTED_COUNTS.get(key) != counts.get(key)
    ]
    if mismatches:
        raise RuntimeError(
            "CLIMATE-FEVER counts differ from the pre-registration "
            "(docs/preregistration_experiment_e.md §3):\n" + "\n".join(mismatches)
        )
    return counts


def check_frozen_stack(settings: Settings, *, nli_model: str, nli_revision: str) -> None:
    """Abort unless the inference stack equals the frozen values of pre-registration §4.

    ``Settings`` can be overridden by ``EPOCHE_*`` env vars or ``.env``; every override of a
    frozen field is a deviation from the pre-registration and must abort the run.
    """
    checks: list[tuple[str, Any, Any]] = [
        ("embedding_model", "BAAI/bge-small-en-v1.5", settings.embedding_model),
        (
            "embedding_model_revision",
            "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            settings.embedding_model_revision,
        ),
        (
            "bge_query_prefix",
            Settings.model_fields["bge_query_prefix"].default,
            settings.bge_query_prefix,
        ),
        ("reranker_model", "BAAI/bge-reranker-base", settings.reranker_model),
        (
            "reranker_model_revision",
            "2cfc18c9415c912f9d8155881c133215df768a70",
            settings.reranker_model_revision,
        ),
        ("inference_device", "cpu", settings.inference_device),
        ("exact_dense_search", True, settings.exact_dense_search is True),
        ("rrf_k", 60, settings.rrf_k),
        ("retrieval_candidates", 100, settings.retrieval_candidates),
        ("rerank_candidates", 20, settings.rerank_candidates),
        ("nli_model", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", nli_model),
        ("nli_revision", "6f5cf0a2b59cabb106aca4c287eed12e357e90eb", nli_revision),
        ("RERANKER_MAX_LENGTH", 512, RERANKER_MAX_LENGTH),
        ("NLI_MAX_LENGTH", 512, NLI_MAX_LENGTH),
        ("RERANKER_DTYPE", "float32", RERANKER_DTYPE),
        ("NLI_DTYPE", "float32", NLI_DTYPE),
    ]
    mismatches = [
        f"{name}: expected {expected}, got {actual}"
        for name, expected, actual in checks
        if expected != actual
    ]
    if mismatches:
        raise RuntimeError(
            "Inference stack differs from the frozen pre-registration "
            "(docs/preregistration_experiment_e.md §4):\n" + "\n".join(mismatches)
        )


def _far_test(k: int, n: int, alpha: float) -> dict[str, Any]:
    """Pre-registered FAR test of ``k`` false units out of ``n`` against the noise band."""
    mde = min_detectable_far(n, alpha=alpha)
    band_count = int(mde["band_count"])
    return {
        "k": k,
        "n": n,
        "alpha": alpha,
        "band": mde["band"],
        "band_count": band_count,
        "mde_gap": mde["mde_gap"],
        "p_value_one_sided": binomial_upper_tail(k, n, alpha),
        "within_band": k <= band_count,
        "verified_le_alpha": k <= cp_verified_max_false(n, alpha=alpha, delta=DELTA),
    }


def analyze_experiment(
    claims: Sequence[ClimateFeverClaim],
    gate_scores: Mapping[str, GateScores],
    *,
    thresholds: Mapping[str, Mapping[str, float]],
    n_boot: int,
    seed: int,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Pure pre-registered analysis: gate evaluations, bootstrap, verdict, power. No IO."""
    gate_claims: dict[UnitScheme, list[SciFactOpenClaim]] = {
        scheme: to_gate_claims(claims, scheme=scheme) for scheme in _UNIT_SCHEMES
    }
    disputed_ids = {c.claim_id for c in claims if c.claim_label == "DISPUTED"}

    result: dict[str, Any] = {"gates": {}}
    gates_out: dict[str, Any] = {}
    for g in ALL_GATES:
        gs = gate_scores[g]
        gate_entry: dict[str, Any] = {}
        for rule in ("pac_ltt", "marginal"):
            tau = float(thresholds[g][rule])
            primary = evaluate_scifact_open_gate(
                gate_claims["component"],
                gs.scores,
                gs.winning_doc,
                gs.pool_ids,
                threshold=tau,
                winning_nli_by_id=gs.winning_nli,
            )
            sensitivity: dict[str, Any] = {}
            for scheme in _SENSITIVITY_SCHEMES:
                ev = evaluate_scifact_open_gate(
                    gate_claims[scheme],
                    gs.scores,
                    gs.winning_doc,
                    gs.pool_ids,
                    threshold=tau,
                    winning_nli_by_id=gs.winning_nli,
                )
                k = int(ev["nei_cluster_false"])
                n = int(ev["n_nei_clusters"])
                sensitivity[scheme] = {
                    "n_nei_clusters": n,
                    "nei_cluster_false": k,
                    "nei_cluster_far": ev["nei_cluster_far"],
                    "nei_cluster_far_ci95": ev["nei_cluster_far_ci95"],
                    "far_test": _far_test(k, n, alpha),
                }
            excl = evaluate_scifact_open_gate(
                gate_claims["component"],
                gs.scores,
                gs.winning_doc,
                gs.pool_ids,
                threshold=tau,
                winning_nli_by_id=gs.winning_nli,
                exclude_claim_ids=disputed_ids,
            )
            gate_entry[rule] = {
                "tau": tau,
                "primary": primary,
                "far_test": _far_test(
                    int(primary["nei_cluster_false"]), int(primary["n_nei_clusters"]), alpha
                ),
                "sensitivity_units": sensitivity,
                "excluding_disputed": {
                    "n_answerable": excl["n_answerable"],
                    "coverage": excl["coverage"],
                    "answered": excl["answered"],
                    "auroc_query": excl["auroc_query"],
                },
            }
        gate_entry["oracle_at_5pct_nei_unit_far"] = oracle_coverage_at_far_budget(
            gate_claims["component"],
            gs.scores,
            gs.winning_doc,
            gs.pool_ids,
            max_cluster_far=alpha,
            winning_nli_by_id=gs.winning_nli,
        )
        gates_out[g] = gate_entry
    result["gates"] = gates_out

    pos_ids = sorted(c.claim_id for c in claims if c.answerable)
    neg_ids = sorted(c.claim_id for c in claims if not c.answerable)
    pos_by_gate = {g: [gate_scores[g].scores[c] for c in pos_ids] for g in ALL_GATES}
    neg_by_gate = {g: [gate_scores[g].scores[c] for c in neg_ids] for g in ALL_GATES}
    bootstrap = paired_bootstrap_auroc_differences(
        pos_by_gate,
        neg_by_gate,
        BOOTSTRAP_COMPARISONS,
        n_boot=n_boot,
        seed=seed,
        confidences=(SECONDARY_CONFIDENCE, S2_CONFIDENCE),
    )
    result["bootstrap"] = bootstrap

    rerank_pac = gates_out["rerank"]["pac_ltt"]["primary"]
    candidates: list[GateDecisionInputs] = []
    for g in PRIMARY_GATES:
        pac = gates_out[g]["pac_ltt"]["primary"]
        lo, hi = bootstrap[f"{g}_minus_rerank"]["intervals"]["0.975"]
        candidates.append(
            GateDecisionInputs(
                name=g,
                nei_unit_false=int(pac["nei_cluster_false"]),
                n_nei_units=int(pac["n_nei_clusters"]),
                coverage=float(pac["coverage"]),
                delta_auroc_ci=(float(lo), float(hi)),
            )
        )
    result["verdict"] = preregistered_verdict(
        candidates,
        rerank_nei_unit_false=int(rerank_pac["nei_cluster_false"]),
        rerank_coverage=float(rerank_pac["coverage"]),
        band_count=int(
            min_detectable_far(int(rerank_pac["n_nei_clusters"]), alpha=alpha)["band_count"]
        ),
        coverage_floor=COVERAGE_FLOOR,
        noninferiority_margin=NONINFERIORITY_MARGIN,
    )

    nei_unit_counts: dict[str, int] = {
        scheme: len({gc.cluster_id for gc in gate_claims[scheme] if not gc.answerable})
        for scheme in _UNIT_SCHEMES
    }
    result["counts"] = {
        "n_claims": len(claims),
        "n_answerable": len(pos_ids),
        "n_nei": len(neg_ids),
        "n_disputed": len(disputed_ids),
        **{f"n_nei_units_{scheme}": n for scheme, n in nei_unit_counts.items()},
    }
    result["power"] = {
        scheme: {
            "min_detectable_far": min_detectable_far(n, alpha=alpha),
            "cp_verified_max_false": cp_verified_max_false(n, alpha=alpha, delta=DELTA),
        }
        for scheme, n in nei_unit_counts.items()
    }
    result["claim_scores"] = {
        g: {
            "scores": {c: gate_scores[g].scores[c] for c in sorted(gate_scores[g].scores)},
            "winning_doc": {
                c: gate_scores[g].winning_doc[c] for c in sorted(gate_scores[g].winning_doc)
            },
        }
        for g in ALL_GATES
    }
    return result


def retrieval_metrics(
    claims: Sequence[ClimateFeverClaim],
    dense_lists: Mapping[str, Sequence[ScoredDocument]],
    rrf_lists: Mapping[str, Sequence[ScoredDocument]],
) -> dict[str, Any]:
    """nDCG@10, MRR@10, Recall@5/10/20/100 for dense and hybrid RRF on answerable claims."""
    answerable = [c for c in claims if c.answerable]
    qrels = {c.claim_id: {doc_id: 1 for doc_id in c.gold_evidence_ids} for c in answerable}
    dense_run = {cid: [d.doc_id for d in dense_lists[cid]] for cid in qrels}
    rrf_run = {cid: [d.doc_id for d in rrf_lists[cid]] for cid in qrels}

    def _metrics(run: Mapping[str, Sequence[str]]) -> dict[str, float]:
        return {
            "ndcg_at_10": ndcg_at_k(qrels, run, k=10),
            "mrr_at_10": mrr_at_k(qrels, run, k=10),
            "recall_at_5": recall_at_k(qrels, run, k=5),
            "recall_at_10": recall_at_k(qrels, run, k=10),
            "recall_at_20": recall_at_k(qrels, run, k=20),
            "recall_at_100": recall_at_k(qrels, run, k=100),
        }

    return {
        "n_answerable_claims": len(qrels),
        "dense": _metrics(dense_run),
        "hybrid_rrf": _metrics(rrf_run),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment E: confirmatory rerank -> NLI gate test on CLIMATE-FEVER."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/score_cache"))
    parser.add_argument("--exp-d", type=Path, default=Path("artifacts/experiment_d_nli.json"))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/experiment_e_climate_fever.json")
    )
    parser.add_argument("--index", type=str, default=DEFAULT_INDEX)
    parser.add_argument("--nli-model", type=str, default=DEFAULT_NLI_MODEL)
    parser.add_argument("--nli-revision", type=str, default=DEFAULT_NLI_REVISION)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=BOOT_SEED)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing --out file (the experiment is meant to run once)",
    )
    return parser.parse_args()


def _print_summary(analysis: Mapping[str, Any]) -> None:
    print("\n[experiment_e] gates at frozen PAC-LTT thresholds:")
    gates = analysis["gates"]
    for g in ALL_GATES:
        entry = gates[g]["pac_ltt"]
        primary = entry["primary"]
        far = entry["far_test"]
        ci = primary["nei_cluster_far_ci95"]
        print(
            f"  {g}: tau={entry['tau']:.6f} NEI k/n={primary['nei_cluster_false']}/"
            f"{primary['n_nei_clusters']} FAR={primary['nei_cluster_far']:.4f} "
            f"CI95=[{ci[0]:.4f}, {ci[1]:.4f}] within_band={far['within_band']} "
            f"coverage={primary['coverage']:.4f} auroc_query={primary['auroc_query']}"
        )
    print("\n[experiment_e] paired bootstrap Delta-AUROC 97.5% CIs:")
    bootstrap = analysis["bootstrap"]
    for g in PRIMARY_GATES:
        entry = bootstrap[f"{g}_minus_rerank"]
        lo, hi = entry["intervals"]["0.975"]
        print(f"  {g} - rerank: delta={entry['delta_auroc']:.4f} CI97.5=[{lo:.4f}, {hi:.4f}]")
    verdict = analysis["verdict"]
    print(
        f"\n[experiment_e] verdict: {verdict['verdict']} "
        f"(confirmed gates: {verdict['confirmed_gates']})"
    )


def main() -> None:
    args = _parse_args()
    if args.out.exists() and not args.force:
        raise RuntimeError(
            f"Refusing to overwrite existing output {args.out} "
            "(Experiment E runs once; pass --force to overwrite)"
        )

    prereg_commit = preregistration_commit(PREREG_PATH)
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    print(
        f"[experiment_e] pre-registration {PREREG_PATH} @ {prereg_commit} "
        f"(HEAD {head_commit}, dirty={dirty})"
    )

    verify_frozen_thresholds(
        json.loads(args.exp_d.read_text(encoding="utf-8")), FROZEN_THRESHOLDS
    )

    raw_path = args.data_dir / "climate_fever" / "climate-fever.jsonl"
    raw_sha = verify_sha256(raw_path, CLIMATE_FEVER_SHA256)
    claims = load_climate_fever_claims(raw_path)
    counts = check_expected_counts(claims)
    claim_texts = {c.claim_id: c.text for c in claims}
    all_cids = sorted(claim_texts)
    n_ans = sum(1 for c in claims if c.answerable)
    print(
        f"[experiment_e] {len(claims)} claims ({n_ans} answerable, "
        f"{len(claims) - n_ans} NEI), raw SHA-256 {raw_sha}"
    )

    settings = Settings()
    check_frozen_stack(settings, nli_model=args.nli_model, nli_revision=args.nli_revision)
    embedder = BgeEmbedder(
        model_name=settings.embedding_model,
        query_prefix=settings.bge_query_prefix,
        device=settings.inference_device,
        revision=settings.embedding_model_revision,
    )
    print(f"[experiment_e] embedding {len(all_cids)} claims on {embedder.device}...")
    vecs = embedder.embed_queries([claim_texts[cid] for cid in all_cids])
    vec_by_cid = dict(zip(all_cids, vecs, strict=True))

    dense_lists: dict[str, list[ScoredDocument]] = {}
    rrf_lists: dict[str, list[ScoredDocument]] = {}
    with connect(settings.database_url) as conn:
        docs = fetch_all_documents(conn, args.index)
        if len(docs) != EXPECTED_COUNTS["n_corpus_docs"]:
            raise RuntimeError(
                f"Index {args.index!r} holds {len(docs)} documents, expected "
                f"{EXPECTED_COUNTS['n_corpus_docs']} (pre-registration §3)"
            )
        if count_embedded_documents(conn, args.index) != len(docs):
            raise RuntimeError(
                f"Index {args.index!r} is missing embeddings "
                f"(run: python -m epoche.embeddings --index {args.index})"
            )
        corpus_sha = compute_corpus_sha256(docs)
        if corpus_sha != EXPECTED_CORPUS_SHA256:
            raise RuntimeError(
                f"Corpus SHA-256 mismatch for index {args.index!r}: expected "
                f"{EXPECTED_CORPUS_SHA256}, got {corpus_sha}"
            )
        doc_texts = {
            d.doc_id: _format_candidate_text(
                ScoredDocument(doc_id=d.doc_id, score=0.0, title=d.title, text=d.text)
            )
            for d in docs
        }
        bm25 = Bm25Retriever(docs)
        print(
            f"[experiment_e] retrieving dense + BM25 + RRF "
            f"top-{settings.retrieval_candidates} over {len(docs)} documents..."
        )
        for cid in all_cids:
            dense = search_dense(
                conn,
                args.index,
                vec_by_cid[cid],
                top_k=settings.retrieval_candidates,
                exact=True,
            )
            bm25_hits = bm25.search(claim_texts[cid], top_k=settings.retrieval_candidates)
            dense_lists[cid] = dense
            rrf_lists[cid] = reciprocal_rank_fusion(
                [dense, bm25_hits], k=settings.rrf_k, top_k=settings.retrieval_candidates
            )

    rerank_key = PairCacheKey(
        model_name=settings.reranker_model,
        model_revision=settings.reranker_model_revision,
        device=settings.inference_device,
        dtype=RERANKER_DTYPE,
        max_length=RERANKER_MAX_LENGTH,
        corpus_sha256=corpus_sha,
    )
    rerank_cache_path = pair_cache_path_for(args.cache_dir, rerank_key)
    rerank_cache = ensure_rerank_scores(
        rerank_cache_path,
        rerank_key,
        required_pairs(rrf_lists, top_k=settings.rerank_candidates),
        (claim_texts, doc_texts),
        lambda: CrossEncoderReranker(
            model_name=settings.reranker_model,
            device=settings.inference_device,
            revision=settings.reranker_model_revision,
            max_length=RERANKER_MAX_LENGTH,
        ),
        chunk_size=args.chunk_size,
    )

    nli_key = PairCacheKey(
        model_name=args.nli_model,
        model_revision=args.nli_revision,
        device=settings.inference_device,
        dtype=NLI_DTYPE,
        max_length=NLI_MAX_LENGTH,
        corpus_sha256=corpus_sha,
    )
    nli_cache_path = nli_pair_cache_path_for(args.cache_dir, nli_key)
    nli_cache = ensure_nli_scores(
        nli_cache_path,
        nli_key,
        required_pairs(rrf_lists, top_k=RRF_POOL_FOR_TWO_STAGE),
        (claim_texts, doc_texts),
        lambda: TransformersNliVerifier(
            model_name=args.nli_model,
            device=settings.inference_device,
            revision=args.nli_revision,
            max_length=NLI_MAX_LENGTH,
        ),
        chunk_size=args.chunk_size,
    )

    gate_scores = compute_gate_scores(
        all_cids,
        dense_lists,
        rrf_lists,
        rerank_cache,
        nli_cache,
        rerank_candidates=settings.rerank_candidates,
    )
    analysis = analyze_experiment(
        claims, gate_scores, thresholds=FROZEN_THRESHOLDS, n_boot=args.n_boot, seed=args.seed
    )
    retrieval = retrieval_metrics(claims, dense_lists, rrf_lists)

    payload: dict[str, Any] = {
        "experiment": "E_climate_fever_two_stage_confirmation",
        "preregistration": {
            "path": str(PREREG_PATH),
            "commit": prereg_commit,
            "head_commit": head_commit,
            "dirty": dirty,
        },
        "dataset": {
            "name": "CLIMATE-FEVER",
            "url": CLIMATE_FEVER_URL,
            "commit": CLIMATE_FEVER_COMMIT,
            "raw_sha256": raw_sha,
            "corpus_sha256": corpus_sha,
            "index_name": args.index,
            "corpus_docs": len(docs),
            "counts": counts,
            "licence_note": (
                "No explicit licence in the authors' repository; data downloaded at run time, "
                "never committed; artifacts contain only ids and scores."
            ),
        },
        "metadata": {
            "hardware": detect_hardware(settings.inference_device),
            "device": settings.inference_device,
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
            "nli_candidates": RRF_POOL_FOR_TWO_STAGE,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "preregistered_run": args.n_boot == N_BOOT and args.seed == BOOT_SEED,
            "alpha": ALPHA,
            "delta": DELTA,
        },
        "caches": {"rerank": str(rerank_cache_path), "nli": str(nli_cache_path)},
        "frozen_thresholds_from_beir_scifact": FROZEN_THRESHOLDS,
        "retrieval": retrieval,
        **analysis,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\n[experiment_e] wrote {args.out}")
    _print_summary(analysis)


if __name__ == "__main__":
    main()
