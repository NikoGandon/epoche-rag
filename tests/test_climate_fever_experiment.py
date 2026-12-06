"""Offline unit tests for the Experiment E runner (evals/run_climate_fever_experiment.py).

No database, no model download, no network: only injected fake scorers/verifiers, tmp_path
caches, and a temporary git repository for the pre-registration commit check.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from epoche.config import Settings
from epoche.nli import DEFAULT_NLI_MODEL, DEFAULT_NLI_REVISION, NliScore, verify_candidate_passages
from epoche.schemas import ScoredDocument
from evals import run_climate_fever_experiment as rce
from evals.download_climate_fever import (
    ClaimLabel,
    ClimateFeverClaim,
    ClimateFeverEvidence,
    EvidenceLabel,
    _observed_counts,
)
from evals.experiment_e_stats import verify_frozen_thresholds
from evals.nli_pair_cache import (
    load_nli_pair_cache,
    nli_pair_cache_path_for,
    save_nli_pair_cache,
)
from evals.pair_cache import PairCacheKey, load_pair_cache, pair_cache_path_for, save_pair_cache
from evals.run_climate_fever_experiment import (
    ALL_GATES,
    BOOTSTRAP_COMPARISONS,
    FROZEN_THRESHOLDS,
    GateScores,
    analyze_experiment,
    check_expected_counts,
    check_frozen_stack,
    compute_gate_scores,
    ensure_nli_scores,
    ensure_rerank_scores,
    preregistration_commit,
    required_pairs,
)
from evals.score_cache import BatchPairScorer


def _sd(doc_id: str, score: float) -> ScoredDocument:
    return ScoredDocument(doc_id=doc_id, score=score, title=f"T:{doc_id}", text=f"X:{doc_id}")


def _key() -> PairCacheKey:
    return PairCacheKey(
        model_name="fake/model",
        model_revision="r1",
        device="cpu",
        dtype="float32",
        max_length=512,
        corpus_sha256="ab" * 32,
    )


class _FakeScorer:
    def __init__(self) -> None:
        self.batches: list[list[tuple[str, str]]] = []

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.batches.append(list(pairs))
        return [float((len(p) + len(q)) % 97) / 97.0 for p, q in pairs]


class _FakeVerifier:
    def __init__(self) -> None:
        self.batches: list[list[tuple[str, str]]] = []

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NliScore]:
        self.batches.append(list(pairs))
        # more than 6 decimals: the persisted cache must hold the rounded values
        return [
            NliScore(entailment=0.6123456789, neutral=0.2876543211, contradiction=0.1)
            for _ in pairs
        ]

    def verify_candidates(
        self,
        claim: str,
        candidates: Sequence[ScoredDocument],
    ) -> list[tuple[ScoredDocument, NliScore]]:
        return verify_candidate_passages(self, claim, candidates)

    def verify_with_timing(
        self,
        claim: str,
        candidates: Sequence[ScoredDocument],
    ) -> tuple[list[tuple[ScoredDocument, NliScore]], float]:
        return self.verify_candidates(claim, candidates), 0.1


def test_required_pairs_truncates_to_top_k() -> None:
    rrf = {"c1": [_sd("a", 1.0), _sd("b", 0.9), _sd("c", 0.8), _sd("d", 0.7)]}
    assert required_pairs(rrf, top_k=2) == {"c1": {"a", "b"}}
    assert required_pairs(rrf, top_k=1) == {"c1": {"a"}}
    assert required_pairs(rrf, top_k=10) == {"c1": {"a", "b", "c", "d"}}
    assert required_pairs({}, top_k=3) == {}


def _gate_fixture() -> tuple[
    list[str],
    dict[str, list[ScoredDocument]],
    dict[str, list[ScoredDocument]],
    dict[str, dict[str, float]],
    dict[str, dict[str, tuple[float, float, float]]],
]:
    claim_ids = ["c1", "c2", "c3"]
    rrf: dict[str, list[ScoredDocument]] = {
        c: [_sd(f"{c}_d{i:02d}", 1.0 / (i + 1)) for i in range(12)] for c in claim_ids
    }
    dense: dict[str, list[ScoredDocument]] = {
        "c1": [_sd("c1_dense0", 0.9), _sd("c1_dense1", 0.8)],
        "c2": [_sd("c2_dense0", 0.7)],
        "c3": [_sd("c3_dense0", 0.6)],
    }
    rerank_cache: dict[str, dict[str, float]] = {}
    triplets: dict[str, dict[str, tuple[float, float, float]]] = {}
    for c in claim_ids:
        rerank_cache[c] = {f"{c}_d{i:02d}": 0.0 for i in range(12)}
        triplets[c] = {f"{c}_d{i:02d}": (0.7, 0.2, 0.1) for i in range(12)}
    # c1: inside the rerank pool (top-4) d01 and d02 tie at 0.5 -> doc_id tie-break picks d02;
    # d05 scores 0.99 but is OUTSIDE the rerank pool (index 5 >= 4) yet INSIDE the RRF top-10.
    rerank_cache["c1"].update(
        {"c1_d00": 0.1, "c1_d01": 0.5, "c1_d02": 0.5, "c1_d03": 0.2, "c1_d05": 0.99}
    )
    triplets["c1"]["c1_d05"] = (0.5, 0.25, 0.25)  # answerability 0.75
    triplets["c1"]["c1_d01"] = (0.6, 0.2, 0.2)  # answerability 0.8
    rerank_cache["c2"]["c2_d00"] = 0.3
    for i in range(1, 12):
        rerank_cache["c2"][f"c2_d{i:02d}"] = 0.1
    rerank_cache["c3"] = {f"c3_d{i:02d}": 0.4 for i in range(12)}  # full tie
    nli_cache = {c: dict(triplets[c]) for c in claim_ids}
    return claim_ids, dense, rrf, rerank_cache, nli_cache


def test_compute_gate_scores_all_gates() -> None:
    claim_ids, dense, rrf, rerank_cache, nli_cache = _gate_fixture()
    out = compute_gate_scores(
        claim_ids, dense, rrf, rerank_cache, nli_cache, rerank_candidates=4
    )
    assert set(out) == set(ALL_GATES)

    # dense: top-1 dense score, dense winning doc, pool = first 5 RRF ids
    g = out["dense"]
    assert g.scores["c1"] == pytest.approx(0.9)
    assert g.winning_doc["c1"] == "c1_dense0"
    assert g.pool_ids["c1"] == [f"c1_d{i:02d}" for i in range(5)]
    assert g.winning_nli is None

    # rerank: max over the RRF top-4 ONLY (c1_d05=0.99 beyond the pool is ignored);
    # tie between d01/d02 at 0.5 breaks on doc_id -> d02
    g = out["rerank"]
    assert g.scores["c1"] == pytest.approx(0.5)
    assert g.winning_doc["c1"] == "c1_d02"
    assert g.pool_ids["c1"] == [f"c1_d{i:02d}" for i in range(4)]
    assert g.winning_nli is None
    # full tie over the pool -> largest doc_id wins
    assert g.winning_doc["c3"] == "c3_d03"
    assert g.scores["c3"] == pytest.approx(0.4)

    # rr1_*: rerank top-1 INSIDE the RRF top-10 -> c1_d05 (0.99), NLI answerability 0.75
    prod = out["rr1_prod"]
    nli_g = out["rr1_nli"]
    assert prod.scores["c1"] == pytest.approx(0.99 * 0.75)
    assert nli_g.scores["c1"] == pytest.approx(0.75)
    assert prod.winning_doc["c1"] == "c1_d05"
    assert nli_g.winning_doc["c1"] == "c1_d05"
    assert prod.pool_ids["c1"] == [f"c1_d{i:02d}" for i in range(10)]
    assert nli_g.pool_ids["c1"] == [f"c1_d{i:02d}" for i in range(10)]
    assert prod.winning_nli is not None and nli_g.winning_nli is not None
    prod_nli = prod.winning_nli["c1"]
    nli_win = nli_g.winning_nli["c1"]
    assert prod_nli is not None and nli_win is not None
    assert prod_nli.neutral == pytest.approx(0.25)
    assert nli_win.answerability == pytest.approx(0.75)

    # two_stage_top_k is honoured: top-2 -> rerank top-1 inside is c1_d01 (0.5, ans 0.8)
    out2 = compute_gate_scores(
        claim_ids, dense, rrf, rerank_cache, nli_cache, rerank_candidates=4, two_stage_top_k=2
    )
    assert out2["rr1_prod"].scores["c1"] == pytest.approx(0.5 * 0.8)
    assert out2["rr1_prod"].winning_doc["c1"] == "c1_d01"
    assert out2["rr1_prod"].pool_ids["c1"] == ["c1_d00", "c1_d01"]


def test_ensure_rerank_scores_scores_only_missing_and_persists(tmp_path: Path) -> None:
    key = _key()
    path = pair_cache_path_for(tmp_path, key)
    save_pair_cache(path, key, {"c1": {"d1": 0.123}})
    scorer = _FakeScorer()
    calls = 0

    def factory() -> BatchPairScorer:
        nonlocal calls
        calls += 1
        return scorer

    pairs = {"c1": {"d1", "d2"}, "c2": {"d3"}}
    texts: tuple[dict[str, str], dict[str, str]] = (
        {"c1": "Q1", "c2": "Q2"},
        {"d1": "T1", "d2": "T2", "d3": "T3"},
    )
    cache = ensure_rerank_scores(path, key, pairs, texts, factory, chunk_size=10)
    assert calls == 1
    assert cache["c1"]["d1"] == pytest.approx(0.123)  # cached pair untouched
    seen = [p for batch in scorer.batches for p in batch]
    assert sorted(seen) == [("Q1", "T2"), ("Q2", "T3")]  # only the missing pairs scored
    # the cache file was written and reloads identically
    assert load_pair_cache(path, key) == cache
    assert set(cache) == {"c1", "c2"}


def test_ensure_rerank_scores_factory_not_called_when_complete(tmp_path: Path) -> None:
    key = _key()
    path = pair_cache_path_for(tmp_path, key)
    save_pair_cache(path, key, {"c1": {"d1": 0.5}})

    def factory() -> BatchPairScorer:
        raise AssertionError("factory must not be called when the cache is complete")

    cache = ensure_rerank_scores(
        path, key, {"c1": {"d1"}}, ({"c1": "Q"}, {"d1": "T"}), factory, chunk_size=10
    )
    assert cache == {"c1": {"d1": 0.5}}


def test_ensure_rerank_scores_raises_when_pair_still_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _key()
    path = pair_cache_path_for(tmp_path, key)  # no file -> empty cache
    monkeypatch.setattr(rce, "score_missing_pairs", lambda *a, **k: 0)
    with pytest.raises(RuntimeError, match="still missing"):
        ensure_rerank_scores(
            path, key, {"c1": {"d1"}}, ({"c1": "Q"}, {"d1": "T"}), _FakeScorer, chunk_size=10
        )


def test_ensure_nli_scores_premise_is_doc_text(tmp_path: Path) -> None:
    key = _key()
    path = nli_pair_cache_path_for(tmp_path, key)
    save_nli_pair_cache(path, key, {"c1": {"d1": (0.9, 0.05, 0.05)}})
    verifier = _FakeVerifier()
    pairs = {"c1": {"d1", "d2"}, "c2": {"d3"}}
    texts: tuple[dict[str, str], dict[str, str]] = (
        {"c1": "CLAIM1", "c2": "CLAIM2"},
        {"d1": "DOC1", "d2": "DOC2", "d3": "DOC3"},
    )
    cache = ensure_nli_scores(path, key, pairs, texts, lambda: verifier, chunk_size=10)
    assert cache["c1"]["d1"] == pytest.approx((0.9, 0.05, 0.05))  # cached triplet untouched
    seen = [p for batch in verifier.batches for p in batch]
    # NLI order: premise = doc text, hypothesis = claim text; only missing pairs scored
    assert sorted(seen) == [("DOC2", "CLAIM1"), ("DOC3", "CLAIM2")]
    # the returned cache holds the persisted (6-decimal rounded) values, exactly
    assert cache["c2"]["d3"] == (0.612346, 0.287654, 0.1)
    assert load_nli_pair_cache(path, key) == cache


def test_ensure_nli_scores_factory_not_called_when_complete(tmp_path: Path) -> None:
    key = _key()
    path = nli_pair_cache_path_for(tmp_path, key)
    save_nli_pair_cache(path, key, {"c1": {"d1": (0.9, 0.05, 0.05)}})

    def factory() -> _FakeVerifier:
        raise AssertionError("factory must not be called when the cache is complete")

    cache = ensure_nli_scores(
        path, key, {"c1": {"d1"}}, ({"c1": "C"}, {"d1": "D"}), factory, chunk_size=10
    )
    assert cache == {"c1": {"d1": (0.9, 0.05, 0.05)}}


def test_ensure_nli_scores_raises_when_pair_still_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _key()
    path = nli_pair_cache_path_for(tmp_path, key)
    monkeypatch.setattr(rce, "score_missing_nli_pairs", lambda *a, **k: 0)
    with pytest.raises(RuntimeError, match="still missing"):
        ensure_nli_scores(
            path, key, {"c1": {"d1"}}, ({"c1": "C"}, {"d1": "D"}), _FakeVerifier, chunk_size=10
        )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_preregistration_commit_returns_oldest_adding_commit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    prereg = repo / "docs" / "prereg.md"
    prereg.write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "docs/prereg.md")
    _git(repo, "commit", "-q", "-m", "add preregistration")
    first = _git(repo, "rev-parse", "HEAD")
    prereg.write_text("v2\n", encoding="utf-8")
    _git(repo, "add", "docs/prereg.md")
    _git(repo, "commit", "-q", "-m", "update preregistration")
    second = _git(repo, "rev-parse", "HEAD")
    assert first != second
    assert preregistration_commit(Path("docs/prereg.md"), repo_dir=repo) == first


def test_preregistration_commit_missing_file_raises(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "init")
    with pytest.raises(RuntimeError, match="not committed"):
        preregistration_commit(Path("docs/missing.md"), repo_dir=repo)


def _cf_claim(
    cid: str, label: ClaimLabel, *evs: tuple[str, EvidenceLabel]
) -> ClimateFeverClaim:
    return ClimateFeverClaim(
        claim_id=cid,
        text=f"Claim {cid} text.",
        claim_label=label,
        evidences=tuple(
            ClimateFeverEvidence(
                evidence_id=ev[0],
                article=f"Article {ev[0]}",
                sentence=f"Sentence {ev[0]}.",
                label=ev[1],
            )
            for ev in evs
        ),
    )


def _synthetic_claims() -> list[ClimateFeverClaim]:
    # 8 answerable (7 SUPPORTS + 1 DISPUTED), 6 NEI. Evidence sharing makes the unit schemes
    # distinguishable: n1/n2 share "F1"; n3 and n4 reach "G3"/"G4" only through the
    # answerable claim a1, so under "component" they merge with each other (4 NEI units:
    # {n1,n2}, {n3,n4}, {n5}, {n6}), under "nei_component" they stay separate (5), and under
    # "claim" every NEI claim is its own unit (6).
    claims: list[ClimateFeverClaim] = [
        _cf_claim(
            "a1",
            "SUPPORTS",
            ("E1", "SUPPORTS"),
            ("G3", "NOT_ENOUGH_INFO"),
            ("G4", "NOT_ENOUGH_INFO"),
        )
    ]
    claims.extend(_cf_claim(f"a{i}", "SUPPORTS", (f"E{i}", "SUPPORTS")) for i in range(2, 8))
    claims.append(_cf_claim("a8", "DISPUTED", ("E8", "SUPPORTS")))
    claims.extend(
        [
            _cf_claim("n1", "NOT_ENOUGH_INFO", ("F1", "NOT_ENOUGH_INFO")),
            _cf_claim("n2", "NOT_ENOUGH_INFO", ("F1", "NOT_ENOUGH_INFO")),
            _cf_claim("n3", "NOT_ENOUGH_INFO", ("G3", "NOT_ENOUGH_INFO")),
            _cf_claim("n4", "NOT_ENOUGH_INFO", ("G4", "NOT_ENOUGH_INFO")),
            _cf_claim("n5", "NOT_ENOUGH_INFO", ("F5", "NOT_ENOUGH_INFO")),
            _cf_claim("n6", "NOT_ENOUGH_INFO", ("F6", "NOT_ENOUGH_INFO")),
        ]
    )
    return claims


def test_check_expected_counts_raises_on_synthetic_claims() -> None:
    with pytest.raises(RuntimeError, match=r"n_claims: expected 1535, got 14"):
        check_expected_counts(_synthetic_claims())


def test_check_expected_counts_returns_counts_when_expected_patched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claims = _synthetic_claims()
    counts = _observed_counts(claims)
    assert counts == {
        "n_claims": 14,
        "n_answerable": 8,
        "n_nei": 6,
        "n_disputed": 1,
        "n_corpus_docs": 13,
        "n_nei_units_component": 4,
        "n_nei_units_nei_component": 5,
        "n_nei_units_claim": 6,
    }
    monkeypatch.setattr(rce, "EXPECTED_COUNTS", counts)
    assert check_expected_counts(claims) == counts


def _clean_epoche_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("EPOCHE_"):
            monkeypatch.delenv(name, raising=False)


def test_check_frozen_stack_accepts_pre_registration_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_epoche_env(monkeypatch)
    settings = Settings(_env_file=None)
    check_frozen_stack(
        settings, nli_model=DEFAULT_NLI_MODEL, nli_revision=DEFAULT_NLI_REVISION
    )  # must not raise


def test_check_frozen_stack_rejects_overridden_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_epoche_env(monkeypatch)
    settings = Settings(_env_file=None, inference_device="mps")
    with pytest.raises(RuntimeError, match="inference_device"):
        check_frozen_stack(
            settings, nli_model=DEFAULT_NLI_MODEL, nli_revision=DEFAULT_NLI_REVISION
        )


def _gate_scores(
    claim_ids: Sequence[str],
    answerable: set[str],
    pos: float,
    neg: float,
    *,
    with_nli: bool,
) -> GateScores:
    return GateScores(
        scores={c: (pos if c in answerable else neg) for c in claim_ids},
        winning_doc={c: "E1" for c in claim_ids},
        pool_ids={c: ["E1"] for c in claim_ids},
        winning_nli=(
            {c: NliScore(entailment=0.9, neutral=0.05, contradiction=0.05) for c in claim_ids}
            if with_nli
            else None
        ),
    )


def _analyze(
    claims: list[ClimateFeverClaim],
    gates: dict[str, GateScores],
    *,
    n_boot: int = 200,
) -> dict[str, Any]:
    return analyze_experiment(
        claims, gates, thresholds=FROZEN_THRESHOLDS, n_boot=n_boot, seed=0
    )


def test_analyze_experiment_structure_and_confirmed_verdict() -> None:
    claims = _synthetic_claims()
    ids = [c.claim_id for c in claims]
    answerable = {c.claim_id for c in claims if c.answerable}
    # rr1 gates separate perfectly; rerank is uninformative (all ties -> AUROC 0.5 in every
    # bootstrap replicate, so the 97.5% Delta-AUROC CI is exactly [0.5, 0.5]).
    gates = {
        "dense": _gate_scores(ids, answerable, 0.9, 0.2, with_nli=False),
        "rerank": _gate_scores(ids, answerable, 0.5, 0.5, with_nli=False),
        "rr1_prod": _gate_scores(ids, answerable, 0.99, 0.01, with_nli=True),
        "rr1_nli": _gate_scores(ids, answerable, 0.999, 0.001, with_nli=True),
    }
    result = _analyze(claims, gates)

    # all four gates, both rules, plus the oracle entry
    assert set(result["gates"]) == set(ALL_GATES)
    for g in ALL_GATES:
        assert set(result["gates"][g]) == {"pac_ltt", "marginal", "oracle_at_5pct_nei_unit_far"}
        for rule in ("pac_ltt", "marginal"):
            entry = result["gates"][g][rule]
            assert set(entry) == {
                "tau",
                "primary",
                "far_test",
                "sensitivity_units",
                "excluding_disputed",
            }
            assert entry["tau"] == FROZEN_THRESHOLDS[g][rule]
            assert set(entry["sensitivity_units"]) == {"nei_component", "claim"}
            expected_nei_units = {"nei_component": 5, "claim": 6}
            for scheme in ("nei_component", "claim"):
                sens = entry["sensitivity_units"][scheme]
                assert sens["n_nei_clusters"] == expected_nei_units[scheme]
                assert set(sens["far_test"]) >= {
                    "band",
                    "band_count",
                    "mde_gap",
                    "p_value_one_sided",
                    "within_band",
                    "verified_le_alpha",
                }

    pac = result["gates"]["rr1_prod"]["pac_ltt"]
    # primary NEI units are the "component" units: {n1,n2}, {n3,n4}, {n5}, {n6} -> 4
    assert pac["primary"]["n_nei_clusters"] == 4
    assert pac["primary"]["nei_cluster_false"] == 0
    assert pac["far_test"]["within_band"] is True
    assert set(pac["far_test"]) >= {
        "band",
        "band_count",
        "mde_gap",
        "p_value_one_sided",
        "within_band",
        "verified_le_alpha",
    }
    # excluding the 1 DISPUTED claim leaves 7 answerable claims
    assert pac["excluding_disputed"]["n_answerable"] == 7
    assert pac["primary"]["n_answerable"] == 8

    # bootstrap keys
    assert set(result["bootstrap"]) == {f"{a}_minus_{b}" for a, b in BOOTSTRAP_COMPARISONS}
    ci = result["bootstrap"]["rr1_prod_minus_rerank"]["intervals"]["0.975"]
    assert ci == pytest.approx([0.5, 0.5])

    # verdict: S1 (k=0 <= band), S2 (lower CI 0.5 > 0), S3 (coverage 1.0 >= 10% and within
    # 5 pts of rerank coverage 0) -> CONFIRMED by both co-primary gates
    verdict = result["verdict"]
    assert verdict["verdict"] == "CONFIRMED"
    assert set(verdict["confirmed_gates"]) == {"rr1_prod", "rr1_nli"}
    assert verdict["per_gate"]["rr1_prod"]["S1"] is True
    assert verdict["per_gate"]["rr1_prod"]["S2"] is True
    assert verdict["per_gate"]["rr1_prod"]["S3"] is True

    # counts and power
    counts = result["counts"]
    assert counts["n_claims"] == 14
    assert counts["n_answerable"] == 8
    assert counts["n_nei"] == 6
    assert counts["n_disputed"] == 1
    assert counts["n_nei_units_component"] == 4
    assert counts["n_nei_units_nei_component"] == 5
    assert counts["n_nei_units_claim"] == 6
    assert set(result["power"]) == {"component", "nei_component", "claim"}
    assert set(result["power"]["component"]) == {"min_detectable_far", "cp_verified_max_false"}

    # claim scores are complete and sorted
    for g in ALL_GATES:
        cs = result["claim_scores"][g]
        assert list(cs["scores"]) == sorted(ids)
        assert list(cs["winning_doc"]) == sorted(ids)


def test_analyze_experiment_refuted_when_all_nei_above_thresholds() -> None:
    claims = _synthetic_claims()
    ids = [c.claim_id for c in claims]
    answerable = {c.claim_id for c in claims if c.answerable}
    # every NEI claim scores 1.0 -> above every frozen threshold -> all 4 component NEI
    # units false (band_count is 1 for n = 4)
    gates = {
        g: _gate_scores(ids, answerable, 0.9, 1.0, with_nli=g in ("rr1_prod", "rr1_nli"))
        for g in ALL_GATES
    }
    result = _analyze(claims, gates)
    for g in ALL_GATES:
        pac = result["gates"][g]["pac_ltt"]
        assert pac["primary"]["nei_cluster_false"] == 4
        assert pac["far_test"]["within_band"] is False
    verdict = result["verdict"]
    assert verdict["verdict"] == "REFUTED"
    assert verdict["confirmed_gates"] == []
    assert all(pg["refuted"] is True for pg in verdict["per_gate"].values())


def test_frozen_thresholds_match_experiment_d_artifact() -> None:
    artifact = Path(__file__).resolve().parent.parent / "artifacts" / "experiment_d_nli.json"
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    checked = verify_frozen_thresholds(payload, FROZEN_THRESHOLDS)
    assert checked == FROZEN_THRESHOLDS
