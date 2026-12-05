"""Unit tests for the 3-class NLI pair disk cache."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from epoche.nli import NliScore, verify_candidate_passages
from epoche.schemas import ScoredDocument
from evals.nli_pair_cache import (
    NliTriplet,
    load_nli_pair_cache,
    nli_pair_cache_path_for,
    save_nli_pair_cache,
    score_missing_nli_pairs,
    triplet_to_nli_score,
)
from evals.pair_cache import PairCacheKey


class _CountingNliVerifier:
    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NliScore]:
        self.calls.append(list(pairs))
        out: list[NliScore] = []
        for premise, hypothesis in pairs:
            # Verify premise comes first (contains "DOC:"), hypothesis second ("CLAIM:")
            assert premise.startswith("DOC:")
            assert hypothesis.startswith("CLAIM:")
            out.append(NliScore(entailment=0.7, neutral=0.2, contradiction=0.1))
        return out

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


def _key(revision: str = "rev1") -> PairCacheKey:
    return PairCacheKey(
        model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        model_revision=revision,
        device="cpu",
        dtype="float32",
        max_length=512,
        corpus_sha256="ab" * 32,
    )


def test_nli_pair_cache_roundtrip_and_key_mismatch(tmp_path: Path) -> None:
    key = _key()
    path = nli_pair_cache_path_for(tmp_path, key)
    scores: dict[str, dict[str, NliTriplet]] = {
        "q1": {"d1": (0.8, 0.1, 0.1), "d2": (0.1, 0.85, 0.05)}
    }
    save_nli_pair_cache(path, key, scores)

    loaded = load_nli_pair_cache(path, key)
    assert loaded["q1"]["d1"] == pytest.approx((0.8, 0.1, 0.1))
    assert triplet_to_nli_score(loaded["q1"]["d2"]).answerability == pytest.approx(0.15)

    # Mismatched key -> ignored (empty dict)
    assert load_nli_pair_cache(path, _key(revision="rev2")) == {}


def test_score_missing_nli_pairs_resumes_and_orders_premise_hypothesis() -> None:
    verifier = _CountingNliVerifier()
    cache: dict[str, dict[str, NliTriplet]] = {"q1": {"d1": (0.9, 0.05, 0.05)}}
    needed = {"q1": ["d1", "d2"], "q2": ["d1", "d2"]}
    claim_texts = {"q1": "CLAIM:1", "q2": "CLAIM:2"}
    doc_texts = {"d1": "DOC:1", "d2": "DOC:2"}
    progress: list[tuple[int, int]] = []

    computed = score_missing_nli_pairs(
        verifier,
        needed,
        cache,
        (claim_texts, doc_texts),
        chunk_size=2,
        on_chunk=lambda done, total: progress.append((done, total)),
    )
    assert computed == 3
    assert progress == [(2, 3), (3, 3)]
    assert len(verifier.calls) == 2
    # Cached pair (q1, d1) untouched
    assert cache["q1"]["d1"] == pytest.approx((0.9, 0.05, 0.05))
    assert cache["q2"]["d2"] == pytest.approx((0.7, 0.2, 0.1))
    # Re-running scores nothing
    assert score_missing_nli_pairs(verifier, needed, cache, (claim_texts, doc_texts)) == 0
