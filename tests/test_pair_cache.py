"""Unit tests for the (query_id, doc_id) pair score cache (evals/pair_cache.py)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from evals.pair_cache import (
    PairCacheKey,
    load_pair_cache,
    pair_cache_key_digest,
    pair_cache_path_for,
    save_pair_cache,
    score_missing_pairs,
)


class _CountingScorer:
    """Fake BatchPairScorer that counts calls and records the pairs it received."""

    def __init__(self) -> None:
        self.calls = 0
        self.seen: list[tuple[str, str]] = []

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.calls += 1
        self.seen.extend(pairs)
        return [float(len(q) + len(p)) for q, p in pairs]


class _BadLengthScorer:
    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [0.0]


class _BatchSizeScorer:
    """Fake scorer recording the size of every predict_pairs batch."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.batch_sizes.append(len(pairs))
        return [float(i) for i, _ in enumerate(pairs)]


def _key(
    *,
    model_revision: str = "rev111",
    device: str = "cpu",
    corpus_sha256: str = "ab" * 32,
) -> PairCacheKey:
    return PairCacheKey(
        model_name="BAAI/bge-reranker-base",
        model_revision=model_revision,
        device=device,
        dtype="float32",
        max_length=512,
        corpus_sha256=corpus_sha256,
    )


def test_pair_cache_path_naming_and_digest(tmp_path: Path) -> None:
    key = _key()
    digest = pair_cache_key_digest(key)
    assert re.fullmatch(r"[0-9a-f]{12}", digest)
    path = pair_cache_path_for(tmp_path, key)
    assert path.name == f"pairs__bge-reranker-base__{digest}.json"
    assert path.parent == tmp_path
    # Different key -> different file (no collision)
    assert pair_cache_path_for(tmp_path, _key(model_revision="rev222")) != path
    assert pair_cache_path_for(tmp_path, _key(device="mps")) != path
    assert pair_cache_path_for(tmp_path, _key(corpus_sha256="cd" * 32)) != path


def test_pair_cache_save_load_roundtrip_sorted_and_atomic(tmp_path: Path) -> None:
    key = _key()
    path = pair_cache_path_for(tmp_path, key)
    scores = {
        "q2": {"d9": 0.9, "d1": 0.1},
        "q1": {"d5": 0.5, "d2": 0.2, "d3": 0.3},
    }
    save_pair_cache(path, key, scores)
    assert path.exists()
    # Atomic write leaves no .tmp behind
    assert list(tmp_path.glob("*.tmp")) == []

    # JSON is sorted (stable diffs) and contains cache_key + scores
    raw_text = path.read_text(encoding="utf-8")
    raw = json.loads(raw_text)
    assert set(raw) == {"cache_key", "scores"}
    assert raw["cache_key"] == key.model_dump()
    assert raw_text == json.dumps(raw, sort_keys=True, allow_nan=False) + "\n"

    loaded = load_pair_cache(path, key)
    assert loaded == scores
    # Missing file -> empty cache
    assert load_pair_cache(tmp_path / "nope.json", key) == {}


def test_pair_cache_ignores_key_mismatch_with_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key = _key()
    path = pair_cache_path_for(tmp_path, key)
    save_pair_cache(path, key, {"q1": {"d1": 0.5}})

    other = _key(model_revision="rev999")
    assert load_pair_cache(path, other) == {}
    assert "ignoring" in capsys.readouterr().out

    # Corrupt payload (unreadable cache_key) is also ignored safely
    path.write_text(json.dumps({"cache_key": 42, "scores": {}}), encoding="utf-8")
    assert load_pair_cache(path, key) == {}
    assert "ignoring" in capsys.readouterr().out


def test_save_pair_cache_rejects_non_finite_scores(tmp_path: Path) -> None:
    key = _key()
    path = pair_cache_path_for(tmp_path, key)
    with pytest.raises(ValueError):
        save_pair_cache(path, key, {"q1": {"d1": math.inf}})
    assert not path.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_score_missing_pairs_computes_only_missing_in_one_call() -> None:
    cache: dict[str, dict[str, float]] = {"q1": {"d1": 0.5}}
    pairs_needed = {"q1": {"d1", "d2"}, "q2": {"d3"}}
    query_texts = {"q1": "query one", "q2": "query two"}
    doc_texts = {"d1": "text d1", "d2": "text d2", "d3": "text d3"}

    scorer = _CountingScorer()
    computed = score_missing_pairs(
        scorer, pairs_needed, cache, (query_texts, doc_texts)
    )
    # Only the 2 missing pairs were sent, in one batched call, in sorted order
    assert computed == 2
    assert scorer.calls == 1
    assert scorer.seen == [("query one", "text d2"), ("query two", "text d3")]
    # Cache updated in place; pre-existing entry untouched
    assert cache["q1"]["d1"] == 0.5
    assert cache["q1"]["d2"] == pytest.approx(len("query one") + len("text d2"))
    assert cache["q2"]["d3"] == pytest.approx(len("query two") + len("text d3"))

    # Second call: everything cached -> no scorer call, 0 computed
    computed_again = score_missing_pairs(
        scorer, pairs_needed, cache, (query_texts, doc_texts)
    )
    assert computed_again == 0
    assert scorer.calls == 1


def test_score_missing_pairs_validates_scorer_output_length() -> None:
    cache: dict[str, dict[str, float]] = {}
    pairs_needed = {"q1": {"d1", "d2"}}
    texts = ({"q1": "q"}, {"d1": "a", "d2": "b"})
    with pytest.raises(ValueError, match="missing pairs"):
        score_missing_pairs(_BadLengthScorer(), pairs_needed, cache, texts)


def test_score_missing_pairs_chunks_and_calls_on_chunk() -> None:
    pairs_needed = {f"q{i}": {f"d{i}", f"e{i}"} for i in range(3)}  # 6 missing pairs
    query_texts = {f"q{i}": f"query {i}" for i in range(3)}
    doc_texts = {d: f"text {d}" for i in range(3) for d in (f"d{i}", f"e{i}")}
    texts = (query_texts, doc_texts)

    # chunk_size=2 -> three batches of 2, callback after each with (done, total)
    cache: dict[str, dict[str, float]] = {}
    scorer = _BatchSizeScorer()
    progress: list[tuple[int, int]] = []
    computed = score_missing_pairs(
        scorer,
        pairs_needed,
        cache,
        texts,
        chunk_size=2,
        on_chunk=lambda done, total: progress.append((done, total)),
    )
    assert computed == 6
    assert scorer.batch_sizes == [2, 2, 2]
    assert progress == [(2, 6), (4, 6), (6, 6)]
    assert {qid: sorted(cache[qid]) for qid in cache} == {
        "q0": ["d0", "e0"],
        "q1": ["d1", "e1"],
        "q2": ["d2", "e2"],
    }

    # chunk_size larger than the missing set -> one batch, one callback
    cache_big: dict[str, dict[str, float]] = {}
    scorer_big = _BatchSizeScorer()
    progress_big: list[tuple[int, int]] = []
    computed_big = score_missing_pairs(
        scorer_big,
        pairs_needed,
        cache_big,
        texts,
        chunk_size=2000,
        on_chunk=lambda done, total: progress_big.append((done, total)),
    )
    assert computed_big == 6
    assert scorer_big.batch_sizes == [6]
    assert progress_big == [(6, 6)]

    # Everything already cached -> no scorer call, no callback
    scorer_cached = _BatchSizeScorer()
    progress_cached: list[tuple[int, int]] = []
    computed_cached = score_missing_pairs(
        scorer_cached,
        pairs_needed,
        cache_big,
        texts,
        chunk_size=2,
        on_chunk=lambda done, total: progress_cached.append((done, total)),
    )
    assert computed_cached == 0
    assert scorer_cached.batch_sizes == []
    assert progress_cached == []

    # No callback provided -> still chunked, no crash
    cache_nc: dict[str, dict[str, float]] = {}
    scorer_nc = _BatchSizeScorer()
    computed_nc = score_missing_pairs(scorer_nc, pairs_needed, cache_nc, texts, chunk_size=4)
    assert computed_nc == 6
    assert scorer_nc.batch_sizes == [4, 2]

    # Invalid chunk size
    with pytest.raises(ValueError, match="chunk_size"):
        score_missing_pairs(_BatchSizeScorer(), pairs_needed, {}, texts, chunk_size=0)
