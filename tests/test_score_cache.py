"""Unit tests for the cross-encoder disk score cache (evals/score_cache.py)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from epoche.schemas import Document, ScoredDocument
from evals.score_cache import (
    ScoreCacheKey,
    cache_key_digest,
    cache_path_for,
    compute_corpus_hash,
    load_score_cache,
    score_with_cache,
)


class _CountingScorer:
    def __init__(self) -> None:
        self.calls = 0
        self.device = "mps"
        self._model = SimpleNamespace(
            model=SimpleNamespace(
                parameters=lambda: iter([SimpleNamespace(dtype="torch.float32")]),
                config=SimpleNamespace(_commit_hash="deadbeef123456"),
            )
        )

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.calls += 1
        return [float(len(q) + len(p)) / 100.0 for q, p in pairs]


def _make_key(
    corpus_hash: str,
    *,
    model: str = "BAAI/bge-reranker-base",
    top_k: int = 20,
) -> ScoreCacheKey:
    return ScoreCacheKey(
        model_name=model,
        corpus_hash=corpus_hash,
        index_name="scifact_abstention",
        top_k=top_k,
        embedding_model="BAAI/bge-small-en-v1.5",
        retrieval_candidates=100,
        rrf_k=60,
    )


def test_score_cache_hit_metadata_atomic_and_collision_free(tmp_path: Path) -> None:
    docs = [
        Document(doc_id="d1", title="T1", text="Alpha beta"),
        Document(doc_id="d2", title="T2", text="Gamma delta epsilon"),
    ]
    h1 = compute_corpus_hash(docs)
    assert h1 == compute_corpus_hash(list(reversed(docs)))  # order-independent

    key = _make_key(h1)
    path = cache_path_for(tmp_path, key)
    assert cache_key_digest(key) in path.name

    # Different keys must produce distinct filenames so they never overwrite each other
    changed_hash = compute_corpus_hash([*docs, Document(doc_id="d3", title="T3", text="Zeta")])
    assert cache_path_for(tmp_path, _make_key(changed_hash)) != path
    assert cache_path_for(tmp_path, _make_key(h1, top_k=10)) != path

    queries = {"q1": "alpha", "q2": "gamma"}
    cands = {
        "q1": [
            ScoredDocument(doc_id="d1", score=0.5, title="T1", text="Alpha beta"),
            ScoredDocument(doc_id="d2", score=0.4, title="T2", text="Gamma delta epsilon"),
        ],
        "q2": [
            ScoredDocument(doc_id="d2", score=0.6, title="T2", text="Gamma delta epsilon"),
        ],
    }

    scorer = _CountingScorer()
    first = score_with_cache(
        qids=["q1", "q2"],
        queries=queries,
        candidates_by_qid=cands,
        cache_path=path,
        cache_key=key,
        scorer_factory=lambda: scorer,
    )
    assert scorer.calls == 1
    assert path.exists()
    # No leftover .tmp files after atomic os.replace
    assert list(tmp_path.glob("*.tmp")) == []

    # Payload records device, dtype, and HF revision
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["metadata"] == {
        "device": "mps",
        "dtype": "torch.float32",
        "hf_revision": "deadbeef123456",
    }

    # Second call with identical key must NOT invoke scorer_factory at all
    def _must_not_load() -> _CountingScorer:
        raise AssertionError("scorer_factory should not be called on full cache hit")

    second = score_with_cache(
        qids=["q1", "q2"],
        queries=queries,
        candidates_by_qid=cands,
        cache_path=path,
        cache_key=key,
        scorer_factory=_must_not_load,
    )
    assert second == first
    assert second["q1"][0].title == "T2"

    # Key mismatch on same path must invalidate safely
    assert load_score_cache(path, _make_key(changed_hash))[0] == {}
    assert load_score_cache(path, _make_key(h1, top_k=10))[0] == {}
    assert load_score_cache(path, _make_key(h1, model="other/model"))[0] == {}

    # Partial miss (new query q3) scores only q3 and preserves q1, q2
    queries_ext = {**queries, "q3": "delta"}
    cands_ext = {**cands, "q3": [cands["q1"][0]]}
    scorer2 = _CountingScorer()
    third = score_with_cache(
        qids=["q1", "q2", "q3"],
        queries=queries_ext,
        candidates_by_qid=cands_ext,
        cache_path=path,
        cache_key=key,
        scorer_factory=lambda: scorer2,
    )
    assert scorer2.calls == 1
    assert third["q1"] == first["q1"]
    assert third["q3"][0].score == pytest.approx((len("delta") + len("T1\nAlpha beta")) / 100.0)
