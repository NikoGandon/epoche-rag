"""Disk cache for cross-encoder scores keyed by (query_id, doc_id) pairs.

Unlike :mod:`evals.score_cache` (per-query candidate lists tied to one index and
retrieval config), this cache is tied to the *pair* level and to the COMPLETE
corpus hash, because the texts of a document are identical across the
``scifact_full`` and ``scifact_abstention`` indexes: a pair score computed on one
index is reusable on the other.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

from pydantic import ValidationError

from epoche.schemas import StrictModel
from evals.score_cache import BatchPairScorer


class PairCacheKey(StrictModel):
    """Cache invalidation key tying pair scores to the exact model, device, and corpus."""

    model_name: str
    model_revision: str
    device: str
    dtype: str
    max_length: int
    corpus_sha256: str  # SHA-256 of the COMPLETE corpus (data/scifact/corpus.jsonl)


def _slugify_model(model_name: str) -> str:
    short = model_name.split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", short).strip("_") or "model"


def pair_cache_key_digest(key: PairCacheKey) -> str:
    """Return a deterministic 12-hex-char digest of ``key``."""
    canonical = json.dumps(key.model_dump(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:12]


def pair_cache_path_for(cache_dir: Path, key: PairCacheKey) -> Path:
    """Return ``pairs__<model slug>__<12-hex digest>.json`` inside ``cache_dir``."""
    return cache_dir / f"pairs__{_slugify_model(key.model_name)}__{pair_cache_key_digest(key)}.json"


def load_pair_cache(path: Path, key: PairCacheKey) -> dict[str, dict[str, float]]:
    """Load ``{qid: {doc_id: score}}``; ignore the file (with a message) if the key differs."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        stored_key = PairCacheKey.model_validate(raw["cache_key"])
    except (KeyError, ValidationError) as exc:
        print(f"[pair_cache] ignoring {path.name}: unreadable cache key ({exc})")
        return {}
    if stored_key != key:
        print(f"[pair_cache] ignoring {path.name}: cache key mismatch")
        return {}
    scores_raw = raw.get("scores", {})
    return {
        str(qid): {str(doc_id): float(score) for doc_id, score in per_qid.items()}
        for qid, per_qid in scores_raw.items()
    }


def save_pair_cache(
    path: Path,
    key: PairCacheKey,
    scores: Mapping[str, Mapping[str, float]],
) -> None:
    """Atomically persist pair scores (``.tmp`` + ``os.replace``) as sorted strict JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_key": key.model_dump(),
        "scores": {qid: dict(scores[qid]) for qid in sorted(scores)},
    }
    serialized = json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def score_missing_pairs(
    scorer: BatchPairScorer,
    pairs_needed: Mapping[str, Collection[str]],
    cache: dict[str, dict[str, float]],
    texts: tuple[Mapping[str, str], Mapping[str, str]],
    chunk_size: int = 2000,
    on_chunk: Callable[[int, int], None] | None = None,
) -> int:
    """Score only the (qid, doc_id) pairs absent from ``cache``, in chunks.

    ``texts`` is ``(query_texts, doc_texts)``: ``query_texts[qid]`` is the raw query
    and ``doc_texts[doc_id]`` the candidate text (``_format_candidate_text``).
    Missing pairs are sent to ``scorer.predict_pairs`` in chunks of at most
    ``chunk_size`` pairs; after each chunk the cache is updated in place and the
    optional ``on_chunk(done, total)`` callback is invoked with the number of pairs
    computed so far and the total number of missing pairs. ``cache`` is updated in
    place; the number of pairs actually computed is returned.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    query_texts, doc_texts = texts
    missing: list[tuple[str, str]] = []
    for qid in sorted(pairs_needed):
        have = cache.get(qid, {})
        for doc_id in sorted(pairs_needed[qid]):
            if doc_id not in have:
                missing.append((qid, doc_id))
    total = len(missing)
    if not missing:
        return 0
    computed = 0
    for start in range(0, total, chunk_size):
        chunk = missing[start : start + chunk_size]
        batch = [(query_texts[qid], doc_texts[doc_id]) for qid, doc_id in chunk]
        scores = scorer.predict_pairs(batch)
        if len(scores) != len(chunk):
            raise ValueError(
                f"scorer returned {len(scores)} scores for {len(chunk)} missing pairs"
            )
        for (qid, doc_id), score in zip(chunk, scores, strict=True):
            cache.setdefault(qid, {})[doc_id] = float(score)
        computed += len(chunk)
        if on_chunk is not None:
            on_chunk(computed, total)
    return computed


__all__: Sequence[str] = (
    "PairCacheKey",
    "load_pair_cache",
    "pair_cache_key_digest",
    "pair_cache_path_for",
    "save_pair_cache",
    "score_missing_pairs",
)
