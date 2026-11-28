"""Disk cache for cross-encoder reranking scores keyed by model, corpus hash, and top-k."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

from epoche.reranker import _format_candidate_text
from epoche.schemas import Document, ScoredDocument, StrictModel


class BatchPairScorer(Protocol):
    """Minimal protocol satisfied by CrossEncoderReranker (and test fakes)."""

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Score a batch of ``(query, passage)`` pairs."""
        ...


class ScoreCacheKey(StrictModel):
    """Cache invalidation key tying rerank scores to exact model, corpus, and candidate config."""

    model_name: str
    corpus_hash: str
    index_name: str
    top_k: int
    embedding_model: str
    retrieval_candidates: int
    rrf_k: int


class ScoreCacheMetadata(StrictModel):
    """Runtime provenance recorded alongside cached rerank scores."""

    device: str | None = None
    dtype: str | None = None
    hf_revision: str | None = None


class RerankScoreCachePayload(StrictModel):
    """Serialized JSON structure stored in ``artifacts/score_cache/``."""

    cache_key: ScoreCacheKey
    metadata: ScoreCacheMetadata = ScoreCacheMetadata()
    scores_by_qid: dict[str, list[tuple[str, float]]]


def compute_corpus_hash(documents: Sequence[Document]) -> str:
    """Compute a deterministic SHA-256 hash over all corpus documents ordered by ``doc_id``."""
    hasher = hashlib.sha256()
    for doc in sorted(documents, key=lambda d: d.doc_id):
        hasher.update(doc.doc_id.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(doc.title.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(doc.text.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def cache_key_digest(key: ScoreCacheKey) -> str:
    """Return a short deterministic 12-hex-char digest of ``key``."""
    canonical = json.dumps(key.model_dump(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:12]


def _slugify_model(model_name: str) -> str:
    short = model_name.split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", short).strip("_") or "model"


def cache_path_for(cache_dir: Path, key: ScoreCacheKey) -> Path:
    """Return a collision-free cache file path incorporating a short key digest."""
    slug = _slugify_model(key.model_name)
    digest = cache_key_digest(key)
    return cache_dir / f"{key.index_name}__{slug}__top{key.top_k}__{digest}.json"


def extract_scorer_metadata(scorer: object) -> ScoreCacheMetadata:
    """Best-effort extraction of device, torch dtype, and HF commit SHA from a scorer."""
    device_raw = getattr(scorer, "device", None)
    device = str(device_raw) if device_raw is not None else None

    dtype: str | None = None
    hf_revision: str | None = None

    inner_ce = getattr(scorer, "_model", None)
    hf_model = getattr(inner_ce, "model", None) if inner_ce is not None else None
    if hf_model is not None:
        params_fn = getattr(hf_model, "parameters", None)
        if callable(params_fn):
            first_param = next(iter(params_fn()), None)
            if first_param is not None:
                dtype_attr = getattr(first_param, "dtype", None)
                if dtype_attr is not None:
                    dtype = str(dtype_attr)
        config = getattr(hf_model, "config", None)
        if config is not None:
            commit_hash = getattr(config, "_commit_hash", None)
            if isinstance(commit_hash, str) and commit_hash:
                hf_revision = commit_hash

    return ScoreCacheMetadata(device=device, dtype=dtype, hf_revision=hf_revision)


def load_score_cache(
    path: Path,
    expected_key: ScoreCacheKey,
) -> tuple[dict[str, list[tuple[str, float]]], ScoreCacheMetadata]:
    """Load cached per-query ``(doc_id, score)`` pairs + metadata if key matches."""
    if not path.exists():
        return {}, ScoreCacheMetadata()
    raw = json.loads(path.read_text(encoding="utf-8"))
    payload = RerankScoreCachePayload.model_validate(raw)
    if payload.cache_key != expected_key:
        return {}, ScoreCacheMetadata()
    scores = {
        qid: [(str(doc_id), float(score)) for doc_id, score in pairs]
        for qid, pairs in payload.scores_by_qid.items()
    }
    return scores, payload.metadata


def save_score_cache(
    path: Path,
    key: ScoreCacheKey,
    scores_by_qid: Mapping[str, Sequence[tuple[str, float]]],
    *,
    metadata: ScoreCacheMetadata | None = None,
) -> None:
    """Atomically persist rerank scores to disk via a temporary file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = {
        qid: [(doc_id, float(score)) for doc_id, score in scores_by_qid[qid]]
        for qid in sorted(scores_by_qid)
    }
    payload = RerankScoreCachePayload(
        cache_key=key,
        metadata=metadata or ScoreCacheMetadata(),
        scores_by_qid=ordered,
    )
    serialized = json.dumps(payload.model_dump(), separators=(",", ":"), sort_keys=True) + "\n"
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


def _rehydrate_scored(
    candidates: Sequence[ScoredDocument],
    score_pairs: Sequence[tuple[str, float]],
) -> list[ScoredDocument]:
    by_id = {doc.doc_id: doc for doc in candidates}
    scored = [
        ScoredDocument(
            doc_id=doc_id,
            score=float(score),
            title=by_id[doc_id].title,
            text=by_id[doc_id].text,
        )
        for doc_id, score in score_pairs
    ]
    scored.sort(key=lambda d: (-d.score, d.doc_id))
    return scored


def score_with_cache(
    *,
    qids: Sequence[str],
    queries: Mapping[str, str],
    candidates_by_qid: Mapping[str, Sequence[ScoredDocument]],
    cache_path: Path,
    cache_key: ScoreCacheKey,
    scorer_factory: Callable[[], BatchPairScorer],
    chunk_size: int = 100,
    verbose_label: str | None = None,
) -> dict[str, list[ScoredDocument]]:
    """Return reranked lists per query, loading hits from disk and scoring only misses.

    ``scorer_factory`` is called lazily only if at least one requested query is missing
    from the cache (or has a different candidate doc_id set). Newly computed scores are
    merged and atomically persisted after each chunk.
    """
    cached, metadata = load_score_cache(cache_path, cache_key)
    results: dict[str, list[ScoredDocument]] = {}
    missing_qids: list[str] = []

    for qid in qids:
        cands = candidates_by_qid[qid]
        cand_ids = {d.doc_id for d in cands}
        entry = cached.get(qid)
        if entry is not None and {doc_id for doc_id, _ in entry} == cand_ids:
            results[qid] = _rehydrate_scored(cands, entry)
        else:
            missing_qids.append(qid)

    if missing_qids:
        scorer = scorer_factory()
        scorer_meta = extract_scorer_metadata(scorer)
        merged_meta = ScoreCacheMetadata(
            device=scorer_meta.device or metadata.device,
            dtype=scorer_meta.dtype or metadata.dtype,
            hf_revision=scorer_meta.hf_revision or metadata.hf_revision,
        )
        total = len(missing_qids)
        for start in range(0, total, chunk_size):
            batch_qids = missing_qids[start : start + chunk_size]
            all_pairs: list[tuple[str, str]] = []
            slices: list[tuple[str, int, int]] = []
            for qid in batch_qids:
                cands = candidates_by_qid[qid]
                s_idx = len(all_pairs)
                qtext = queries[qid]
                for doc in cands:
                    all_pairs.append((qtext, _format_candidate_text(doc)))
                slices.append((qid, s_idx, len(all_pairs)))

            all_scores = scorer.predict_pairs(all_pairs)
            for qid, s_idx, e_idx in slices:
                cands = candidates_by_qid[qid]
                scores = all_scores[s_idx:e_idx]
                pairs = [
                    (doc.doc_id, float(score))
                    for doc, score in zip(cands, scores, strict=True)
                ]
                pairs.sort(key=lambda item: (-item[1], item[0]))
                cached[qid] = pairs
                results[qid] = _rehydrate_scored(cands, pairs)

            if verbose_label is not None:
                print(
                    f"  [rerank {verbose_label}] {min(start + chunk_size, total)}/{total} "
                    "cache misses scored",
                    flush=True,
                )
            save_score_cache(cache_path, cache_key, cached, metadata=merged_meta)

    return results
