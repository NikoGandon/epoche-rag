"""Disk cache for 3-class NLI scores keyed by (query_id, doc_id) pairs.

Stores ``[entailment, neutral, contradiction]`` per ``(qid, doc_id)`` so that
multiple scalar scoring rules (``1 - neutral``, ``max(entail, contradict)``) and
directional veracity metrics (``SUPPORTS`` vs ``REFUTES``) can all be evaluated
from a single deterministic inference pass.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

from pydantic import ValidationError

from epoche.nli import NliScore, NliVerifier
from evals.pair_cache import PairCacheKey, _slugify_model, pair_cache_key_digest

NliTriplet = tuple[float, float, float]


def nli_pair_cache_path_for(cache_dir: Path, key: PairCacheKey) -> Path:
    """Return ``nli_pairs__<model slug>__<12-hex digest>.json`` inside ``cache_dir``."""
    return (
        cache_dir
        / f"nli_pairs__{_slugify_model(key.model_name)}__{pair_cache_key_digest(key)}.json"
    )


def load_nli_pair_cache(
    path: Path, key: PairCacheKey
) -> dict[str, dict[str, NliTriplet]]:
    """Load ``{qid: {doc_id: (entailment, neutral, contradiction)}}``; ignore on mismatch."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        stored_key = PairCacheKey.model_validate(raw["cache_key"])
    except (KeyError, ValidationError) as exc:
        print(f"[nli_pair_cache] ignoring {path.name}: unreadable cache key ({exc})")
        return {}
    if stored_key != key:
        print(f"[nli_pair_cache] ignoring {path.name}: cache key mismatch")
        return {}
    scores_raw = raw.get("scores", {})
    out: dict[str, dict[str, NliTriplet]] = {}
    for qid, per_qid in scores_raw.items():
        out[str(qid)] = {
            str(doc_id): (float(vals[0]), float(vals[1]), float(vals[2]))
            for doc_id, vals in per_qid.items()
        }
    return out


def save_nli_pair_cache(
    path: Path,
    key: PairCacheKey,
    scores: Mapping[str, Mapping[str, NliTriplet]],
) -> None:
    """Atomically persist 3-class NLI pair scores (``.tmp`` + ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_key": key.model_dump(),
        "scores": {
            qid: {
                did: [round(vals[0], 6), round(vals[1], 6), round(vals[2], 6)]
                for did, vals in sorted(scores[qid].items())
            }
            for qid in sorted(scores)
        },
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


def triplet_to_nli_score(vals: NliTriplet) -> NliScore:
    """Reconstruct an ``NliScore`` from a cached ``(entailment, neutral, contradiction)`` tuple."""
    return NliScore(entailment=vals[0], neutral=vals[1], contradiction=vals[2])


def score_missing_nli_pairs(
    verifier: NliVerifier,
    pairs_needed: Mapping[str, Collection[str]],
    cache: dict[str, dict[str, NliTriplet]],
    texts: tuple[Mapping[str, str], Mapping[str, str]],
    chunk_size: int = 1000,
    on_chunk: Callable[[int, int], None] | None = None,
) -> int:
    """Score only ``(qid, doc_id)`` pairs absent from ``cache``, passing ``(premise, hypothesis)``.

    ``texts`` is ``(claim_texts, doc_texts)``: ``doc_texts[doc_id]`` is passed as the NLI
    *premise* and ``claim_texts[qid]`` as the NLI *hypothesis*.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    claim_texts, doc_texts = texts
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
        # CRITICAL: NLI expects (premise=passage, hypothesis=claim)
        batch = [(doc_texts[doc_id], claim_texts[qid]) for qid, doc_id in chunk]
        scores = verifier.predict_pairs(batch)
        if len(scores) != len(chunk):
            raise ValueError(
                f"verifier returned {len(scores)} scores for {len(chunk)} missing pairs"
            )
        for (qid, doc_id), sc in zip(chunk, scores, strict=True):
            cache.setdefault(qid, {})[doc_id] = (
                sc.entailment,
                sc.neutral,
                sc.contradiction,
            )
        computed += len(chunk)
        if on_chunk is not None:
            on_chunk(computed, total)
    return computed


__all__: Sequence[str] = (
    "NliTriplet",
    "load_nli_pair_cache",
    "nli_pair_cache_path_for",
    "save_nli_pair_cache",
    "score_missing_nli_pairs",
    "triplet_to_nli_score",
)
