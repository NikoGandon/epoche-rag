"""Unit tests for the calibration manifest (load, verify, corpus hash)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from epoche.calibration import (
    CalibrationManifest,
    CalibrationMismatchError,
    compute_corpus_sha256,
    load_manifest,
    verify_manifest,
)
from epoche.config import Settings
from epoche.schemas import Document, QueryProfile
from evals.score_cache import compute_corpus_hash


def _coherent_manifest(
    settings: Settings,
    corpus_sha256: str = "ab" * 32,
    **overrides: Any,
) -> CalibrationManifest:
    """Build a manifest matching ``settings`` on every field ``verify_manifest`` compares."""
    is_rerank = settings.query_profile == QueryProfile.RERANK
    data: dict[str, Any] = {
        "profile": settings.query_profile,
        "gate": "bge_reranker_base_top1" if is_rerank else "dense_cosine_top1",
        "threshold": 0.42,
        "guarantee": "pac_ltt",
        "alpha": 0.05,
        "delta": 0.05,
        "calibration_unit": "cluster",
        "n_units": 172,
        "false_answers": 3,
        "protocol": "loco_virtual_v1",
        "index_name": settings.default_index_name,
        "corpus_sha256": corpus_sha256,
        "embedding_model": settings.embedding_model,
        "embedding_model_revision": settings.embedding_model_revision,
        "reranker_model": settings.reranker_model if is_rerank else None,
        "reranker_model_revision": settings.reranker_model_revision if is_rerank else None,
        "inference_device": settings.inference_device,
        "exact_dense_search": settings.exact_dense_search,
        "rrf_k": settings.rrf_k,
        "retrieval_candidates": settings.retrieval_candidates,
        "rerank_candidates": settings.rerank_candidates,
    }
    data.update(overrides)
    return CalibrationManifest(**data)


def test_load_manifest_round_trip(tmp_path: Path) -> None:
    settings = Settings()
    manifest = _coherent_manifest(settings)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest.model_dump(mode="json")), encoding="utf-8")

    loaded = load_manifest(path)
    assert loaded == manifest
    assert loaded.schema_version == 1
    assert loaded.profile == QueryProfile.FAST
    assert loaded.delta == pytest.approx(0.05)


def test_manifest_validation_constraints() -> None:
    settings = Settings()
    assert _coherent_manifest(settings, guarantee="marginal", delta=None).delta is None
    with pytest.raises(ValidationError, match="delta is required"):
        _coherent_manifest(settings, delta=None)
    with pytest.raises(ValidationError):
        _coherent_manifest(settings, threshold=float("nan"))
    with pytest.raises(ValidationError):
        _coherent_manifest(settings, alpha=1.5)
    with pytest.raises(ValidationError):
        _coherent_manifest(settings, delta=0.0)
    with pytest.raises(ValidationError):
        _coherent_manifest(settings, n_units=0)
    with pytest.raises(ValidationError):
        _coherent_manifest(settings, false_answers=-1)
    with pytest.raises(ValidationError):
        _coherent_manifest(settings, schema_version=2)
    with pytest.raises(ValidationError):
        _coherent_manifest(settings, guarantee="bogus")


def test_verify_manifest_ok_on_coherent_manifest() -> None:
    settings = Settings()
    manifest = _coherent_manifest(settings, corpus_sha256="cd" * 32)
    verify_manifest(manifest, settings=settings, corpus_sha256="cd" * 32)  # must not raise


def test_verify_manifest_lists_all_mismatched_fields() -> None:
    settings = Settings()
    manifest = _coherent_manifest(
        settings, index_name="other_index", inference_device="mps", rrf_k=7
    )
    with pytest.raises(CalibrationMismatchError) as exc_info:
        verify_manifest(manifest, settings=settings, corpus_sha256="ab" * 32)
    message = str(exc_info.value)
    assert "index_name" in message
    assert "inference_device" in message
    assert "rrf_k" in message
    assert "manifeste=" in message
    assert "servi=" in message
    # Fields that agree are not reported
    assert "embedding_model:" not in message
    assert "exact_dense_search:" not in message
    assert "retrieval_candidates:" not in message


def test_verify_manifest_detects_profile_and_corpus_mismatch() -> None:
    settings = Settings()
    manifest = _coherent_manifest(settings, profile=QueryProfile.RERANK)
    with pytest.raises(CalibrationMismatchError) as exc_info:
        verify_manifest(manifest, settings=settings, corpus_sha256="ff" * 32)
    message = str(exc_info.value)
    assert "profile" in message
    assert "corpus_sha256" in message


def test_verify_manifest_ignores_reranker_fields_in_fast_profile() -> None:
    settings = Settings(query_profile=QueryProfile.FAST)
    manifest = _coherent_manifest(
        settings,
        reranker_model="bogus/model",
        reranker_model_revision="deadbeef",
    )
    verify_manifest(manifest, settings=settings, corpus_sha256="ab" * 32)  # must not raise


def test_verify_manifest_compares_reranker_fields_in_rerank_profile() -> None:
    settings = Settings(query_profile=QueryProfile.RERANK)
    verify_manifest(_coherent_manifest(settings), settings=settings, corpus_sha256="ab" * 32)

    bad = _coherent_manifest(settings, reranker_model="bogus/model")
    with pytest.raises(CalibrationMismatchError) as exc_info:
        verify_manifest(bad, settings=settings, corpus_sha256="ab" * 32)
    assert "reranker_model" in str(exc_info.value)

    bad_rev = _coherent_manifest(settings, reranker_model_revision="deadbeef")
    with pytest.raises(CalibrationMismatchError) as exc_info:
        verify_manifest(bad_rev, settings=settings, corpus_sha256="ab" * 32)
    assert "reranker_model_revision" in str(exc_info.value)


def test_compute_corpus_sha256_is_order_independent_and_matches_reference() -> None:
    docs = [
        Document(doc_id="d2", title="T2", text="Gamma delta"),
        Document(doc_id="d1", title="T1", text="Alpha beta"),
        Document(doc_id="d3", title="", text="Epsilon"),
    ]
    digest = compute_corpus_sha256(docs)
    assert digest == compute_corpus_sha256(list(reversed(docs)))
    assert digest == compute_corpus_sha256([docs[1], docs[2], docs[0]])

    hasher = hashlib.sha256()
    for doc in sorted(docs, key=lambda d: d.doc_id):
        hasher.update(f"{doc.doc_id}\0{doc.title}\0{doc.text}\n".encode())
    assert digest == hasher.hexdigest()


def test_score_cache_corpus_hash_matches_calibration_hash() -> None:
    docs = [
        Document(doc_id="d1", title="T1", text="Alpha beta"),
        Document(doc_id="d2", title="T2", text="Gamma delta epsilon"),
    ]
    assert compute_corpus_hash(docs) == compute_corpus_sha256(docs)
    assert compute_corpus_hash(list(reversed(docs))) == compute_corpus_sha256(docs)


@pytest.mark.parametrize(
    ("filename", "profile"),
    [
        ("fast.pac_ltt.json", QueryProfile.FAST),
        ("fast.marginal.json", QueryProfile.FAST),
        ("rerank.pac_ltt.json", QueryProfile.RERANK),
        ("rerank.marginal.json", QueryProfile.RERANK),
    ],
)
def test_committed_manifests_match_default_settings(
    filename: str, profile: QueryProfile
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    manifest = load_manifest(repo_root / "calibration" / filename)
    settings = Settings(query_profile=profile)
    verify_manifest(manifest, settings=settings, corpus_sha256=manifest.corpus_sha256)
    if filename == "fast.pac_ltt.json":
        assert settings.fast_abstention_threshold == pytest.approx(manifest.threshold)
    elif filename == "rerank.pac_ltt.json":
        assert settings.abstention_threshold == pytest.approx(manifest.threshold)
