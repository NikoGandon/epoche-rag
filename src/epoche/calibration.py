"""Calibration manifest pinning the abstention threshold to the exact served configuration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from epoche.config import Settings
from epoche.schemas import Document, GuaranteeType, QueryProfile, StrictModel


class CalibrationManifest(StrictModel):
    """Frozen record of the corpus / models / device a gate threshold was calibrated with."""

    schema_version: Literal[1] = 1
    profile: QueryProfile
    gate: str  # e.g. "dense_cosine_top1", "bge_reranker_base_top1"
    threshold: float = Field(allow_inf_nan=False)
    guarantee: GuaranteeType
    alpha: float = Field(gt=0.0, lt=1.0)
    delta: float | None = Field(default=None, gt=0.0, lt=1.0)
    calibration_unit: str  # "cluster" | "query"
    n_units: int = Field(ge=1)
    false_answers: int = Field(ge=0)
    protocol: str  # free-form identifier, e.g. "loco_virtual_v1"
    index_name: str
    corpus_sha256: str
    embedding_model: str
    embedding_model_revision: str
    reranker_model: str | None
    reranker_model_revision: str | None
    inference_device: str
    exact_dense_search: bool
    rrf_k: int
    retrieval_candidates: int
    rerank_candidates: int

    @model_validator(mode="after")
    def _pac_requires_delta(self) -> CalibrationManifest:
        if self.guarantee == GuaranteeType.PAC_LTT and self.delta is None:
            raise ValueError("delta is required when guarantee is 'pac_ltt'")
        return self


def compute_corpus_sha256(documents: Sequence[Document]) -> str:
    """SHA-256 over documents sorted by ``doc_id`` (id, NUL, title, NUL, text, LF per doc)."""
    hasher = hashlib.sha256()
    for doc in sorted(documents, key=lambda d: d.doc_id):
        hasher.update(doc.doc_id.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(doc.title.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(doc.text.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def load_manifest(path: Path) -> CalibrationManifest:
    """Load and validate a calibration manifest from a JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return CalibrationManifest.model_validate(raw)


class CalibrationMismatchError(RuntimeError):
    """Raised when a calibration manifest disagrees with the served configuration."""


def _plain(value: object) -> object:
    """Render StrEnum members as their plain value for readable mismatch messages."""
    if isinstance(value, StrEnum):
        return value.value
    return value


def verify_manifest(
    manifest: CalibrationManifest,
    *,
    settings: Settings,
    corpus_sha256: str,
) -> None:
    """Raise ``CalibrationMismatchError`` listing every field that differs from served settings.

    Reranker fields are only compared when the manifest profile is ``rerank``.
    """
    checks: list[tuple[str, object, object]] = [
        ("profile", manifest.profile, settings.query_profile),
        ("index_name", manifest.index_name, settings.default_index_name),
        ("corpus_sha256", manifest.corpus_sha256, corpus_sha256),
        ("embedding_model", manifest.embedding_model, settings.embedding_model),
        (
            "embedding_model_revision",
            manifest.embedding_model_revision,
            settings.embedding_model_revision,
        ),
        ("inference_device", manifest.inference_device, settings.inference_device),
        ("exact_dense_search", manifest.exact_dense_search, settings.exact_dense_search),
        ("rrf_k", manifest.rrf_k, settings.rrf_k),
        ("retrieval_candidates", manifest.retrieval_candidates, settings.retrieval_candidates),
        ("rerank_candidates", manifest.rerank_candidates, settings.rerank_candidates),
    ]
    if manifest.profile == QueryProfile.RERANK:
        checks.append(("reranker_model", manifest.reranker_model, settings.reranker_model))
        checks.append(
            (
                "reranker_model_revision",
                manifest.reranker_model_revision,
                settings.reranker_model_revision,
            )
        )

    mismatches = [
        f"{field}: manifeste={_plain(manifest_value)!r} servi={_plain(served_value)!r}"
        for field, manifest_value, served_value in checks
        if manifest_value != served_value
    ]
    if mismatches:
        details = "\n".join(f"  {line}" for line in mismatches)
        raise CalibrationMismatchError(
            "Calibration manifest does not match the served configuration "
            f"({len(mismatches)} field(s) differ):\n{details}"
        )
