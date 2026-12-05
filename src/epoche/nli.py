"""Injectable NLI semantic verifier protocol and Hugging Face DeBERTa-v3 implementation.

Unlike retrieval and cross-encoder reranking scores — which measure topical relevance —
an NLI verifier scores whether a candidate passage (*premise*) **entails** (``SUPPORTS``),
**contradicts** (``REFUTES``), or provides **insufficient evidence** (``NEI`` / neutral)
for a declarative claim (*hypothesis*).
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from epoche.embeddings import resolve_device
from epoche.reranker import _format_candidate_text
from epoche.schemas import ScoredDocument, StrictModel

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEFAULT_NLI_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"


class NliLabel(StrEnum):
    """Three-way semantic verification label for a (passage, claim) pair."""

    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    NEI = "NEI"


class NliScore(StrictModel):
    """Calibrated softmax probabilities produced by a 3-class NLI verifier."""

    entailment: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)
    contradiction: float = Field(ge=0.0, le=1.0)

    @property
    def answerability(self) -> float:
        """Total decisive evidence probability ``1 - P(neutral)`` (= entailment + contradiction)."""
        return max(0.0, min(1.0, 1.0 - self.neutral))

    @property
    def max_decisive(self) -> float:
        """Strongest single-polarity evidence probability ``max(P(entail), P(contradict))``."""
        return max(self.entailment, self.contradiction)

    @property
    def label(self) -> NliLabel:
        """Argmax 3-way NLI label (ties break deterministically: SUPPORTS > REFUTES > NEI)."""
        if self.entailment >= self.contradiction and self.entailment >= self.neutral:
            return NliLabel.SUPPORTS
        if self.contradiction >= self.neutral:
            return NliLabel.REFUTES
        return NliLabel.NEI

    @property
    def verdict(self) -> NliLabel:
        """Directional verdict assuming the pair passed an abstention gate (SUPPORTS or REFUTES)."""
        return NliLabel.SUPPORTS if self.entailment >= self.contradiction else NliLabel.REFUTES


@runtime_checkable
class NliVerifier(Protocol):
    """Protocol for 3-class NLI verifiers (injectable with fakes in tests and CI)."""

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NliScore]:
        """Score ``(premise, hypothesis)`` pairs in batch and return one ``NliScore`` per pair."""
        ...

    def verify_candidates(
        self,
        claim: str,
        candidates: Sequence[ScoredDocument],
    ) -> list[tuple[ScoredDocument, NliScore]]:
        """Score each candidate passage as premise against ``claim`` as hypothesis."""
        ...

    def verify_with_timing(
        self,
        claim: str,
        candidates: Sequence[ScoredDocument],
    ) -> tuple[list[tuple[ScoredDocument, NliScore]], float]:
        """Verify candidate passages and return ``(scored_pairs, elapsed_ms)``."""
        ...


def resolve_nli_label_indices(id2label: Mapping[int | str, str]) -> tuple[int, int, int]:
    """Resolve ``(entailment_idx, neutral_idx, contradiction_idx)`` from HF ``config.id2label``.

    Handles varying case and naming conventions across NLI checkpoints (e.g.
    ``entailment`` / ``ENTAILMENT``, ``contradiction`` / ``CONTRADICTION``).
    Raises ``ValueError`` if any of the three classes cannot be uniquely identified.
    """
    entail_idx: int | None = None
    neutral_idx: int | None = None
    contra_idx: int | None = None

    for raw_key, raw_name in id2label.items():
        idx = int(raw_key)
        name = raw_name.strip().lower()
        if "entail" in name:
            if entail_idx is not None:
                raise ValueError(f"Ambiguous entailment labels in id2label: {dict(id2label)}")
            entail_idx = idx
        elif "neutral" in name:
            if neutral_idx is not None:
                raise ValueError(f"Ambiguous neutral labels in id2label: {dict(id2label)}")
            neutral_idx = idx
        elif "contradict" in name:
            if contra_idx is not None:
                raise ValueError(f"Ambiguous contradiction labels in id2label: {dict(id2label)}")
            contra_idx = idx

    if entail_idx is None or neutral_idx is None or contra_idx is None:
        raise ValueError(
            "Could not resolve (entailment, neutral, contradiction) from model id2label: "
            f"{dict(id2label)}"
        )
    return entail_idx, neutral_idx, contra_idx


def verify_candidate_passages(
    verifier: NliVerifier,
    claim: str,
    candidates: Sequence[ScoredDocument],
) -> list[tuple[ScoredDocument, NliScore]]:
    """Shared candidate-formatting and verification helper for NLI verifiers."""
    if not candidates:
        return []
    pairs = [(_format_candidate_text(doc), claim) for doc in candidates]
    scores = verifier.predict_pairs(pairs)
    if len(scores) != len(candidates):
        raise ValueError(
            f"NLI verifier returned {len(scores)} scores for {len(candidates)} candidates"
        )
    return list(zip(candidates, scores, strict=True))


class TransformersNliVerifier:
    """Deterministic Hugging Face 3-class NLI verifier (CPU float32 by default).

    Uses ``truncation="only_first"`` so long biomedical abstracts (premise) are truncated
    before the claim (hypothesis) is ever cut.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        *,
        device: str | None = None,
        revision: str | None = DEFAULT_NLI_REVISION,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._model_name = model_name
        self._device = resolve_device(device)
        self._revision = revision
        self._batch_size = batch_size
        self._max_length = max_length

        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
            use_fast=True,
        )
        model: Any = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            revision=revision,
            dtype=torch.float32,
        )
        model.to(self._device)
        model.eval()
        self._model = model
        self._entail_idx, self._neutral_idx, self._contra_idx = resolve_nli_label_indices(
            model.config.id2label
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def revision(self) -> str | None:
        return self._revision

    @property
    def device(self) -> str:
        return self._device

    @property
    def max_length(self) -> int:
        return self._max_length

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NliScore]:
        """Score ``(premise, hypothesis)`` pairs in batches and return ``NliScore`` list."""
        if not pairs:
            return []
        import torch

        results: list[NliScore] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self._batch_size):
                batch = pairs[start : start + self._batch_size]
                premises = [p for p, _ in batch]
                hypotheses = [h for _, h in batch]
                encoded = self._tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation="only_first",
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                logits = self._model(**encoded).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                for row in probs:
                    entail = max(0.0, min(1.0, float(row[self._entail_idx])))
                    neutral = max(0.0, min(1.0, float(row[self._neutral_idx])))
                    contra = max(0.0, min(1.0, float(row[self._contra_idx])))
                    results.append(
                        NliScore(entailment=entail, neutral=neutral, contradiction=contra)
                    )
        return results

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
        t0 = time.perf_counter()
        verified = self.verify_candidates(claim, candidates)
        return verified, (time.perf_counter() - t0) * 1000.0
