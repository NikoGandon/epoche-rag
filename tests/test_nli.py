"""Unit tests for the injectable NLI semantic verifier (no model downloads)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from epoche.nli import (
    NliLabel,
    NliScore,
    NliVerifier,
    resolve_nli_label_indices,
    verify_candidate_passages,
)
from epoche.schemas import ScoredDocument


class _FakeNliVerifier:
    def __init__(self) -> None:
        self.received_pairs: list[tuple[str, str]] = []

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NliScore]:
        self.received_pairs.extend(pairs)
        out: list[NliScore] = []
        for premise, hypothesis in pairs:
            low_p = premise.lower()
            low_h = hypothesis.lower()
            if "never" in low_p and "reduces" in low_h:
                out.append(NliScore(entailment=0.05, neutral=0.10, contradiction=0.85))
            elif "reduces" in low_p and "reduces" in low_h:
                out.append(NliScore(entailment=0.90, neutral=0.06, contradiction=0.04))
            else:
                out.append(NliScore(entailment=0.05, neutral=0.90, contradiction=0.05))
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
        return self.verify_candidates(claim, candidates), 1.0


def test_nli_score_properties() -> None:
    sup = NliScore(entailment=0.88, neutral=0.07, contradiction=0.05)
    assert sup.answerability == pytest.approx(0.93)
    assert sup.max_decisive == pytest.approx(0.88)
    assert sup.label == NliLabel.SUPPORTS
    assert sup.verdict == NliLabel.SUPPORTS

    ref = NliScore(entailment=0.04, neutral=0.11, contradiction=0.85)
    assert ref.answerability == pytest.approx(0.89)
    assert ref.max_decisive == pytest.approx(0.85)
    assert ref.label == NliLabel.REFUTES
    assert ref.verdict == NliLabel.REFUTES

    nei = NliScore(entailment=0.10, neutral=0.80, contradiction=0.10)
    assert nei.answerability == pytest.approx(0.20)
    assert nei.max_decisive == pytest.approx(0.10)
    assert nei.label == NliLabel.NEI
    assert nei.verdict == NliLabel.SUPPORTS


def test_resolve_nli_label_indices_handles_conventions() -> None:
    assert resolve_nli_label_indices({0: "entailment", 1: "neutral", 2: "contradiction"}) == (
        0,
        1,
        2,
    )
    assert resolve_nli_label_indices({"0": "CONTRADICTION", "1": "ENTAILMENT", "2": "NEUTRAL"}) == (
        1,
        2,
        0,
    )
    with pytest.raises(ValueError, match="Could not resolve"):
        resolve_nli_label_indices({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_nli_label_indices({0: "entailment", 1: "entail", 2: "contradiction"})


def test_verify_candidate_passages_passes_premise_first_and_preserves_order() -> None:
    fake = _FakeNliVerifier()
    assert isinstance(fake, NliVerifier)

    docs = [
        ScoredDocument(doc_id="d1", score=0.9, title="Study A", text="Aspirin reduces fever."),
        ScoredDocument(doc_id="d2", score=0.8, title="Study B", text="Aspirin never helps."),
        ScoredDocument(doc_id="d3", score=0.7, title="Study C", text="Unrelated astronomy note."),
    ]
    verified = fake.verify_candidates("Aspirin reduces fever.", docs)
    assert [doc.doc_id for doc, _ in verified] == ["d1", "d2", "d3"]
    assert fake.received_pairs[0] == ("Study A\nAspirin reduces fever.", "Aspirin reduces fever.")
    assert verified[0][1].label == NliLabel.SUPPORTS
    assert verified[1][1].label == NliLabel.REFUTES
    assert verified[2][1].label == NliLabel.NEI
    assert fake.verify_candidates("Aspirin reduces fever.", []) == []
