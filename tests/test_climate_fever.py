"""Unit tests for CLIMATE-FEVER loading, BEIR export, independence units, and gate conversion.

All tests are offline: tiny synthetic JSONL fixtures are written to ``tmp_path`` and the
download is exercised with a monkeypatched ``urllib.request.urlretrieve``.
"""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from epoche.calibration import compute_corpus_sha256
from epoche.schemas import Document
from evals import download_climate_fever as cf
from evals.download_climate_fever import (
    ClimateFeverClaim,
    EvidenceLabel,
    UnitScheme,
    build_claim_sentence_units,
    climate_fever_documents,
    download_climate_fever,
    export_beir_corpus,
    load_climate_fever_claims,
    to_gate_claims,
    verify_sha256,
)
from evals.download_scifact import sha256_file
from evals.run_nli_experiment import evaluate_scifact_open_gate

SCHEMES: tuple[UnitScheme, ...] = ("component", "nei_component", "claim")


def _ev(evidence_id: str, label: EvidenceLabel, article: str, sentence: str) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id,
        "evidence_label": label,
        "article": article,
        "evidence": sentence,
        "entropy": 0.0,
        "votes": [label, None, None, None, None],
    }


# 6 claims: SUPPORTS / REFUTES / DISPUTED plus 3 NEI claims where
# (a) NEI claims "4" and "5" share evidence_id "F:0" directly,
# (b) NEI claim "6" is linked to answerable claim "1" only through shared "A:0",
# (c) NEI claim "6" shares nothing with any other NEI claim.
FIXTURE_ROWS: list[dict[str, Any]] = [
    {
        "claim_id": "1",
        "claim": "  Global warming raises sea levels.  ",
        "claim_label": "SUPPORTS",
        "evidences": [
            _ev("A:0", "SUPPORTS", "Article A", "Sentence A."),
            _ev("B:0", "NOT_ENOUGH_INFO", "Article B", "Sentence B."),
        ],
    },
    {
        "claim_id": "2",
        "claim": "Sea levels are constant.",
        "claim_label": "REFUTES",
        "evidences": [_ev("C:0", "REFUTES", "Article C", "Sentence C.")],
    },
    {
        "claim_id": "3",
        "claim": "The warming trend is disputed.",
        "claim_label": "DISPUTED",
        "evidences": [
            _ev("D:0", "SUPPORTS", "Article D", "Sentence D."),
            _ev("E:0", "REFUTES", "Article E", "Sentence E."),
        ],
    },
    {
        "claim_id": "4",
        "claim": "NEI claim four.",
        "claim_label": "NOT_ENOUGH_INFO",
        "evidences": [
            _ev("F:0", "NOT_ENOUGH_INFO", "Article F", "Sentence F."),
            _ev("G:0", "NOT_ENOUGH_INFO", "Article G", "Sentence G."),
        ],
    },
    {
        "claim_id": "5",
        "claim": "NEI claim five.",
        "claim_label": "NOT_ENOUGH_INFO",
        "evidences": [_ev("F:0", "NOT_ENOUGH_INFO", "Article F", "Sentence F.")],
    },
    {
        "claim_id": "6",
        "claim": "NEI claim six.",
        "claim_label": "NOT_ENOUGH_INFO",
        "evidences": [_ev("A:0", "NOT_ENOUGH_INFO", "Article A", "Sentence A.")],
    },
]

FIXTURE_COUNTS: dict[str, int] = {
    "n_claims": 6,
    "n_answerable": 3,
    "n_nei": 3,
    "n_disputed": 1,
    "n_corpus_docs": 7,
    "n_nei_units_component": 2,
    "n_nei_units_nei_component": 2,
    "n_nei_units_claim": 3,
}


def _write_jsonl(path: Path, rows: list[dict[str, Any]], *, trailing_blank: bool = False) -> None:
    text = "\n".join(json.dumps(r) for r in rows) + "\n"
    if trailing_blank:
        text += "\n"
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def claims_path(tmp_path: Path) -> Path:
    path = tmp_path / "climate-fever.jsonl"
    _write_jsonl(path, FIXTURE_ROWS, trailing_blank=True)
    return path


@pytest.fixture
def claims(claims_path: Path) -> list[ClimateFeverClaim]:
    return load_climate_fever_claims(claims_path)


def test_loader_parses_fixture_verbatim(claims: list[ClimateFeverClaim]) -> None:
    assert [c.claim_id for c in claims] == ["1", "2", "3", "4", "5", "6"]  # file order kept
    assert claims[0].text == "  Global warming raises sea levels.  "  # verbatim, not stripped
    assert claims[0].claim_label == "SUPPORTS"
    assert [c.answerable for c in claims] == [True, True, True, False, False, False]
    assert claims[0].gold_evidence_ids == frozenset({"A:0"})
    assert claims[2].gold_evidence_ids == frozenset({"D:0", "E:0"})
    assert claims[3].gold_evidence_ids == frozenset()
    ev0 = claims[0].evidences[0]
    assert ev0.evidence_id == "A:0"
    assert ev0.article == "Article A"
    assert ev0.sentence == "Sentence A."
    assert ev0.label == "SUPPORTS"
    # fewer than 5 evidences per claim is accepted
    assert len(claims[1].evidences) == 1
    assert len(claims[3].evidences) == 2


def test_loader_rejects_duplicate_claim_id(tmp_path: Path) -> None:
    path = tmp_path / "dup.jsonl"
    _write_jsonl(path, [FIXTURE_ROWS[0], FIXTURE_ROWS[0]])
    with pytest.raises(ValueError, match="Duplicate claim_id"):
        load_climate_fever_claims(path)


def test_loader_rejects_nei_claim_with_decisive_evidence(tmp_path: Path) -> None:
    path = tmp_path / "bad_nei.jsonl"
    _write_jsonl(
        path,
        [
            {
                "claim_id": "9",
                "claim": "x",
                "claim_label": "NOT_ENOUGH_INFO",
                "evidences": [_ev("Z:0", "SUPPORTS", "Art", "Sent.")],
            }
        ],
    )
    with pytest.raises(ValueError, match="NOT_ENOUGH_INFO"):
        load_climate_fever_claims(path)


def test_loader_rejects_answerable_claim_without_decisive_evidence(tmp_path: Path) -> None:
    path = tmp_path / "bad_ans.jsonl"
    _write_jsonl(
        path,
        [
            {
                "claim_id": "9",
                "claim": "x",
                "claim_label": "SUPPORTS",
                "evidences": [_ev("Z:0", "NOT_ENOUGH_INFO", "Art", "Sent.")],
            }
        ],
    )
    with pytest.raises(ValueError, match="no SUPPORTS/REFUTES evidence"):
        load_climate_fever_claims(path)


def test_loader_rejects_unknown_label(tmp_path: Path) -> None:
    path = tmp_path / "bad_label.jsonl"
    _write_jsonl(
        path,
        [{"claim_id": "9", "claim": "x", "claim_label": "MAYBE", "evidences": []}],
    )
    with pytest.raises(ValueError, match="claim_label"):
        load_climate_fever_claims(path)


def test_documents_dedup_sorted(claims: list[ClimateFeverClaim]) -> None:
    docs = climate_fever_documents(claims)
    assert [d.doc_id for d in docs] == ["A:0", "B:0", "C:0", "D:0", "E:0", "F:0", "G:0"]
    assert len(docs) == 7  # "A:0" (claims 1 and 6) and "F:0" (claims 4 and 5) deduped
    assert docs[0] == Document(doc_id="A:0", title="Article A", text="Sentence A.")


def test_documents_raise_on_conflicting_evidence_id(tmp_path: Path) -> None:
    path = tmp_path / "conflict.jsonl"
    _write_jsonl(
        path,
        [
            {
                "claim_id": "1",
                "claim": "a",
                "claim_label": "SUPPORTS",
                "evidences": [_ev("A:0", "SUPPORTS", "Art", "Same sentence.")],
            },
            {
                "claim_id": "2",
                "claim": "b",
                "claim_label": "REFUTES",
                "evidences": [_ev("A:0", "REFUTES", "Art", "Different sentence.")],
            },
        ],
    )
    parsed = load_climate_fever_claims(path)
    with pytest.raises(ValueError, match="Conflicting evidence_id"):
        climate_fever_documents(parsed)


def test_export_beir_corpus(claims: list[ClimateFeverClaim], tmp_path: Path) -> None:
    out = tmp_path / "nested" / "corpus_beir.jsonl"
    n = export_beir_corpus(claims, out)
    assert n == 7
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 7
    first = json.loads(lines[0])
    assert list(first.keys()) == ["_id", "title", "text"]
    assert first == {"_id": "A:0", "title": "Article A", "text": "Sentence A."}
    assert lines[0] == json.dumps(first, ensure_ascii=False)
    ids = [json.loads(line)["_id"] for line in lines]
    assert ids == sorted(ids)


def test_unit_schemes(claims: list[ClimateFeverClaim]) -> None:
    comp = build_claim_sentence_units(claims, scheme="component")
    assert set(comp) == {"1", "2", "3", "4", "5", "6"}
    # (a) the two NEI claims sharing "F:0" land in the same unit
    assert comp["4"] == comp["5"] == "cf_component_0003"
    # (b) NEI claim "6" shares a unit with answerable claim "1" via "A:0"
    assert comp["6"] == comp["1"] == "cf_component_0000"
    assert comp["2"] == "cf_component_0001"
    assert comp["3"] == "cf_component_0002"
    assert len(set(comp.values())) == 4

    nei = build_claim_sentence_units(claims, scheme="nei_component")
    assert set(nei) == {"4", "5", "6"}  # answerable claims are absent
    assert nei["4"] == nei["5"] == "cf_nei_component_0000"
    # (b)'s NEI claim is alone: its shared "A:0" only connects to an excluded answerable claim
    assert nei["6"] == "cf_nei_component_0001"

    per_claim = build_claim_sentence_units(claims, scheme="claim")
    assert len(set(per_claim.values())) == 6
    assert per_claim["1"] == "cf_claim_0000"
    assert per_claim["6"] == "cf_claim_0005"


def test_unit_ids_deterministic_under_shuffle(claims: list[ClimateFeverClaim]) -> None:
    shuffled = list(claims)
    random.Random(0).shuffle(shuffled)
    for scheme in SCHEMES:
        assert build_claim_sentence_units(claims, scheme=scheme) == build_claim_sentence_units(
            shuffled, scheme=scheme
        )


def test_to_gate_claims(claims: list[ClimateFeverClaim]) -> None:
    for scheme in SCHEMES:
        gate = to_gate_claims(claims, scheme=scheme)
        units = build_claim_sentence_units(claims, scheme=scheme)
        assert [g.claim_id for g in gate] == [c.claim_id for c in claims]  # input order kept
        assert [g.text for g in gate] == [c.text for c in claims]
        # answerable flags are preserved by dropping NEI evidences
        assert [g.answerable for g in gate] == [c.answerable for c in claims]
        for g, c in zip(gate, claims, strict=True):
            assert g.cluster_id == "src:" + units.get(c.claim_id, f"claim:{c.claim_id}")

    gate = to_gate_claims(claims, scheme="component")
    assert set(gate[0].evidence.keys()) == {"A:0"}  # NEI evidence "B:0" dropped
    ev_a = gate[0].evidence["A:0"]
    assert ev_a.label == "SUPPORT"  # SUPPORTS -> SUPPORT
    assert ev_a.provenance == "climate_fever"
    assert ev_a.sentences == ()
    assert gate[1].evidence["C:0"].label == "CONTRADICT"  # REFUTES -> CONTRADICT
    assert {k: v.label for k, v in gate[2].evidence.items()} == {
        "D:0": "SUPPORT",
        "E:0": "CONTRADICT",
    }
    for g in gate[3:]:
        assert g.evidence == {}

    # under nei_component, answerable claims fall back to claim:{claim_id}
    nei_gate = to_gate_claims(claims, scheme="nei_component")
    assert nei_gate[0].source_doc_id == "claim:1"
    assert nei_gate[0].cluster_id == "src:claim:1"
    assert nei_gate[3].cluster_id == "src:cf_nei_component_0000"


def test_gate_eval_counts_nei_units(claims: list[ClimateFeverClaim]) -> None:
    gate = to_gate_claims(claims, scheme="component")
    scores = {c.claim_id: 0.5 for c in gate}
    winning = {c.claim_id: "A:0" for c in gate}
    pools = {c.claim_id: ["A:0"] for c in gate}
    result = evaluate_scifact_open_gate(gate, scores, winning, pools, threshold=0.9)
    assert result["n_answerable"] == 3
    assert result["n_nei_queries"] == 3
    assert result["n_nei_clusters"] == 2  # {"4","5"} and {"6"} under "component"
    assert result["nei_cluster_false"] == 0
    assert result["nei_cluster_far"] == 0.0


def test_verify_sha256(tmp_path: Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"hello climate")
    digest = hashlib.sha256(b"hello climate").hexdigest()
    assert verify_sha256(p, digest) == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sha256(p, "0" * 64)


def test_download_climate_fever_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, claims_path: Path
) -> None:
    raw_sha = sha256_file(claims_path)
    parsed = load_climate_fever_claims(claims_path)
    corpus_sha = compute_corpus_sha256(climate_fever_documents(parsed))

    def fake_urlretrieve(url: str, filename: Any) -> tuple[Any, Any]:
        Path(filename).write_bytes(claims_path.read_bytes())
        return filename, None

    monkeypatch.setattr(urllib.request, "urlretrieve", fake_urlretrieve)
    monkeypatch.setattr(cf, "CLIMATE_FEVER_SHA256", raw_sha)
    monkeypatch.setattr(cf, "EXPECTED_COUNTS", FIXTURE_COUNTS)
    monkeypatch.setattr(cf, "EXPECTED_CORPUS_SHA256", corpus_sha)

    data_dir = tmp_path / "data"
    result = download_climate_fever(data_dir)
    assert result["raw_sha256"] == raw_sha
    assert result["corpus_sha256"] == corpus_sha
    assert result["counts"] == FIXTURE_COUNTS
    corpus_path = data_dir / "climate_fever" / "corpus_beir.jsonl"
    assert result["corpus_path"] == str(corpus_path)
    assert len(corpus_path.read_text(encoding="utf-8").splitlines()) == 7

    sha_json_path = data_dir / "climate_fever_sha256.json"
    sha_text = sha_json_path.read_text(encoding="utf-8")
    assert sha_text.endswith("\n")
    assert json.loads(sha_text) == {"climate-fever.jsonl": raw_sha, "corpus_sha256": corpus_sha}

    # a wrong expected count makes the verification raise, listing the mismatch
    bad_counts = dict(FIXTURE_COUNTS)
    bad_counts["n_claims"] = 999
    monkeypatch.setattr(cf, "EXPECTED_COUNTS", bad_counts)
    with pytest.raises(ValueError, match="n_claims"):
        download_climate_fever(tmp_path / "data2")
