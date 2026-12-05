"""Unit tests for SciFact-Open loading, BEIR export, and cluster component construction."""

from __future__ import annotations

import json
from pathlib import Path

from evals.download_scifact_open import (
    build_scifact_open_components,
    export_beir_corpus,
    load_scifact_open_claims,
    load_scifact_open_corpus,
)


def test_scifact_open_loaders_and_components(tmp_path: Path) -> None:
    claims_path = tmp_path / "claims.jsonl"
    meta_path = tmp_path / "claims_metadata.jsonl"
    corpus_path = tmp_path / "corpus_candidates.jsonl"

    claims_rows = [
        {
            "id": 1,
            "claim": "Drug A lowers fever.",
            "evidence": {
                "100": {"provenance": "citation", "label": "SUPPORT", "sentences": [0, 1]}
            },
        },
        {
            "id": 2,
            "claim": "Drug A raises fever.",
            "evidence": {
                "100": {"provenance": "pooling", "label": "CONTRADICT", "sentences": [1]}
            },
        },
        {"id": 3, "claim": "Drug B cures headache.", "evidence": {}},
        {"id": 4, "claim": "Drug B fails to cure headache.", "evidence": {}},
        {"id": 5, "claim": "Drug C has no effect.", "evidence": {}},
    ]
    meta_rows = [
        {"id": 1, "source_doc_id": 9001},
        {"id": 2, "source_doc_id": 9001},
        {"id": 3, "source_doc_id": 9002},
        {"id": 4, "source_doc_id": 9002},
        {"id": 5, "source_doc_id": 9003},
    ]
    corpus_rows = [
        {"doc_id": 100, "title": "Fever trial", "abstract": ["Sentence one.", "Sentence two."]},
        {"doc_id": 200, "title": "Distractor", "abstract": ["Unrelated text."]},
    ]

    claims_path.write_text("\n".join(json.dumps(r) for r in claims_rows) + "\n", encoding="utf-8")
    meta_path.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")
    corpus_path.write_text("\n".join(json.dumps(r) for r in corpus_rows) + "\n", encoding="utf-8")

    claims = load_scifact_open_claims(claims_path, meta_path)
    assert len(claims) == 5
    assert [c.answerable for c in claims] == [True, True, False, False, False]
    assert claims[0].evidence_labels == frozenset({"SUPPORT"})
    assert claims[1].evidence_labels == frozenset({"CONTRADICT"})

    claim_to_comp, comp_to_docs = build_scifact_open_components(claims)
    # Claims 1 & 2 share doc 100 and source 9001 -> same component
    assert claim_to_comp["1"] == claim_to_comp["2"]
    assert comp_to_docs[claim_to_comp["1"]] == {"100"}
    # NEI claims 3 & 4 share source_doc_id 9002 -> same component
    assert claim_to_comp["3"] == claim_to_comp["4"]
    assert comp_to_docs[claim_to_comp["3"]] == set()
    # NEI claim 5 has distinct source_doc_id 9003 -> separate component
    assert claim_to_comp["5"] != claim_to_comp["3"]
    assert len(set(claim_to_comp.values())) == 3

    docs = load_scifact_open_corpus(corpus_path)
    assert len(docs) == 2
    assert docs[0].doc_id == "100"
    assert docs[0].text == "Sentence one. Sentence two."

    beir_out = tmp_path / "beir.jsonl"
    assert export_beir_corpus(corpus_path, beir_out) == 2
    first = json.loads(beir_out.read_text(encoding="utf-8").splitlines()[0])
    assert first == {"_id": "100", "title": "Fever trial", "text": "Sentence one. Sentence two."}
