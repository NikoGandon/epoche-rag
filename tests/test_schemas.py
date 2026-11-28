"""Tests for strict Pydantic v2 domain schemas."""

import pytest
from pydantic import ValidationError

from epoche.config import Settings
from epoche.schemas import Document, ScoredDocument, SearchMode, SearchRequest


def test_document_is_frozen_and_forbids_extra() -> None:
    doc = Document(doc_id="1", title="Title", text="Body")
    assert doc.full_text == "Title\nBody"

    with pytest.raises(ValidationError):
        doc.title = "Mutated"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        Document(doc_id="1", title="Title", text="Body", unknown_field="nope")  # type: ignore[call-arg]


def test_search_request_validation() -> None:
    req = SearchRequest(query="aspirin reduces fever", mode=SearchMode.BM25, top_k=10)
    assert req.mode == SearchMode.BM25

    with pytest.raises(ValidationError):
        SearchRequest(query="", mode=SearchMode.BM25)

    with pytest.raises(ValidationError):
        SearchRequest(query="ok", extra_flag=True)  # type: ignore[call-arg]


def test_scored_document_and_settings_are_frozen() -> None:
    scored = ScoredDocument(doc_id="42", score=0.91)
    with pytest.raises(ValidationError):
        scored.score = 0.5  # type: ignore[misc]

    settings = Settings()
    with pytest.raises(ValidationError):
        settings.rrf_k = 10  # type: ignore[misc]
