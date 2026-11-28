"""Tests for dense (with fake injectable embedder) and lexical (BM25) retrievers."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from typing import Any

import psycopg
import pytest

from epoche.config import Settings
from epoche.db import (
    connect,
    count_embedded_documents,
    drop_index_table,
    ensure_schema,
    upsert_documents,
)
from epoche.embeddings import DenseRetriever, Embedder, index_dense_embeddings
from epoche.lexical import Bm25Retriever
from epoche.schemas import Document


class FakeEmbedder:
    """Deterministic keyword-based embedder implementing the Embedder protocol."""

    def __init__(self, *, query_prefix: str = "Q: ") -> None:
        self._query_prefix = query_prefix
        self.seen_queries: list[str] = []
        self.seen_documents: list[str] = []

    @property
    def dim(self) -> int:
        return 4

    def _encode_one(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "aspirin" in lower else 0.0,
            1.0 if "prion" in lower else 0.0,
            1.0 if "vaccine" in lower else 0.0,
            0.1,
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.seen_documents.extend(texts)
        return [self._encode_one(t) for t in texts]

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        prefixed = [f"{self._query_prefix}{q}" for q in queries]
        self.seen_queries.extend(prefixed)
        return [self._encode_one(t) for t in prefixed]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_queries([query])[0]


def test_fake_embedder_satisfies_protocol() -> None:
    embedder = FakeEmbedder()
    assert isinstance(embedder, Embedder)


def test_bm25_retriever_stemming_and_stopwords() -> None:
    docs = [
        Document(
            doc_id="1",
            title="Aspirin in fever",
            text="Daily aspirin reduces inflammation and fever in patients.",
        ),
        Document(
            doc_id="2",
            title="Prion prevalence",
            text="Abnormal prion proteins detected in human appendixes.",
        ),
        Document(
            doc_id="3",
            title="Unrelated astronomy",
            text="Exoplanets orbiting red dwarf stars.",
        ),
    ]
    retriever = Bm25Retriever(docs)
    assert retriever.document_count == 3

    # Query uses inflected forms ("reducing", "inflammatory") + stopwords ("the", "of")
    hits, elapsed_ms = retriever.search_with_timing(
        "the reducing of inflammatory fever",
        top_k=5,
    )
    assert elapsed_ms >= 0.0
    assert len(hits) == 1
    assert hits[0].doc_id == "1"
    assert hits[0].score > 0.0

    # Empty corpus returns empty list cleanly
    empty_retriever = Bm25Retriever([])
    assert empty_retriever.search("aspirin", top_k=5) == []


@pytest.fixture()
def pg_conn() -> Iterator[psycopg.Connection[Any]]:
    db_url = os.environ.get("EPOCHE_DATABASE_URL", Settings().database_url)
    try:
        conn = connect(db_url)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable at {db_url}: {exc}")
    try:
        yield conn
    finally:
        conn.close()


def test_dense_indexing_and_retrieval_with_fake_embedder(
    pg_conn: psycopg.Connection[Any],
) -> None:
    index_name = "test_dense"
    drop_index_table(pg_conn, index_name)
    try:
        embedder = FakeEmbedder()
        ensure_schema(pg_conn, index_name, embedding_dim=embedder.dim)
        docs = [
            Document(doc_id="d1", title="Aspirin", text="Aspirin therapy."),
            Document(doc_id="d2", title="Prion", text="Prion protein study."),
            Document(doc_id="d3", title="Vaccine", text="Vaccine clinical trial."),
        ]
        upsert_documents(pg_conn, index_name, docs)

        # First indexing embeds all 3 documents
        updated_1 = index_dense_embeddings(pg_conn, index_name, embedder)
        assert updated_1 == 3
        assert count_embedded_documents(pg_conn, index_name) == 3

        # Second indexing is idempotent (0 documents re-embedded)
        updated_2 = index_dense_embeddings(pg_conn, index_name, embedder)
        assert updated_2 == 0

        retriever = DenseRetriever(pg_conn, index_name, embedder)
        hits, emb_ms, dense_ms = retriever.search_with_timings("prion disease", top_k=3)
        assert emb_ms >= 0.0
        assert dense_ms >= 0.0
        assert hits[0].doc_id == "d2"
        assert embedder.seen_queries == ["Q: prion disease"]
    finally:
        drop_index_table(pg_conn, index_name)
