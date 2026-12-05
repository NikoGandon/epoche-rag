"""Tests for dense (with fake injectable embedder) and lexical (BM25) retrievers."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator, Sequence
from typing import Any

import psycopg
import pytest
from psycopg import sql

from epoche.config import Settings
from epoche.db import (
    connect,
    count_embedded_documents,
    drop_index_table,
    ensure_schema,
    search_dense,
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


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def test_search_dense_exact_matches_python_cosine_ranking(
    pg_conn: psycopg.Connection[Any],
) -> None:
    index_name = "test_dense_exact"
    drop_index_table(pg_conn, index_name)
    try:
        embedder = FakeEmbedder()
        ensure_schema(pg_conn, index_name, embedding_dim=embedder.dim)
        docs = [
            Document(doc_id="d1", title="Aspirin", text="Aspirin therapy reduces fever."),
            Document(doc_id="d2", title="Prion", text="Prion protein study."),
            Document(doc_id="d3", title="Vaccine", text="Vaccine clinical trial results."),
            # Same keyword vector as d1 -> exact tie broken by doc_id
            Document(doc_id="d4", title="Aspirin again", text="Aspirin."),
            Document(doc_id="d5", title="Astronomy", text="Exoplanets orbiting red dwarfs."),
        ]
        upsert_documents(pg_conn, index_name, docs)
        index_dense_embeddings(pg_conn, index_name, embedder)
        pg_conn.commit()

        query_vec = embedder.embed_query("aspirin fever")
        exact_hits = search_dense(pg_conn, index_name, query_vec, top_k=5, exact=True)

        rows = pg_conn.execute(
            sql.SQL("SELECT doc_id, embedding FROM {table} WHERE embedding IS NOT NULL").format(
                table=sql.Identifier(f"documents_{index_name}")
            )
        ).fetchall()
        expected = sorted(
            (
                (
                    str(doc_id),
                    _cosine(
                        query_vec,
                        [float(x) for x in (vec.to_list() if hasattr(vec, "to_list") else vec)],
                    ),
                )
                for doc_id, vec in rows
            ),
            key=lambda item: (-item[1], item[0]),
        )

        assert len(exact_hits) == len(expected)
        assert [h.doc_id for h in exact_hits] == [doc_id for doc_id, _ in expected]
        for hit, (_, sim) in zip(exact_hits, expected, strict=True):
            assert hit.score == pytest.approx(sim, rel=1e-5, abs=1e-6)
        # Deterministic tiebreak: d1 and d4 share the same embedding, d1 wins on doc_id
        tied = [h.doc_id for h in exact_hits if h.doc_id in {"d1", "d4"}]
        assert tied == ["d1", "d4"]
    finally:
        drop_index_table(pg_conn, index_name)


def test_search_dense_exact_resets_enable_indexscan_on_every_call(
    pg_conn: psycopg.Connection[Any],
) -> None:
    index_name = "test_dense_exact_flag"
    drop_index_table(pg_conn, index_name)
    try:
        embedder = FakeEmbedder()
        ensure_schema(pg_conn, index_name, embedding_dim=embedder.dim)
        docs = [Document(doc_id="d1", title="Aspirin", text="Aspirin therapy.")]
        upsert_documents(pg_conn, index_name, docs)
        index_dense_embeddings(pg_conn, index_name, embedder)
        pg_conn.commit()

        query_vec = embedder.embed_query("aspirin")
        with pg_conn.transaction():
            search_dense(pg_conn, index_name, query_vec, top_k=1, exact=True)
            row = pg_conn.execute("SHOW enable_indexscan").fetchone()
            assert row is not None and row[0] == "off"

            # A following approximate call in the SAME transaction must not inherit "off"
            search_dense(pg_conn, index_name, query_vec, top_k=1, exact=False)
            row = pg_conn.execute("SHOW enable_indexscan").fetchone()
            assert row is not None and row[0] == "on"

            # And back to off for another exact call
            search_dense(pg_conn, index_name, query_vec, top_k=1, exact=True)
            row = pg_conn.execute("SHOW enable_indexscan").fetchone()
            assert row is not None and row[0] == "off"

        # SET LOCAL does not leak past the end of the transaction
        pg_conn.commit()
        row = pg_conn.execute("SHOW enable_indexscan").fetchone()
        assert row is not None and row[0] == "on"
    finally:
        drop_index_table(pg_conn, index_name)
