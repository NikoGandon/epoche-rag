"""Tests for PostgreSQL/pgvector schema and idempotent ingestion."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest

from epoche.config import Settings
from epoche.db import (
    compute_content_hash,
    connect,
    count_documents,
    count_embedded_documents,
    drop_index_table,
    ensure_schema,
    load_corpus_jsonl,
    search_dense,
    update_embeddings,
    upsert_documents,
    validate_index_name,
)
from epoche.schemas import Document


def test_validate_index_name() -> None:
    assert validate_index_name("scifact_full") == "scifact_full"
    assert validate_index_name("scifact_abstention") == "scifact_abstention"

    for invalid in ("", "1abc", "Upper", "bad-name", "a; DROP TABLE x;--"):
        with pytest.raises(ValueError):
            validate_index_name(invalid)


def test_compute_content_hash_is_deterministic_and_sensitive() -> None:
    h1 = compute_content_hash("Title", "Text")
    h2 = compute_content_hash("Title", "Text")
    h3 = compute_content_hash("Title", "Text.")
    h4 = compute_content_hash("TitleText", "")
    assert h1 == h2
    assert h1 != h3
    assert h1 != h4


def test_load_corpus_jsonl(tmp_path: Path) -> None:
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        '{"_id": "10", "title": "T1", "text": "Body 1", "metadata": {}}\n'
        '{"_id": "20", "title": "T2", "text": "Body 2"}\n',
        encoding="utf-8",
    )
    docs = load_corpus_jsonl(corpus_file)
    assert len(docs) == 2
    assert docs[0] == Document(doc_id="10", title="T1", text="Body 1")
    assert docs[1] == Document(doc_id="20", title="T2", text="Body 2")


def _get_test_db_url() -> str:
    return os.environ.get("EPOCHE_DATABASE_URL", Settings().database_url)


@pytest.fixture()
def pg_conn() -> Iterator[psycopg.Connection[Any]]:
    db_url = _get_test_db_url()
    try:
        conn = connect(db_url)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable at {db_url}: {exc}")
    try:
        yield conn
    finally:
        conn.close()


def test_idempotent_ingestion_and_dense_search(pg_conn: psycopg.Connection[Any]) -> None:
    index_name = "test_ingest"
    drop_index_table(pg_conn, index_name)
    try:
        ensure_schema(pg_conn, index_name, embedding_dim=4)
        docs = [
            Document(doc_id="d1", title="First", text="Alpha beta"),
            Document(doc_id="d2", title="Second", text="Gamma delta"),
        ]

        # Run 1: inserts all documents
        stats1 = upsert_documents(pg_conn, index_name, docs)
        assert stats1.inserted == 2
        assert stats1.updated == 0
        assert stats1.skipped == 0
        assert count_documents(pg_conn, index_name) == 2

        # Run 2: identical documents -> zero inserts, zero updates
        stats2 = upsert_documents(pg_conn, index_name, docs)
        assert stats2.inserted == 0
        assert stats2.updated == 0
        assert stats2.skipped == 2
        assert count_documents(pg_conn, index_name) == 2

        # Add embeddings and verify cosine search
        update_embeddings(
            pg_conn,
            index_name,
            [("d1", [1.0, 0.0, 0.0, 0.0]), ("d2", [0.0, 1.0, 0.0, 0.0])],
        )
        assert count_embedded_documents(pg_conn, index_name) == 2

        hits = search_dense(pg_conn, index_name, [0.9, 0.1, 0.0, 0.0], top_k=2)
        assert [h.doc_id for h in hits] == ["d1", "d2"]
        assert hits[0].score > hits[1].score

        # Run 3: modify d2 -> only d2 updated and its stale embedding cleared
        modified = [
            docs[0],
            Document(doc_id="d2", title="Second", text="Gamma delta updated"),
        ]
        stats3 = upsert_documents(pg_conn, index_name, modified)
        assert stats3.inserted == 0
        assert stats3.updated == 1
        assert stats3.skipped == 1
        assert count_embedded_documents(pg_conn, index_name) == 1
    finally:
        drop_index_table(pg_conn, index_name)
