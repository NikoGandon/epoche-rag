"""PostgreSQL + pgvector schema management, idempotent ingestion, and dense search."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from epoche.config import Settings
from epoche.schemas import Document, IngestStats, ScoredDocument

_INDEX_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")


def validate_index_name(index_name: str) -> str:
    """Validate an index identifier used to build isolated corpus tables."""
    if not _INDEX_NAME_RE.match(index_name):
        raise ValueError(
            f"Invalid index_name {index_name!r}: must match {_INDEX_NAME_RE.pattern}"
        )
    return index_name


def _table_identifier(index_name: str) -> sql.Identifier:
    validate_index_name(index_name)
    return sql.Identifier(f"documents_{index_name}")


def _hnsw_index_identifier(index_name: str) -> sql.Identifier:
    validate_index_name(index_name)
    return sql.Identifier(f"idx_documents_{index_name}_embedding_hnsw")


def compute_content_hash(title: str, text: str) -> str:
    """Compute a deterministic SHA-256 hash of a document's title and text."""
    payload = f"{title}\0{text}".encode()
    return hashlib.sha256(payload).hexdigest()


def connect(database_url: str, *, with_vector: bool = True) -> psycopg.Connection[Any]:
    """Open a psycopg connection and optionally register the pgvector adapter.

    ``CREATE EXTENSION`` only runs when the ``vector`` type is missing (fresh
    database), so ordinary per-request connections issue no DDL.
    """
    conn = psycopg.connect(database_url)
    if with_vector:
        try:
            register_vector(conn)
        except psycopg.ProgrammingError:
            conn.rollback()
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()
            register_vector(conn)
    return conn


def ensure_schema(
    conn: psycopg.Connection[Any],
    index_name: str,
    *,
    embedding_dim: int = 384,
) -> None:
    """Create the pgvector extension, isolated corpus table, and HNSW index if absent."""
    if embedding_dim <= 0:
        raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")

    table = _table_identifier(index_name)
    hnsw_idx = _hnsw_index_identifier(index_name)

    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {table} (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    embedding vector({dim})
                )
                """
            ).format(table=table, dim=sql.Literal(embedding_dim))
        )
        cur.execute(
            sql.SQL(
                """
                CREATE INDEX IF NOT EXISTS {hnsw_idx}
                ON {table}
                USING hnsw (embedding vector_cosine_ops)
                """
            ).format(hnsw_idx=hnsw_idx, table=table)
        )
    conn.commit()
    register_vector(conn)


def drop_index_table(conn: psycopg.Connection[Any], index_name: str) -> None:
    """Drop an isolated corpus table and its HNSW index if it exists."""
    table = _table_identifier(index_name)
    with conn.cursor() as cur:
        cur.execute(sql.SQL("DROP TABLE IF EXISTS {table}").format(table=table))
    conn.commit()


def upsert_documents(
    conn: psycopg.Connection[Any],
    index_name: str,
    documents: Iterable[Document],
    *,
    batch_size: int = 500,
) -> IngestStats:
    """Idempotently ingest documents using SHA-256 content hashes.

    - New ``doc_id`` -> inserted.
    - Existing ``doc_id`` with a changed ``content_hash`` -> updated and embedding cleared.
    - Existing ``doc_id`` with an identical ``content_hash`` -> skipped (no write).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    table = _table_identifier(index_name)
    docs_list = list(documents)
    seen_ids: set[str] = set()
    for doc in docs_list:
        if doc.doc_id in seen_ids:
            raise ValueError(f"Duplicate doc_id in ingestion input: {doc.doc_id!r}")
        seen_ids.add(doc.doc_id)

    inserted = 0
    updated = 0

    query = sql.SQL(
        """
        INSERT INTO {table} (doc_id, title, text, content_hash)
        SELECT * FROM unnest(%s::text[], %s::text[], %s::text[], %s::text[])
        ON CONFLICT (doc_id) DO UPDATE
        SET title = EXCLUDED.title,
            text = EXCLUDED.text,
            content_hash = EXCLUDED.content_hash,
            embedding = NULL
        WHERE {table}.content_hash IS DISTINCT FROM EXCLUDED.content_hash
        RETURNING (xmax = 0) AS inserted
        """
    ).format(table=table)

    with conn.cursor() as cur:
        for start in range(0, len(docs_list), batch_size):
            batch = docs_list[start : start + batch_size]
            doc_ids = [d.doc_id for d in batch]
            titles = [d.title for d in batch]
            texts = [d.text for d in batch]
            hashes = [compute_content_hash(d.title, d.text) for d in batch]

            cur.execute(query, (doc_ids, titles, texts, hashes))
            for (was_inserted,) in cur.fetchall():
                if was_inserted:
                    inserted += 1
                else:
                    updated += 1
    conn.commit()

    total_input = len(docs_list)
    skipped = total_input - inserted - updated
    return IngestStats(
        index_name=index_name,
        total_input=total_input,
        inserted=inserted,
        updated=updated,
        skipped=skipped,
    )


def update_embeddings(
    conn: psycopg.Connection[Any],
    index_name: str,
    doc_embeddings: Sequence[tuple[str, Sequence[float]]],
    *,
    batch_size: int = 500,
) -> int:
    """Update vector embeddings for existing documents in batches."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    table = _table_identifier(index_name)
    query = sql.SQL("UPDATE {table} SET embedding = %s WHERE doc_id = %s").format(table=table)

    updated_rows = 0
    with conn.cursor() as cur:
        for start in range(0, len(doc_embeddings), batch_size):
            batch = doc_embeddings[start : start + batch_size]
            params = [(list(vec), doc_id) for doc_id, vec in batch]
            cur.executemany(query, params)
            updated_rows += len(batch)
    conn.commit()
    return updated_rows


def count_documents(conn: psycopg.Connection[Any], index_name: str) -> int:
    """Return total number of documents in an index table."""
    table = _table_identifier(index_name)
    with conn.cursor() as cur:
        cur.execute(sql.SQL("SELECT COUNT(*) FROM {table}").format(table=table))
        row = cur.fetchone()
    return int(row[0]) if row is not None else 0


def count_embedded_documents(conn: psycopg.Connection[Any], index_name: str) -> int:
    """Return number of documents that have a non-null embedding."""
    table = _table_identifier(index_name)
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL("SELECT COUNT(*) FROM {table} WHERE embedding IS NOT NULL").format(table=table)
        )
        row = cur.fetchone()
    return int(row[0]) if row is not None else 0


def fetch_all_documents(conn: psycopg.Connection[Any], index_name: str) -> list[Document]:
    """Fetch all documents from an index table ordered by doc_id."""
    table = _table_identifier(index_name)
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL("SELECT doc_id, title, text FROM {table} ORDER BY doc_id").format(table=table)
        )
        rows = cur.fetchall()
    return [Document(doc_id=row[0], title=row[1], text=row[2]) for row in rows]


def fetch_documents_without_embeddings(
    conn: psycopg.Connection[Any],
    index_name: str,
) -> list[Document]:
    """Fetch documents whose embedding is still NULL."""
    table = _table_identifier(index_name)
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL(
                "SELECT doc_id, title, text FROM {table} WHERE embedding IS NULL ORDER BY doc_id"
            ).format(table=table)
        )
        rows = cur.fetchall()
    return [Document(doc_id=row[0], title=row[1], text=row[2]) for row in rows]


def search_dense(
    conn: psycopg.Connection[Any],
    index_name: str,
    query_embedding: Sequence[float],
    *,
    top_k: int = 100,
    ef_search: int | None = None,
    exact: bool = False,
) -> list[ScoredDocument]:
    """Run cosine-similarity nearest-neighbor search via pgvector.

    ``exact=False`` uses the HNSW index (approximate). ``exact=True`` disables
    index scans for the query (``SET LOCAL enable_indexscan = off``) and adds a
    deterministic ``doc_id`` tiebreak, yielding the exact cosine ranking. The
    connection is not in autocommit, so ``SET LOCAL`` only lasts for the current
    transaction: it is therefore set explicitly on every call, in both modes.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    table = _table_identifier(index_name)
    vector_param = list(query_embedding)
    # pgvector's default hnsw.ef_search=40 caps HNSW results at 40 rows;
    # ensure ef_search is always at least top_k so LIMIT top_k is honored.
    effective_ef_search = ef_search if ef_search is not None else max(40, top_k)
    # A second ORDER BY key would prevent HNSW index usage, so it is only
    # added in exact mode (full scan + sort).
    order_by = (
        sql.SQL("ORDER BY embedding <=> %s::vector, doc_id")
        if exact
        else sql.SQL("ORDER BY embedding <=> %s::vector")
    )

    with conn.cursor() as cur:
        cur.execute(
            sql.SQL("SET LOCAL enable_indexscan = {val}").format(
                val=sql.SQL("off") if exact else sql.SQL("on")
            )
        )
        cur.execute(
            sql.SQL("SET LOCAL hnsw.ef_search = {ef}").format(ef=sql.Literal(effective_ef_search))
        )
        cur.execute(
            sql.SQL(
                """
                SELECT doc_id, title, text, 1.0 - (embedding <=> %s::vector) AS cosine_similarity
                FROM {table}
                WHERE embedding IS NOT NULL
                {order_by}
                LIMIT %s
                """
            ).format(table=table, order_by=order_by),
            (vector_param, vector_param, top_k),
        )
        rows = cur.fetchall()

    return [
        ScoredDocument(doc_id=row[0], title=row[1], text=row[2], score=float(row[3]))
        for row in rows
    ]


def load_corpus_jsonl(corpus_path: Path) -> list[Document]:
    """Load a BEIR corpus.jsonl file into validated Document objects."""
    documents: list[Document] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "_id" not in record:
                raise ValueError(f"Missing '_id' on line {line_num} of {corpus_path}")
            documents.append(
                Document(
                    doc_id=str(record["_id"]),
                    title=str(record.get("title", "")),
                    text=str(record.get("text", "")),
                )
            )
    return documents


def _parse_args() -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Idempotently ingest a BEIR corpus.jsonl file into PostgreSQL/pgvector."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/scifact/corpus.jsonl"),
        help="Path to BEIR corpus.jsonl.",
    )
    parser.add_argument(
        "--index",
        type=str,
        default=settings.default_index_name,
        help="Target isolated index name (creates table documents_<index>).",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=settings.database_url,
        help="PostgreSQL connection URL.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=settings.embedding_dim,
        help="Vector dimension for pgvector column.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    documents = load_corpus_jsonl(args.corpus)
    with connect(args.database_url) as conn:
        ensure_schema(conn, args.index, embedding_dim=args.embedding_dim)
        stats = upsert_documents(conn, args.index, documents)
        total_in_db = count_documents(conn, args.index)
    print(
        f"Index '{stats.index_name}': input={stats.total_input}, "
        f"inserted={stats.inserted}, updated={stats.updated}, skipped={stats.skipped}, "
        f"total_in_db={total_in_db}"
    )


if __name__ == "__main__":
    main()
