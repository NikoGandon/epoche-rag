"""Injectable embedding protocol, BGE embedder (with query prefix), and pgvector indexing."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import psycopg

from epoche.config import Settings
from epoche.db import (
    connect,
    count_embedded_documents,
    ensure_schema,
    fetch_all_documents,
    fetch_documents_without_embeddings,
    search_dense,
    update_embeddings,
)
from epoche.schemas import ScoredDocument


@runtime_checkable
class Embedder(Protocol):
    """Protocol for dense text embedders (injectable with fakes in tests and CI)."""

    @property
    def dim(self) -> int:
        """Dimensionality of output vectors."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode corpus passages without any query prefix."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Encode a single search query (applying query prefix when required)."""
        ...

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Encode a batch of search queries (applying query prefix when required)."""
        ...


def resolve_device(device: str | None = None) -> str:
    """Select the compute device (prefers MPS on Apple Silicon, then CUDA, then CPU)."""
    if device is not None:
        return device
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class BgeEmbedder:
    """BAAI BGE dense embedder applying the required query instruction prefix."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        device: str | None = None,
        revision: str | None = None,
        batch_size: int = 64,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name
        self._query_prefix = query_prefix
        self._device = resolve_device(device)
        self._revision = revision
        self._batch_size = batch_size
        self._model = SentenceTransformer(model_name, device=self._device, revision=revision)
        dim = self._model.get_embedding_dimension()
        if dim is None:
            raise ValueError(f"Could not determine embedding dimension for {model_name!r}")
        self._dim = int(dim)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def revision(self) -> str | None:
        """Pinned Hugging Face commit SHA, or ``None`` when unpinned."""
        return self._revision

    @property
    def query_prefix(self) -> str:
        return self._query_prefix

    @property
    def device(self) -> str:
        return self._device

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [row.tolist() for row in vectors]

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        if not queries:
            return []
        prefixed = [f"{self._query_prefix}{q}" for q in queries]
        vectors = self._model.encode(
            prefixed,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [row.tolist() for row in vectors]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_queries([query])[0]


class DenseRetriever:
    """Dense pgvector retriever backed by an injectable Embedder.

    ``exact=True`` forces a full exact cosine scan (no HNSW index) with a
    deterministic ``doc_id`` tiebreak, so gate scores do not depend on the
    approximate graph.
    """

    def __init__(
        self,
        conn: psycopg.Connection[Any],
        index_name: str,
        embedder: Embedder,
        *,
        ef_search: int | None = None,
        exact: bool = False,
    ) -> None:
        self._conn = conn
        self._index_name = index_name
        self._embedder = embedder
        self._ef_search = ef_search
        self._exact = exact

    def search_with_timings(
        self,
        query: str,
        *,
        top_k: int = 100,
    ) -> tuple[list[ScoredDocument], float, float]:
        """Return ``(hits, embedding_ms, dense_search_ms)``."""
        t0 = time.perf_counter()
        query_vec = self._embedder.embed_query(query)
        t1 = time.perf_counter()
        hits = search_dense(
            self._conn,
            self._index_name,
            query_vec,
            top_k=top_k,
            ef_search=self._ef_search,
            exact=self._exact,
        )
        t2 = time.perf_counter()
        return hits, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def search(self, query: str, *, top_k: int = 100) -> list[ScoredDocument]:
        hits, _, _ = self.search_with_timings(query, top_k=top_k)
        return hits


def index_dense_embeddings(
    conn: psycopg.Connection[Any],
    index_name: str,
    embedder: Embedder,
    *,
    batch_size: int = 128,
    force: bool = False,
) -> int:
    """Idempotently compute and store embeddings for documents in ``index_name``."""
    docs = (
        fetch_all_documents(conn, index_name)
        if force
        else fetch_documents_without_embeddings(conn, index_name)
    )
    if not docs:
        return 0

    total_updated = 0
    for start in range(0, len(docs), batch_size):
        batch = docs[start : start + batch_size]
        texts = [doc.full_text for doc in batch]
        vectors = embedder.embed_documents(texts)
        pairs = [(doc.doc_id, vec) for doc, vec in zip(batch, vectors, strict=True)]
        total_updated += update_embeddings(conn, index_name, pairs, batch_size=batch_size)
    return total_updated


def _parse_args() -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Compute and store BGE dense embeddings in PostgreSQL/pgvector."
    )
    parser.add_argument(
        "--index",
        type=str,
        default=settings.default_index_name,
        help="Target isolated index name (documents_<index>).",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=settings.database_url,
        help="PostgreSQL connection URL.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=settings.embedding_model,
        help="Hugging Face embedding model identifier.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=settings.inference_device,
        help="Torch device (default: EPOCHE_INFERENCE_DEVICE, cpu for reproducible scores).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for encoding and DB updates.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed all documents even if embeddings already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    settings = Settings()
    embedder = BgeEmbedder(
        model_name=args.model,
        query_prefix=settings.bge_query_prefix,
        device=args.device,
        batch_size=args.batch_size,
        revision=settings.embedding_model_revision,
    )
    t0 = time.perf_counter()
    with connect(args.database_url) as conn:
        ensure_schema(conn, args.index, embedding_dim=embedder.dim)
        updated = index_dense_embeddings(
            conn,
            args.index,
            embedder,
            batch_size=args.batch_size,
            force=args.force,
        )
        embedded_total = count_embedded_documents(conn, args.index)
    elapsed = time.perf_counter() - t0
    print(
        f"Dense indexing '{args.index}' ({embedder.model_name}, device={embedder.device}): "
        f"updated={updated}, embedded_total={embedded_total}, elapsed={elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
