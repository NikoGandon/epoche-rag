"""FastAPI integration tests using Postgres/pgvector and injected fake models (no downloads)."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence

import psycopg
import pytest
from fastapi.testclient import TestClient

from epoche.api import SearchEngine, create_app
from epoche.config import Settings
from epoche.db import (
    connect,
    drop_index_table,
    ensure_schema,
    upsert_documents,
)
from epoche.embeddings import index_dense_embeddings
from epoche.lexical import Bm25Retriever
from epoche.reranker import rerank_candidates
from epoche.schemas import Document, ScoredDocument


class _FakeEmbedder:
    @property
    def dim(self) -> int:
        return 4

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if "aspirin" in low else 0.0,
            1.0 if "prion" in low else 0.0,
            1.0 if "insulin" in low else 0.0,
            0.1,
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        return [self._vec(q) for q in queries]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)


class _FakeReranker:
    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        q_terms = set(query.lower().split())
        return [float(len(q_terms & set(p.lower().split()))) for p in passages]

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredDocument],
        *,
        top_k: int | None = None,
    ) -> list[ScoredDocument]:
        return rerank_candidates(self, query, candidates, top_k=top_k)

    def rerank_with_timing(
        self,
        query: str,
        candidates: Sequence[ScoredDocument],
        *,
        top_k: int | None = None,
    ) -> tuple[list[ScoredDocument], float]:
        return self.rerank(query, candidates, top_k=top_k), 0.2


@pytest.fixture()
def api_client() -> Iterator[TestClient]:
    db_url = os.environ.get("EPOCHE_DATABASE_URL", Settings().database_url)
    index_name = "test_api"
    try:
        conn = connect(db_url)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable at {db_url}: {exc}")

    docs = [
        Document(
            doc_id="d1",
            title="Aspirin fever study",
            text="Daily aspirin reduces fever and inflammation.",
        ),
        Document(
            doc_id="d2",
            title="Prion survey",
            text="Abnormal prion protein prevalence in human appendixes.",
        ),
        Document(
            doc_id="d3",
            title="Insulin signaling",
            text="Insulin regulates glucose uptake in skeletal muscle.",
        ),
    ]

    drop_index_table(conn, index_name)
    try:
        embedder = _FakeEmbedder()
        ensure_schema(conn, index_name, embedding_dim=embedder.dim)
        upsert_documents(conn, index_name, docs)
        index_dense_embeddings(conn, index_name, embedder)
        conn.close()

        settings = Settings(
            database_url=db_url,
            default_index_name=index_name,
            embedding_dim=embedder.dim,
            abstention_threshold=2.0,
        )
        engine = SearchEngine(
            settings=settings,
            index_name=index_name,
            embedder=embedder,
            bm25=Bm25Retriever(docs),
            reranker=_FakeReranker(),
        )
        app = create_app(engine=engine, settings=settings)
        with TestClient(app) as client:
            yield client
    finally:
        with connect(db_url) as cleanup_conn:
            drop_index_table(cleanup_conn, index_name)


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"status": "ok", "database": "ok", "document_count": 3}


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid_rrf", "hybrid_rerank"])
def test_search_all_modes(api_client: TestClient, mode: str) -> None:
    resp = api_client.post(
        "/v1/search",
        json={"query": "aspirin reduces fever", "mode": mode, "top_k": 2},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == mode
    assert len(body["results"]) >= 1
    assert body["results"][0]["doc_id"] == "d1"
    assert body["latencies_ms"]["total_ms"] >= 0.0

    if mode == "hybrid_rerank":
        assert body["latencies_ms"]["embedding_ms"] is not None
        assert body["latencies_ms"]["dense_ms"] is not None
        assert body["latencies_ms"]["bm25_ms"] is not None
        assert body["latencies_ms"]["fusion_ms"] is not None
        assert body["latencies_ms"]["rerank_ms"] is not None


def test_query_answerable_and_abstained(api_client: TestClient) -> None:
    # Matches >= 2 query terms -> score >= 2.0 -> ANSWERABLE
    resp_ok = api_client.post("/v1/query", json={"query": "aspirin reduces fever", "top_k": 2})
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["status"] == "ANSWERABLE"
    assert body_ok["score"] >= 2.0
    assert body_ok["threshold"] == pytest.approx(2.0)
    assert len(body_ok["passages"]) >= 1
    assert body_ok["passages"][0]["doc_id"] == "d1"
    assert body_ok["latencies_ms"]["gate_ms"] is not None

    # Unrelated query -> score 0.0 < 2.0 -> ABSTAINED with no passages
    resp_abs = api_client.post("/v1/query", json={"query": "quantum gravity black holes"})
    assert resp_abs.status_code == 200
    body_abs = resp_abs.json()
    assert body_abs["status"] == "ABSTAINED"
    assert body_abs["score"] < 2.0
    assert body_abs["threshold"] == pytest.approx(2.0)
    assert body_abs["passages"] == []


def test_strict_schema_rejects_unknown_fields(api_client: TestClient) -> None:
    resp = api_client.post(
        "/v1/search",
        json={"query": "aspirin", "mode": "bm25", "unexpected_param": 123},
    )
    assert resp.status_code == 422


def test_query_on_empty_index_returns_abstained_with_null_score() -> None:
    db_url = os.environ.get("EPOCHE_DATABASE_URL", Settings().database_url)
    index_name = "test_empty_api"
    try:
        conn = connect(db_url)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable at {db_url}: {exc}")

    drop_index_table(conn, index_name)
    try:
        embedder = _FakeEmbedder()
        ensure_schema(conn, index_name, embedding_dim=embedder.dim)
        conn.close()

        settings = Settings(
            database_url=db_url,
            default_index_name=index_name,
            embedding_dim=embedder.dim,
            abstention_threshold=0.9629197120666504,
        )
        engine = SearchEngine(
            settings=settings,
            index_name=index_name,
            embedder=embedder,
            bm25=Bm25Retriever([]),
            reranker=_FakeReranker(),
        )
        app = create_app(engine=engine, settings=settings)
        with TestClient(app) as client:
            resp = client.post("/v1/query", json={"query": "aspirin reduces fever"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ABSTAINED"
            assert body["score"] is None
            assert body["threshold"] == pytest.approx(0.9629197120666504)
            assert body["passages"] == []
    finally:
        with connect(db_url) as cleanup_conn:
            drop_index_table(cleanup_conn, index_name)
