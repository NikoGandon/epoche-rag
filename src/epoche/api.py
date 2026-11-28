"""FastAPI service exposing /health, /v1/search, and /v1/query with injectable models."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from epoche.config import Settings
from epoche.db import connect, count_documents, fetch_all_documents
from epoche.embeddings import BgeEmbedder, DenseRetriever, Embedder
from epoche.fusion import reciprocal_rank_fusion
from epoche.gate import decide
from epoche.lexical import Bm25Retriever
from epoche.reranker import CrossEncoderReranker, Reranker
from epoche.schemas import (
    DecisionStatus,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ScoredDocument,
    SearchMode,
    SearchRequest,
    SearchResponse,
    StageLatenciesMs,
)


class SearchEngine:
    """Orchestrates dense, lexical, RRF, cross-encoder reranking, and non-LLM abstention."""

    def __init__(
        self,
        *,
        settings: Settings,
        index_name: str,
        embedder: Embedder,
        bm25: Bm25Retriever,
        reranker: Reranker,
    ) -> None:
        self._settings = settings
        self._index_name = index_name
        self._embedder = embedder
        self._bm25 = bm25
        self._reranker = reranker
        # FastAPI runs sync endpoints in a thread pool; PyStemmer (BM25) and the
        # torch models are not guaranteed thread-safe, so inference is serialized.
        self._inference_lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> SearchEngine:
        """Build a live SearchEngine using configured BGE + CrossEncoder models and Postgres."""
        cfg = settings or Settings()
        embedder = BgeEmbedder(
            model_name=cfg.embedding_model,
            query_prefix=cfg.bge_query_prefix,
        )
        reranker = CrossEncoderReranker(model_name=cfg.reranker_model)
        with connect(cfg.database_url) as conn:
            docs = fetch_all_documents(conn, cfg.default_index_name)
        bm25 = Bm25Retriever(docs)
        return cls(
            settings=cfg,
            index_name=cfg.default_index_name,
            embedder=embedder,
            bm25=bm25,
            reranker=reranker,
        )

    def health(self) -> HealthResponse:
        with connect(self._settings.database_url) as conn:
            doc_count = count_documents(conn, self._index_name)
        return HealthResponse(status="ok", database="ok", document_count=doc_count)

    def search(self, request: SearchRequest) -> SearchResponse:
        with self._inference_lock:
            return self._search_unlocked(request)

    def query(self, request: QueryRequest) -> QueryResponse:
        with self._inference_lock:
            return self._query_unlocked(request)

    def _search_unlocked(self, request: SearchRequest) -> SearchResponse:
        t_start = time.perf_counter()
        embedding_ms: float | None = None
        dense_ms: float | None = None
        bm25_ms: float | None = None
        fusion_ms: float | None = None
        rerank_ms: float | None = None

        candidates_k = max(self._settings.retrieval_candidates, request.top_k)

        if request.mode == SearchMode.DENSE:
            with connect(self._settings.database_url) as conn:
                dense = DenseRetriever(conn, self._index_name, self._embedder)
                results, embedding_ms, dense_ms = dense.search_with_timings(
                    request.query,
                    top_k=request.top_k,
                )
        elif request.mode == SearchMode.BM25:
            results, bm25_ms = self._bm25.search_with_timing(request.query, top_k=request.top_k)
        else:
            with connect(self._settings.database_url) as conn:
                dense = DenseRetriever(conn, self._index_name, self._embedder)
                dense_hits, embedding_ms, dense_ms = dense.search_with_timings(
                    request.query,
                    top_k=candidates_k,
                )
            bm25_hits, bm25_ms = self._bm25.search_with_timing(request.query, top_k=candidates_k)

            t_f0 = time.perf_counter()
            fused = reciprocal_rank_fusion(
                [dense_hits, bm25_hits],
                k=self._settings.rrf_k,
                top_k=candidates_k,
            )
            fusion_ms = (time.perf_counter() - t_f0) * 1000.0

            if request.mode == SearchMode.HYBRID_RRF:
                results = fused[: request.top_k]
            else:
                head = fused[: self._settings.rerank_candidates]
                tail = fused[self._settings.rerank_candidates :]
                reranked_head, rerank_ms = self._reranker.rerank_with_timing(request.query, head)
                full_ranked: list[ScoredDocument] = [*reranked_head, *tail]
                results = full_ranked[: request.top_k]

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return SearchResponse(
            query=request.query,
            mode=request.mode,
            results=tuple(results),
            latencies_ms=StageLatenciesMs(
                embedding_ms=embedding_ms,
                dense_ms=dense_ms,
                bm25_ms=bm25_ms,
                fusion_ms=fusion_ms,
                rerank_ms=rerank_ms,
                total_ms=total_ms,
            ),
        )

    def _query_unlocked(self, request: QueryRequest) -> QueryResponse:
        t_start = time.perf_counter()
        candidates_k = self._settings.retrieval_candidates

        with connect(self._settings.database_url) as conn:
            dense = DenseRetriever(conn, self._index_name, self._embedder)
            dense_hits, embedding_ms, dense_ms = dense.search_with_timings(
                request.query,
                top_k=candidates_k,
            )
        bm25_hits, bm25_ms = self._bm25.search_with_timing(request.query, top_k=candidates_k)

        t_f0 = time.perf_counter()
        fused_top = reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            k=self._settings.rrf_k,
            top_k=self._settings.rerank_candidates,
        )
        fusion_ms = (time.perf_counter() - t_f0) * 1000.0

        reranked_top, rerank_ms = self._reranker.rerank_with_timing(request.query, fused_top)

        t_g0 = time.perf_counter()
        decision = decide(reranked_top, threshold=self._settings.abstention_threshold)
        gate_ms = (time.perf_counter() - t_g0) * 1000.0

        passages: tuple[ScoredDocument, ...] = (
            tuple(reranked_top[: request.top_k])
            if decision.status == DecisionStatus.ANSWERABLE
            else ()
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0

        safe_score = decision.score if math.isfinite(decision.score) else None

        return QueryResponse(
            query=request.query,
            status=decision.status,
            score=safe_score,
            threshold=decision.threshold,
            passages=passages,
            latencies_ms=StageLatenciesMs(
                embedding_ms=embedding_ms,
                dense_ms=dense_ms,
                bm25_ms=bm25_ms,
                fusion_ms=fusion_ms,
                rerank_ms=rerank_ms,
                gate_ms=gate_ms,
                total_ms=total_ms,
            ),
        )


def create_app(
    *,
    engine: SearchEngine | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create the FastAPI application, optionally injecting a pre-built SearchEngine."""
    active_engine: dict[str, SearchEngine] = {}
    if engine is not None:
        active_engine["engine"] = engine

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if "engine" not in active_engine:
            active_engine["engine"] = SearchEngine.from_settings(settings)
        yield

    app = FastAPI(
        title="Épochè RAG API",
        description="Hybrid retrieval with calibrated non-LLM abstention.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def _get_engine() -> SearchEngine:
        return active_engine["engine"]

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return _get_engine().health()

    @app.post("/v1/search", response_model=SearchResponse)
    def search(payload: SearchRequest) -> SearchResponse:
        return _get_engine().search(payload)

    @app.post("/v1/query", response_model=QueryResponse)
    def query(payload: QueryRequest) -> QueryResponse:
        return _get_engine().query(payload)

    return app


app = create_app()
