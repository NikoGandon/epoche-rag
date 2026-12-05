"""FastAPI service exposing /health, /v1/search, and /v1/query with injectable models."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, TypeVar

import psycopg
from fastapi import FastAPI, HTTPException

from epoche.calibration import (
    CalibrationManifest,
    compute_corpus_sha256,
    load_manifest,
    verify_manifest,
)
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
    QueryProfile,
    QueryRequest,
    QueryResponse,
    ScoredDocument,
    SearchMode,
    SearchRequest,
    SearchResponse,
    StageLatenciesMs,
)

_T = TypeVar("_T")


class RerankerUnavailableError(RuntimeError):
    """Raised when a reranking operation is requested while no reranker is loaded."""


class SearchEngine:
    """Orchestrates dense, lexical, RRF, optional cross-encoder reranking, and abstention."""

    def __init__(
        self,
        *,
        settings: Settings,
        index_name: str,
        embedder: Embedder,
        bm25: Bm25Retriever,
        reranker: Reranker | None = None,
        calibration: CalibrationManifest | None = None,
    ) -> None:
        if settings.query_profile == QueryProfile.RERANK and reranker is None:
            raise ValueError("A reranker must be provided when query_profile='rerank'.")
        if calibration is not None and calibration.profile != settings.query_profile:
            raise ValueError(
                f"Calibration manifest profile {calibration.profile!r} does not match "
                f"settings.query_profile {settings.query_profile!r}."
            )
        self._settings = settings
        self._index_name = index_name
        self._embedder = embedder
        self._bm25 = bm25
        self._reranker = reranker
        self._calibration = calibration
        # FastAPI runs sync endpoints in a thread pool; PyStemmer (BM25) and the
        # torch models are not guaranteed thread-safe, so inference is serialized.
        self._inference_lock = threading.Lock()
        # Persistent psycopg connection reused across requests (auto-reconnecting).
        self._db_lock = threading.Lock()
        self._conn: psycopg.Connection[Any] | None = None

    @property
    def calibration(self) -> CalibrationManifest | None:
        """Active calibration manifest, or ``None`` when serving profile defaults."""
        return self._calibration

    @property
    def active_threshold(self) -> float:
        """Threshold applied by /v1/query: the manifest's, else the profile default."""
        if self._calibration is not None:
            return self._calibration.threshold
        if self._settings.query_profile == QueryProfile.FAST:
            return self._settings.fast_abstention_threshold
        return self._settings.abstention_threshold

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> SearchEngine:
        """Build a live SearchEngine using configured BGE + optional CrossEncoder and Postgres."""
        cfg = settings or Settings()
        embedder = BgeEmbedder(
            model_name=cfg.embedding_model,
            query_prefix=cfg.bge_query_prefix,
            device=cfg.inference_device,
            revision=cfg.embedding_model_revision,
        )
        reranker: Reranker | None = (
            CrossEncoderReranker(
                model_name=cfg.reranker_model,
                device=cfg.inference_device,
                revision=cfg.reranker_model_revision,
            )
            if cfg.query_profile == QueryProfile.RERANK
            else None
        )
        with connect(cfg.database_url) as conn:
            docs = fetch_all_documents(conn, cfg.default_index_name)
        bm25 = Bm25Retriever(docs)

        calibration: CalibrationManifest | None = None
        if cfg.calibration_manifest_path is not None:
            manifest = load_manifest(cfg.calibration_manifest_path)
            # Refuse to start if τ was not calibrated with the served corpus/models/device.
            verify_manifest(
                manifest,
                settings=cfg,
                corpus_sha256=compute_corpus_sha256(docs),
            )
            calibration = manifest

        return cls(
            settings=cfg,
            index_name=cfg.default_index_name,
            embedder=embedder,
            bm25=bm25,
            reranker=reranker,
            calibration=calibration,
        )

    def _get_conn_unlocked(self) -> psycopg.Connection[Any]:
        if self._conn is None or self._conn.closed:
            self._conn = connect(self._settings.database_url)
        return self._conn

    def _reset_conn_unlocked(self) -> None:
        if self._conn is not None:
            if not self._conn.closed:
                self._conn.close()
            self._conn = None

    def _run_db(self, fn: Callable[[psycopg.Connection[Any]], _T]) -> _T:
        """Execute a read-only DB operation on the persistent connection with auto-reconnect."""
        with self._db_lock:
            for attempt in range(2):
                conn = self._get_conn_unlocked()
                try:
                    with conn.transaction():
                        return fn(conn)
                except (psycopg.OperationalError, psycopg.InterfaceError):
                    self._reset_conn_unlocked()
                    if attempt == 1:
                        raise
            raise AssertionError("unreachable")  # pragma: no cover

    def close(self) -> None:
        """Close the persistent PostgreSQL connection if open."""
        with self._db_lock:
            self._reset_conn_unlocked()

    def health(self) -> HealthResponse:
        doc_count = self._run_db(lambda conn: count_documents(conn, self._index_name))
        return HealthResponse(status="ok", database="ok", document_count=doc_count)

    def search(self, request: SearchRequest) -> SearchResponse:
        with self._inference_lock:
            return self._search_unlocked(request)

    def query(self, request: QueryRequest) -> QueryResponse:
        with self._inference_lock:
            return self._query_unlocked(request)

    def _dense_retriever(self, conn: psycopg.Connection[Any]) -> DenseRetriever:
        """Dense retriever configured with the settings' exact-search flag."""
        return DenseRetriever(
            conn,
            self._index_name,
            self._embedder,
            exact=self._settings.exact_dense_search,
        )

    def _search_unlocked(self, request: SearchRequest) -> SearchResponse:
        t_start = time.perf_counter()
        embedding_ms: float | None = None
        dense_ms: float | None = None
        bm25_ms: float | None = None
        fusion_ms: float | None = None
        rerank_ms: float | None = None

        candidates_k = max(self._settings.retrieval_candidates, request.top_k)
        effective_mode = (
            request.mode
            if request.mode is not None
            else (
                SearchMode.HYBRID_RRF
                if self._settings.query_profile == QueryProfile.FAST
                else SearchMode.HYBRID_RERANK
            )
        )

        if effective_mode == SearchMode.HYBRID_RERANK and self._reranker is None:
            raise RerankerUnavailableError(
                "Search mode 'hybrid_rerank' is unavailable when "
                "query_profile='fast' (no cross-encoder loaded)."
            )

        if effective_mode == SearchMode.DENSE:
            results, embedding_ms, dense_ms = self._run_db(
                lambda conn: self._dense_retriever(conn)
                .search_with_timings(request.query, top_k=request.top_k)
            )
        elif effective_mode == SearchMode.BM25:
            results, bm25_ms = self._bm25.search_with_timing(request.query, top_k=request.top_k)
        else:
            dense_hits, embedding_ms, dense_ms = self._run_db(
                lambda conn: self._dense_retriever(conn)
                .search_with_timings(request.query, top_k=candidates_k)
            )
            bm25_hits, bm25_ms = self._bm25.search_with_timing(request.query, top_k=candidates_k)

            t_f0 = time.perf_counter()
            fused = reciprocal_rank_fusion(
                [dense_hits, bm25_hits],
                k=self._settings.rrf_k,
                top_k=candidates_k,
            )
            fusion_ms = (time.perf_counter() - t_f0) * 1000.0

            if effective_mode == SearchMode.HYBRID_RRF:
                results = fused[: request.top_k]
            else:
                assert self._reranker is not None
                head = fused[: self._settings.rerank_candidates]
                tail = fused[self._settings.rerank_candidates :]
                reranked_head, rerank_ms = self._reranker.rerank_with_timing(request.query, head)
                full_ranked: list[ScoredDocument] = [*reranked_head, *tail]
                results = full_ranked[: request.top_k]

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return SearchResponse(
            query=request.query,
            mode=effective_mode,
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

        dense_hits, embedding_ms, dense_ms = self._run_db(
            lambda conn: self._dense_retriever(conn)
            .search_with_timings(request.query, top_k=candidates_k)
        )
        bm25_hits, bm25_ms = self._bm25.search_with_timing(request.query, top_k=candidates_k)

        t_f0 = time.perf_counter()
        fused_top = reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            k=self._settings.rrf_k,
            top_k=max(self._settings.rerank_candidates, request.top_k),
        )
        fusion_ms = (time.perf_counter() - t_f0) * 1000.0

        rerank_ms: float | None = None
        if self._settings.query_profile == QueryProfile.FAST:
            t_g0 = time.perf_counter()
            decision = decide(dense_hits, threshold=self.active_threshold)
            gate_ms = (time.perf_counter() - t_g0) * 1000.0
            ranked_passages = fused_top
        else:
            if self._reranker is None:
                raise RerankerUnavailableError(
                    "Cross-encoder reranker is required when query_profile='rerank'."
                )
            reranked_top, rerank_ms = self._reranker.rerank_with_timing(request.query, fused_top)
            t_g0 = time.perf_counter()
            # The gate must see exactly the candidate pool it was calibrated on (RRF top
            # `rerank_candidates`), whatever `top_k` the client asked for.
            gate_ids = {d.doc_id for d in fused_top[: self._settings.rerank_candidates]}
            gate_pool = [d for d in reranked_top if d.doc_id in gate_ids]
            decision = decide(gate_pool, threshold=self.active_threshold)
            gate_ms = (time.perf_counter() - t_g0) * 1000.0
            ranked_passages = reranked_top

        passages: tuple[ScoredDocument, ...] = (
            tuple(ranked_passages[: request.top_k])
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
        try:
            yield
        finally:
            if "engine" in active_engine:
                active_engine["engine"].close()

    app = FastAPI(
        title="Épochè — Calibrated Abstention Gate API",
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
        try:
            return _get_engine().search(payload)
        except RerankerUnavailableError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/query", response_model=QueryResponse)
    def query(payload: QueryRequest) -> QueryResponse:
        return _get_engine().query(payload)

    @app.get("/v1/calibration", response_model=CalibrationManifest)
    def get_calibration() -> CalibrationManifest:
        manifest = _get_engine().calibration
        if manifest is None:
            raise HTTPException(status_code=404, detail="No calibration manifest loaded")
        return manifest

    return app


app = create_app()
