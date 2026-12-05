"""Strict Pydantic v2 domain and API schemas (frozen, unknown fields forbidden)."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base model enforcing immutability and rejecting unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Document(StrictModel):
    """A single corpus passage (one SciFact abstract = title + text)."""

    doc_id: str = Field(min_length=1)
    title: str
    text: str

    @property
    def full_text(self) -> str:
        """Combined title and abstract text used for indexing."""
        if self.title and self.text:
            return f"{self.title}\n{self.text}"
        return self.title or self.text


class ScoredDocument(StrictModel):
    """A retrieved, fused, or reranked passage with its score."""

    doc_id: str = Field(min_length=1)
    score: float
    title: str = ""
    text: str = ""


class SearchMode(StrEnum):
    """Supported retrieval pipeline modes."""

    DENSE = "dense"
    BM25 = "bm25"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_RERANK = "hybrid_rerank"


class QueryProfile(StrEnum):
    """Execution profile for POST /v1/query."""

    RERANK = "rerank"
    FAST = "fast"


class StageLatenciesMs(StrictModel):
    """Wall-clock latencies in milliseconds for each retrieval stage."""

    embedding_ms: float | None = Field(default=None, ge=0.0)
    dense_ms: float | None = Field(default=None, ge=0.0)
    bm25_ms: float | None = Field(default=None, ge=0.0)
    fusion_ms: float | None = Field(default=None, ge=0.0)
    rerank_ms: float | None = Field(default=None, ge=0.0)
    gate_ms: float | None = Field(default=None, ge=0.0)
    total_ms: float = Field(ge=0.0)


class SearchRequest(StrictModel):
    """Request payload for POST /v1/search."""

    query: str = Field(min_length=1)
    mode: SearchMode | None = None
    top_k: int = Field(default=10, ge=1, le=100)


class SearchResponse(StrictModel):
    """Response payload for POST /v1/search."""

    query: str
    mode: SearchMode
    results: tuple[ScoredDocument, ...]
    latencies_ms: StageLatenciesMs


class DecisionStatus(StrEnum):
    """Outcome of the non-LLM abstention gate."""

    ANSWERABLE = "ANSWERABLE"
    ABSTAINED = "ABSTAINED"


class GateDecision(StrictModel):
    """Abstention gate output."""

    status: DecisionStatus
    score: float
    threshold: float


class GuaranteeType(StrEnum):
    """Statistical guarantee attached to a calibrated gate threshold.

    - ``PAC_LTT``: high-probability guarantee ``P(true FAR > alpha) <= delta``
      (Learn-then-Test + Clopper-Pearson).
    - ``MARGINAL``: in-expectation guarantee ``E[true FAR] <= alpha`` (split conformal).
    - ``EMPIRICAL``: no statistical guarantee (calibration FAR <= alpha only).
    """

    PAC_LTT = "pac_ltt"
    MARGINAL = "marginal"
    EMPIRICAL = "empirical"


class QueryRequest(StrictModel):
    """Request payload for POST /v1/query."""

    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(StrictModel):
    """Response payload for POST /v1/query."""

    query: str
    status: DecisionStatus
    score: float | None
    threshold: float
    passages: tuple[ScoredDocument, ...]
    latencies_ms: StageLatenciesMs


class IngestStats(StrictModel):
    """Summary of an idempotent corpus ingestion run."""

    index_name: str
    total_input: int = Field(ge=0)
    inserted: int = Field(ge=0)
    updated: int = Field(ge=0)
    skipped: int = Field(ge=0)


class HealthResponse(StrictModel):
    """Response payload for GET /health."""

    status: str
    database: str
    document_count: int = Field(ge=0)
