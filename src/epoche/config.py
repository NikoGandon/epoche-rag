"""Configuration settings for Épochè."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from epoche.schemas import QueryProfile


class Settings(BaseSettings):
    """Application and retrieval configuration (frozen, unknown fields forbidden)."""

    model_config = SettingsConfigDict(
        env_prefix="EPOCHE_",
        env_file=".env",
        env_file_encoding="utf-8",
        frozen=True,
        extra="forbid",
    )

    # PostgreSQL / pgvector
    database_url: str = "postgresql://epoche:epoche@localhost:5432/epoche"
    default_index_name: str = "scifact_full"
    abstention_index_name: str = "scifact_abstention"

    # Embedding model (BGE with required query prefix)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_model_revision: str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    embedding_dim: int = Field(default=384, ge=1)
    bge_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # Reranker model (frozen winner from Experiment B train selection)
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_model_revision: str = "2cfc18c9415c912f9d8155881c133215df768a70"

    # CPU fp32 by default so gate scores are reproducible across machines;
    # override with EPOCHE_INFERENCE_DEVICE=mps (or cuda) when needed.
    inference_device: str = "cpu"

    # At SciFact scale (~5k docs) an exact scan costs a few ms and makes the dense
    # gate score independent of the HNSW graph (approximate search off by default).
    exact_dense_search: bool = True

    # Optional calibration manifest pinning the abstention threshold to the exact
    # corpus / models / device it was calibrated with (verified at startup).
    calibration_manifest_path: Path | None = None

    # Execution profile for /v1/query ("fast": RRF + dense_cosine ~8 ms; "rerank": ~870 ms)
    query_profile: QueryProfile = QueryProfile.FAST

    # Retrieval & fusion parameters
    rrf_k: int = Field(default=60, ge=1)
    retrieval_candidates: int = Field(default=100, ge=1)
    rerank_candidates: int = Field(default=20, ge=1)
    default_top_k: int = Field(default=10, ge=1)
    answer_top_k: int = Field(default=5, ge=1)

    # Abstention gate thresholds τ (cluster-conformal LTT m=1 on all 172 unanswerable
    # components at alpha=5%, delta=5%, k=3/172, ucb=0.0445; exact floats):
    # - rerank: 0.9945446252822876 (Bonferroni m=3: 0.995637834072113; emp: 0.965119)
    # - fast:   0.8621343024728965 (Bonferroni m=3: 0.8685175337174494; emp: 0.838705)
    abstention_threshold: float = 0.9945446252822876
    fast_abstention_threshold: float = 0.8621343024728965
    max_false_answer_rate: float = Field(default=0.05, gt=0.0, lt=1.0)
    conformal_delta: float = Field(default=0.05, gt=0.0, lt=1.0)
