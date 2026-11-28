"""Configuration settings for Épochè."""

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
    embedding_dim: int = Field(default=384, ge=1)
    bge_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # Reranker model (frozen winner from Experiment B train selection)
    reranker_model: str = "BAAI/bge-reranker-base"

    # Execution profile for /v1/query ("fast": RRF + dense_cosine ~8 ms; "rerank": ~870 ms)
    query_profile: QueryProfile = QueryProfile.FAST

    # Retrieval & fusion parameters
    rrf_k: int = Field(default=60, ge=1)
    retrieval_candidates: int = Field(default=100, ge=1)
    rerank_candidates: int = Field(default=20, ge=1)
    default_top_k: int = Field(default=10, ge=1)
    answer_top_k: int = Field(default=5, ge=1)

    # Abstention gate thresholds τ (calibrated on SciFact train at FAR <= 5%, exact floats):
    # - rerank: pre-registered Exp B empirical threshold (conformal m=1: 0.9785280823707581)
    # - fast: conformal LTT m=1 (Bonferroni m=3: 0.8621343024728965; empirical: 0.8381375460296759)
    abstention_threshold: float = 0.9629197120666504
    fast_abstention_threshold: float = 0.8428447842597961
    max_false_answer_rate: float = Field(default=0.05, gt=0.0, lt=1.0)
    conformal_delta: float = Field(default=0.05, gt=0.0, lt=1.0)
