"""Lexical BM25 retriever powered by bm25s with English stemming and stopwords."""

from __future__ import annotations

import time
from collections.abc import Sequence

import bm25s
import Stemmer

from epoche.schemas import Document, ScoredDocument


class Bm25Retriever:
    """In-memory BM25 index using bm25s (Lucene scoring, English Snowball stemmer + stopwords)."""

    def __init__(
        self,
        documents: Sequence[Document],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        method: str = "lucene",
    ) -> None:
        self._documents: tuple[Document, ...] = tuple(documents)
        self._stemmer = Stemmer.Stemmer("english")
        self._k1 = k1
        self._b = b
        self._method = method
        self._retriever = bm25s.BM25(k1=k1, b=b, method=method)

        if self._documents:
            corpus_texts = [doc.full_text for doc in self._documents]
            corpus_tokens = bm25s.tokenize(
                corpus_texts,
                stopwords="english",
                stemmer=self._stemmer,
                show_progress=False,
            )
            self._retriever.index(corpus_tokens, show_progress=False)

    @property
    def document_count(self) -> int:
        return len(self._documents)

    def search_with_timing(
        self,
        query: str,
        *,
        top_k: int = 100,
    ) -> tuple[list[ScoredDocument], float]:
        """Return ``(hits, bm25_ms)`` for a single query, excluding zero-score padding."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        t0 = time.perf_counter()
        if not self._documents:
            return [], (time.perf_counter() - t0) * 1000.0

        effective_k = min(top_k, len(self._documents))
        query_tokens = bm25s.tokenize(
            [query],
            stopwords="english",
            stemmer=self._stemmer,
            return_ids=False,
            show_progress=False,
        )
        indices, scores = self._retriever.retrieve(
            query_tokens,
            k=effective_k,
            sorted=True,
            show_progress=False,
        )

        hits: list[ScoredDocument] = []
        for idx_val, score_val in zip(indices[0], scores[0], strict=True):
            score = float(score_val)
            if score <= 0.0:
                continue
            doc = self._documents[int(idx_val)]
            hits.append(
                ScoredDocument(
                    doc_id=doc.doc_id,
                    score=score,
                    title=doc.title,
                    text=doc.text,
                )
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, elapsed_ms

    def search(self, query: str, *, top_k: int = 100) -> list[ScoredDocument]:
        hits, _ = self.search_with_timing(query, top_k=top_k)
        return hits
