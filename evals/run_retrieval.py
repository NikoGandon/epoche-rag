"""Experiment A: retrieval comparison (Dense, BM25, Hybrid RRF, Hybrid + Reranker) on SciFact."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import bm25s

from epoche.config import Settings
from epoche.db import connect, count_embedded_documents, fetch_all_documents
from epoche.embeddings import BgeEmbedder, DenseRetriever
from epoche.fusion import reciprocal_rank_fusion
from epoche.lexical import Bm25Retriever
from epoche.reranker import CrossEncoderReranker
from epoche.schemas import Document, ScoredDocument
from evals.download_scifact import load_qrels, load_queries
from evals.metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, recall_at_k

BEIR_SCIFACT_BM25_NDCG10 = 0.665
METRIC_KEYS = ("ndcg_at_10", "mrr_at_10", "recall_at_5", "recall_at_20", "recall_at_100")


def detect_hardware(device: str) -> dict[str, str]:
    """Capture machine hardware and compute accelerator alongside latency measurements."""
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                cpu = out
        except OSError:
            pass
    return {
        "cpu": cpu,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "accelerator": device,
    }


def percentile_ms(values: Sequence[float], pct: float) -> float:
    """Compute a percentile (0..100) from a non-empty latency list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[idx]


def _summarize_latencies(values: Sequence[float]) -> dict[str, float]:
    return {
        "p50_ms": round(percentile_ms(values, 50.0), 3),
        "p95_ms": round(percentile_ms(values, 95.0), 3),
    }


def _evaluate_run(
    qrels: dict[str, dict[str, int]],
    run_docs: dict[str, list[ScoredDocument]],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Return aggregate metrics AND per-query metric scores for paired bootstrap tests."""
    run_ids = {qid: [doc.doc_id for doc in docs] for qid, docs in run_docs.items()}
    aggregate = {
        "ndcg_at_10": round(ndcg_at_k(qrels, run_ids, k=10), 4),
        "mrr_at_10": round(mrr_at_k(qrels, run_ids, k=10), 4),
        "recall_at_5": round(recall_at_k(qrels, run_ids, k=5), 4),
        "recall_at_20": round(recall_at_k(qrels, run_ids, k=20), 4),
        "recall_at_100": round(recall_at_k(qrels, run_ids, k=100), 4),
    }
    per_query: dict[str, dict[str, float]] = {}
    for qid, rels in qrels.items():
        single_qrels = {qid: rels}
        single_run = {qid: run_ids.get(qid, [])}
        per_query[qid] = {
            "ndcg_at_10": ndcg_at_k(single_qrels, single_run, k=10),
            "mrr_at_10": mrr_at_k(single_qrels, single_run, k=10),
            "recall_at_5": recall_at_k(single_qrels, single_run, k=5),
            "recall_at_20": recall_at_k(single_qrels, single_run, k=20),
            "recall_at_100": recall_at_k(single_qrels, single_run, k=100),
        }
    return aggregate, per_query


def _paired_bootstrap_diff(
    qids: Sequence[str],
    per_query_a: dict[str, dict[str, float]],
    per_query_b: dict[str, dict[str, float]],
    *,
    metric_keys: Sequence[str] = ("ndcg_at_10", "mrr_at_10", "recall_at_5"),
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute paired bootstrap 95% CIs for delta = B - A across identical queries."""

    def mean_fn(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs)

    result: dict[str, dict[str, Any]] = {}
    for key in metric_keys:
        deltas = [per_query_b[qid][key] - per_query_a[qid][key] for qid in qids]
        ci = bootstrap_ci(deltas, mean_fn, n_resamples=n_resamples, confidence=0.95, seed=seed)
        result[key] = {
            "delta": round(ci.estimate, 4),
            "ci95_lower": round(ci.lower, 4),
            "ci95_upper": round(ci.upper, 4),
            "excludes_zero": bool(ci.lower > 0.0 or ci.upper < 0.0),
        }
    return result


def _run_bm25_beir_diagnostics(
    docs: Sequence[Document],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float]:
    """Decompose BM25 delta vs BEIR Elasticsearch (k1=1.2, b=0.75, no stemming/stopwords)."""
    # 1. k1=1.2, b=0.75 WITH English stemmer + stopwords (isolates k1=1.5 vs 1.2)
    bm25_k12 = Bm25Retriever(docs, k1=1.2, b=0.75, method="lucene")
    run_k12 = {qid: [h.doc_id for h in bm25_k12.search(queries[qid], top_k=100)] for qid in qrels}
    ndcg_k12_stem = round(ndcg_at_k(qrels, run_k12, k=10), 4)

    # 2. k1=1.2, b=0.75 WITHOUT stemmer or stopwords (mirrors BEIR Elasticsearch default)
    texts = [d.full_text for d in docs]
    raw_bm25 = bm25s.BM25(k1=1.2, b=0.75, method="lucene")
    raw_bm25.index(
        bm25s.tokenize(texts, stopwords=None, stemmer=None, show_progress=False),
        show_progress=False,
    )
    run_raw: dict[str, list[str]] = {}
    for qid in qrels:
        qt = bm25s.tokenize(
            [queries[qid]],
            stopwords=None,
            stemmer=None,
            return_ids=False,
            show_progress=False,
        )
        idxs, scores = raw_bm25.retrieve(qt, k=100, sorted=True, show_progress=False)
        run_raw[qid] = [
            docs[int(i)].doc_id
            for i, s in zip(idxs[0], scores[0], strict=True)
            if float(s) > 0.0
        ]
    ndcg_k12_raw = round(ndcg_at_k(qrels, run_raw, k=10), 4)

    return {
        "bm25s_k1_1.2_b_0.75_stem_ndcg_at_10": ndcg_k12_stem,
        "bm25s_k1_1.2_b_0.75_no_stem_no_stop_ndcg_at_10": ndcg_k12_raw,
    }


def run_experiment_a(
    *,
    data_dir: Path,
    index_name: str,
    database_url: str,
    reranker_models: Sequence[str],
    device: str | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiment A on BEIR SciFact test (300 queries, full 5 183-doc corpus)."""
    settings = Settings()
    queries = load_queries(data_dir / "scifact" / "queries.jsonl")
    qrels = load_qrels(data_dir / "scifact" / "qrels" / "test.tsv")
    test_qids = list(qrels.keys())

    embedder = BgeEmbedder(
        model_name=settings.embedding_model,
        query_prefix=settings.bge_query_prefix,
        device=device,
    )
    hardware = detect_hardware(embedder.device)

    with connect(database_url) as conn:
        embedded_count = count_embedded_documents(conn, index_name)
        docs = fetch_all_documents(conn, index_name)
        if embedded_count != len(docs) or not docs:
            raise RuntimeError(
                f"Index {index_name!r} has {embedded_count}/{len(docs)} embedded documents. "
                "Run ingestion and dense indexing first."
            )

        bm25 = Bm25Retriever(docs)
        dense = DenseRetriever(conn, index_name, embedder)

        # Warm up MPS / Postgres connection once before measuring latencies
        _ = dense.search(queries[test_qids[0]], top_k=settings.retrieval_candidates)
        _ = bm25.search(queries[test_qids[0]], top_k=settings.retrieval_candidates)

        dense_runs: dict[str, list[ScoredDocument]] = {}
        bm25_runs: dict[str, list[ScoredDocument]] = {}
        rrf_runs: dict[str, list[ScoredDocument]] = {}

        embed_lat: list[float] = []
        pgvec_lat: list[float] = []
        dense_total_lat: list[float] = []
        bm25_lat: list[float] = []
        fusion_lat: list[float] = []
        hybrid_rrf_total_lat: list[float] = []

        for qid in test_qids:
            query_text = queries[qid]
            d_hits, ems, dms = dense.search_with_timings(
                query_text,
                top_k=settings.retrieval_candidates,
            )
            b_hits, bms = bm25.search_with_timing(
                query_text,
                top_k=settings.retrieval_candidates,
            )
            t0 = time.perf_counter()
            fused = reciprocal_rank_fusion(
                [d_hits, b_hits],
                k=settings.rrf_k,
                top_k=settings.retrieval_candidates,
            )
            fms = (time.perf_counter() - t0) * 1000.0

            dense_runs[qid] = d_hits
            bm25_runs[qid] = b_hits
            rrf_runs[qid] = fused

            embed_lat.append(ems)
            pgvec_lat.append(dms)
            dense_total_lat.append(ems + dms)
            bm25_lat.append(bms)
            fusion_lat.append(fms)
            hybrid_rrf_total_lat.append(ems + dms + bms + fms)

    dense_metrics, dense_pq = _evaluate_run(qrels, dense_runs)
    bm25_metrics, bm25_pq = _evaluate_run(qrels, bm25_runs)
    rrf_metrics, rrf_pq = _evaluate_run(qrels, rrf_runs)

    variants: list[dict[str, Any]] = [
        {
            "key": "dense",
            "name": "Dense (bge-small-en-v1.5 + prefix)",
            "metrics": dense_metrics,
            "latencies": {
                "embedding": _summarize_latencies(embed_lat),
                "pgvector": _summarize_latencies(pgvec_lat),
                "total": _summarize_latencies(dense_total_lat),
            },
            "per_query": dense_pq,
        },
        {
            "key": "bm25",
            "name": "BM25 (bm25s k1=1.5, b=0.75, stem + stopwords)",
            "metrics": bm25_metrics,
            "latencies": {
                "bm25": _summarize_latencies(bm25_lat),
                "total": _summarize_latencies(bm25_lat),
            },
            "per_query": bm25_pq,
        },
        {
            "key": "hybrid_rrf",
            "name": f"Hybrid RRF (top-{settings.retrieval_candidates}, k={settings.rrf_k})",
            "metrics": rrf_metrics,
            "latencies": {
                "embedding": _summarize_latencies(embed_lat),
                "pgvector": _summarize_latencies(pgvec_lat),
                "bm25": _summarize_latencies(bm25_lat),
                "fusion": _summarize_latencies(fusion_lat),
                "total": _summarize_latencies(hybrid_rrf_total_lat),
            },
            "per_query": rrf_pq,
        },
    ]

    paired_comparisons: list[dict[str, Any]] = [
        {
            "comparison": "Hybrid RRF vs Dense",
            "baseline": "dense",
            "candidate": "hybrid_rrf",
            "bootstrap_95": _paired_bootstrap_diff(test_qids, dense_pq, rrf_pq),
        },
        {
            "comparison": "Hybrid RRF vs BM25",
            "baseline": "bm25",
            "candidate": "hybrid_rrf",
            "bootstrap_95": _paired_bootstrap_diff(test_qids, bm25_pq, rrf_pq),
        },
    ]

    for model_name in reranker_models:
        reranker = CrossEncoderReranker(model_name=model_name, device=device)
        first_qid = test_qids[0]
        _ = reranker.rerank(
            queries[first_qid],
            rrf_runs[first_qid][: settings.rerank_candidates],
        )

        rerank_runs: dict[str, list[ScoredDocument]] = {}
        rerank_lat: list[float] = []
        total_lat: list[float] = []

        for idx, qid in enumerate(test_qids):
            rrf_list = rrf_runs[qid]
            head = rrf_list[: settings.rerank_candidates]
            tail = rrf_list[settings.rerank_candidates :]
            reranked_head, rms = reranker.rerank_with_timing(queries[qid], head)
            rerank_runs[qid] = [*reranked_head, *tail]
            rerank_lat.append(rms)
            total_lat.append(hybrid_rrf_total_lat[idx] + rms)

        short_name = model_name.split("/")[-1]
        rr_metrics, rr_pq = _evaluate_run(qrels, rerank_runs)
        variant_key = f"hybrid_rerank_{short_name}"
        variants.append(
            {
                "key": variant_key,
                "name": f"Hybrid RRF + Reranker ({short_name}, top-{settings.rerank_candidates})",
                "model": model_name,
                "metrics": rr_metrics,
                "latencies": {
                    "embedding": _summarize_latencies(embed_lat),
                    "pgvector": _summarize_latencies(pgvec_lat),
                    "bm25": _summarize_latencies(bm25_lat),
                    "fusion": _summarize_latencies(fusion_lat),
                    "rerank": _summarize_latencies(rerank_lat),
                    "total": _summarize_latencies(total_lat),
                },
                "per_query": rr_pq,
            }
        )
        paired_comparisons.append(
            {
                "comparison": f"Hybrid + {short_name} vs Hybrid RRF",
                "baseline": "hybrid_rrf",
                "candidate": variant_key,
                "bootstrap_95": _paired_bootstrap_diff(test_qids, rrf_pq, rr_pq),
            }
        )

    bm25_ndcg10 = float(bm25_metrics["ndcg_at_10"])
    bm25_diagnostics = _run_bm25_beir_diagnostics(docs, queries, qrels)

    payload: dict[str, Any] = {
        "experiment": "A_retrieval",
        "dataset": "BEIR SciFact (test)",
        "index_name": index_name,
        "corpus_size": len(docs),
        "test_queries": len(test_qids),
        "hardware": hardware,
        "beir_bm25_control": {
            "published_ndcg_at_10": BEIR_SCIFACT_BM25_NDCG10,
            "ours_ndcg_at_10": bm25_ndcg10,
            "delta": round(bm25_ndcg10 - BEIR_SCIFACT_BM25_NDCG10, 4),
            "diagnostics": bm25_diagnostics,
        },
        "variants": variants,
        "paired_bootstrap_comparisons": paired_comparisons,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


def format_markdown_report(result: dict[str, Any]) -> str:
    """Format Experiment A results + paired bootstrap tests as Markdown."""
    hw = result["hardware"]
    ctrl = result["beir_bm25_control"]
    diag = ctrl["diagnostics"]
    lines = [
        f"## Experiment A — {result['dataset']} "
        f"({result['corpus_size']} docs, {result['test_queries']} queries)",
        f"Hardware: {hw['cpu']} ({hw['accelerator']}), {hw['os']}, Python {hw['python']}",
        "",
        "| Variante | nDCG@10 | MRR@10 | Recall@5 | Recall@20 | Recall@100 | "
        "Latence totale P50 / P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in result["variants"]:
        m = v["metrics"]
        tot = v["latencies"]["total"]
        lines.append(
            f"| {v['name']} | {m['ndcg_at_10']:.4f} | {m['mrr_at_10']:.4f} | "
            f"{m['recall_at_5']:.4f} | {m['recall_at_20']:.4f} | {m['recall_at_100']:.4f} | "
            f"{tot['p50_ms']:.2f} / {tot['p95_ms']:.2f} |"
        )
    lines.append(
        f"| *Contrôle BEIR publié (BM25 Elasticsearch)* | *{ctrl['published_ndcg_at_10']:.3f}* | "
        f"— | — | — | — | *(écart BM25 nous : {ctrl['delta']:+.4f})* |"
    )
    lines.append("")
    lines.append("### Contrôle BM25 (décomposition de l'écart vs BEIR 0.665)")
    lines.append(
        "- `bm25s` (k1=1.5, b=0.75, stem + stopwords) : "
        f"**nDCG@10 = {ctrl['ours_ndcg_at_10']:.4f}**"
    )
    lines.append(
        "- `bm25s` (k1=1.2, b=0.75, stem + stopwords) : "
        f"**nDCG@10 = {diag['bm25s_k1_1.2_b_0.75_stem_ndcg_at_10']:.4f}**"
    )
    lines.append(
        "- `bm25s` (k1=1.2, b=0.75, sans stem ni stopwords) : "
        f"**nDCG@10 = {diag['bm25s_k1_1.2_b_0.75_no_stem_no_stop_ndcg_at_10']:.4f}**"
    )
    lines.append("")
    lines.append("### Différences appariées (bootstrap 95 %, 10 000 tirages, seed=42)")
    lines.append(
        "| Comparaison (B - A) | Δ nDCG@10 [IC 95 %] | Δ MRR@10 [IC 95 %] | Δ Recall@5 [IC 95 %] |"
    )
    lines.append("|---|---:|---:|---:|")
    for comp in result["paired_bootstrap_comparisons"]:
        bs = comp["bootstrap_95"]

        def _fmt(entry: dict[str, Any]) -> str:
            flag = " *" if entry["excludes_zero"] else ""
            lo = entry["ci95_lower"]
            hi = entry["ci95_upper"]
            return f"{entry['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]{flag}"

        lines.append(
            f"| {comp['comparison']} | {_fmt(bs['ndcg_at_10'])} | "
            f"{_fmt(bs['mrr_at_10'])} | {_fmt(bs['recall_at_5'])} |"
        )
    lines.append("*(Un astérisque `*` signale un IC 95 % qui exclut 0.)*")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser(description="Run Experiment A retrieval evaluation.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--index", type=str, default=settings.default_index_name)
    parser.add_argument("--database-url", type=str, default=settings.database_url)
    parser.add_argument(
        "--rerankers",
        nargs="+",
        default=[settings.reranker_model],
        help="One or more Hugging Face CrossEncoder model names to evaluate.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/experiment_a_retrieval.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_experiment_a(
        data_dir=args.data_dir,
        index_name=args.index,
        database_url=args.database_url,
        reranker_models=args.rerankers,
        device=args.device,
        output_path=args.output,
    )
    print(format_markdown_report(result))
    print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
