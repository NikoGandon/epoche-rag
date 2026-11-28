# Épochè (`epoche-rag`)

[![CI](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml) · **English** | [Français](README.fr.md)

> **ἐποχή** (*épochè*): in Greek skepticism, suspending judgment when evidence is insufficient. **Épochè is the calibrated abstention gate before the G in RAG.**

**TL;DR** — Without an LLM, a retrieval score cannot certify low-risk answers on SciFact: certified gates answer only 0–5% of answerable questions (median), while uncertified thresholds answer ~25% but exceed the 5% error target in many splits. The gap between the two comes from the small number of independent unanswerable examples; the ~25% ceiling itself comes from the retrieval signal.

**How far can a search engine know it cannot answer, without an LLM?**
On BEIR SciFact (172 independent unanswerable connected components partitioned disjointly across 200 random seeds: 115 cal / 57 eval, zero component overlap, 211 answerable test queries):
- **Empirical retrieval thresholds** (~5% cal FAR) reach **24.2%–26.5% median coverage**, but their **95th-percentile component FAR spikes to 14.0%**.
- **Cluster-conformal LTT** ($\alpha = 5\%$, $\delta = 5\%$) keeps **95th-percentile component FAR at 3.5%–5.3%**, at the cost of collapsing median coverage to **0.0%–4.7%** (up to 12.3%–17.1% at p95) on 115 calibration clusters.

> **Scope of the conformal guarantee**: Clopper-Pearson LTT bounds the **component-level** false answer rate — $P(\ge 1\text{ false answer in a random unanswerable component}) \le \alpha$ with probability $\ge 1 - \delta$ under component exchangeability with this synthetic protocol — **not** per individual query.

![Non-LLM abstention on BEIR SciFact — FAR vs coverage curve](docs/risk_coverage.png)

## 200-Seed Disjoint Evaluation (115 cal / 57 eval clusters, `cal ∩ eval = ∅`, 211 test answerable)

Values show **median `[p05, p95]`** across 200 random disjoint partitions of the 172 unanswerable components:

| Gate (calibrated on 115 clusters, eval on 57 disjoint clusters) | Eval Latency | Coverage (`/211`) | Query FAR | Component FAR (`/57`) |
|---|---:|---:|---:|---:|
| `dense_cosine` (empirical, cal FAR ≤ 5%) | ~8 ms | 24.2% `[23.2%, 28.5%]` | 4.3% `[0.9%, 11.4%]` | 5.3% `[1.8%, 14.0%]` |
| `dense_cosine` (cluster conformal LTT, `m=1`) | ~8 ms | **0.0%** `[0.0%, 12.3%]` | 0.0% `[0.0%, 3.9%]` | **0.0%** `[0.0%, 3.5%]` |
| `bge-reranker-base` (empirical, cal FAR ≤ 5%) | ~870 ms | 26.5% `[25.1%, 32.7%]` | 4.4% `[0.9%, 10.2%]` | 7.0% `[1.8%, 14.0%]` |
| `bge-reranker-base` (cluster conformal LTT, `m=1`) | ~870 ms | **4.3%** `[4.3%, 17.1%]` | 0.0% `[0.0%, 3.4%]` | **0.0%** `[0.0%, 5.3%]` |
| `multisignal_fast` (7 QPP signals, emp. OOF)\* | ~8 ms | 22.8% `[16.6%, 29.9%]` | 3.7% `[0.0%, 11.1%]` | 5.3% `[0.0%, 12.3%]` |
| `multisignal_fast` (7 QPP signals, conf. OOF `m=1`)\* | ~8 ms | **4.7%** `[1.4%, 9.5%]` | 0.0% `[0.0%, 1.9%]` | **0.0%** `[0.0%, 3.5%]` |

*\*Learned gates only: 141/211 answerable test queries share a connected component with `train` (fixed-score gates `dense_cosine` and `bge-reranker-base` are unaffected). Full `seed=42` tables, 95% cluster-bootstrap CIs, and Bonferroni `m=3` sensitivity: [`docs/experiments.md`](docs/experiments.md).*

## Key Findings

- **RRF beats or matches cross-encoders at 110× lower latency**: Hybrid RRF (`pgvector` HNSW + `bm25s`, ~8 ms) reaches `nDCG@10 = 0.722` (+3.6 pts vs BM25, 95% CI `[+1.5, +5.6]`). `MiniLM-L-6-v2` degrades retrieval (-2.0 pts) and `bge-reranker-base` adds +0.1 pt for ~870 ms.
- **`pgvector` silent cap pitfall**: HNSW defaults to `hnsw.ef_search = 40`, silently truncating `LIMIT 100` queries to 40 results. Setting `SET LOCAL hnsw.ef_search = max(40, top_k)` lifts dense `Recall@100` by **+3.7 pts** (`0.904 → 0.942`).
- **Why finite-sample certification needs both more clusters and a stronger signal**: on 115 independent clusters, Clopper-Pearson (`α=5%`, `δ=5%`) allows at most `k=1/115` failures — a single high-scoring unanswerable outlier pushes `dense_cosine` to `τ=0.9544` (0% coverage). Calibrating on **all 172 clusters** for deployment relaxes the budget to `k=3/172` (`τ=0.8621` for `fast`, `τ=0.9945` for `rerank`), while breaking past ~15–20% low-risk coverage likely requires semantic verification such as NLI (untested here; future work) evaluated on a fresh second dataset.

## Example

After `make reproduce` and `make api` (default `fast` profile: Hybrid RRF + 172-cluster conformal `dense_cosine` at `τ = 0.8621`, ~23 ms P50 / ~26 ms P95 API latency on Apple M5 with persistent PostgreSQL connection):

```bash
curl -s -X POST http://127.0.0.1:8000/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "ADAR1 binds to Dicer to cleave pre-miRNA.", "top_k": 1}'
```

```jsonc
{
  "status": "ANSWERABLE",
  "score": 0.8759,
  "threshold": 0.8621,
  "passages": [
    {"doc_id": "5953485", "title": "ADAR1 Forms a Complex with Dicer to Promote MicroRNA Processing and RNA-Induced Gene Silencing", "text": "..."}
  ]
}
```

```bash
curl -s -X POST http://127.0.0.1:8000/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "Vitamin D supplementation prevents fractures in elderly women.", "top_k": 1}'
```

```jsonc
{"status": "ABSTAINED", "score": 0.8032, "threshold": 0.8621, "passages": []}
```

`ANSWERABLE` means *"a relevant passage exists"*, **not** *"the claim is true"*: a claim and its negation pass identically with the same abstract. Judging entailment vs contradiction belongs to the next stage (NLI).

## Quickstart & API

Prerequisites: Docker (or OrbStack) and [`uv`](https://docs.astral.sh/uv/).

```bash
make reproduce   # sync, start pgvector, lint/type/test, run Exp A + B + extensions + plot (uses committed rerank cache)
make api         # default fast profile (172-cluster conformal dense_cosine, tau=0.8621, ~23 ms P50 API)
make api-rerank  # rerank profile (172-cluster conformal bge-reranker-base, tau=0.9945, ~870 ms/req)
```

- `GET /health` — PostgreSQL status and indexed document count.
- `POST /v1/search` — `mode`: `dense` | `bm25` | `hybrid_rrf` | `hybrid_rerank` (defaults to active profile), with per-stage latencies.
- `POST /v1/query` — returns `ANSWERABLE` with citable passages or `ABSTAINED` (`score`, `threshold`, `passages: []`). Both API profiles default to their 172-cluster conformal LTT (`m=1`, `k=3/172`, `ucb=0.0445`) thresholds (`EPOCHE_FAST_ABSTENTION_THRESHOLD` / `EPOCHE_ABSTENTION_THRESHOLD`).
- **CI**: `ruff`, `mypy --strict`, and `pytest` against live `pgvector/pgvector:pg16` with injected fake models (no weight downloads).

## Documentation & Related Project

- **Full tables, 200-seed quantiles, `seed=42` cluster-bootstrap CIs, limitations & SHA-256 checksums**: [`docs/experiments.md`](docs/experiments.md)
- **Architecture decisions & negative results**: [`docs/decisions.md`](docs/decisions.md)
- **Related project**: [Mêtis D0](https://github.com/NikoGandon/metis-d0) audits documents with LLM agents whose citations are verified verbatim before any judgment. Épochè handles the step before: deciding, without an LLM, whether enough evidence exists to answer.

## License

[MIT](LICENSE)
