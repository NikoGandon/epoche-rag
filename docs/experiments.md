# Experimental Results — Épochè (`epoche-rag`)

Complete protocol, 200-seed disjoint partition quantiles, `seed=42` cluster-bootstrap confidence intervals, 172-cluster deployment calibration, and data checksums for BEIR SciFact.

For architectural decisions and negative-result analysis, see [`docs/decisions.md`](decisions.md).

---

## 1. Dataset (BEIR SciFact)

- **Corpus**: 5,183 biomedical abstracts (1 passage = 1 abstract `title + text`, no chunking).
- **Splits**: `train` (809 queries, 919 judgments); `test` (300 queries, 339 judgments).
- **Hardware**: Apple M5 (MPS), macOS (`Darwin 27.2.0`), Python `3.12.16`.
- **Rerank score cache**: committed under `artifacts/score_cache/` (1,109 queries × top-20 RRF candidates for both `ms-marco-MiniLM-L-6-v2` and `BAAI/bge-reranker-base`, keyed by model + corpus SHA-256 + candidate config) so all abstention evaluations and the 200-seed sweep run in seconds with zero cross-encoder inference.

| File | SHA-256 |
|---|---|
| `scifact.zip` | `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165` |
| `scifact/corpus.jsonl` | `dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6` |
| `scifact/queries.jsonl` | `8ff84a7c903f722981cd8d595c022660140c51867b27608a6d4910db86080313` |
| `scifact/qrels/train.tsv` | `a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d` |
| `scifact/qrels/test.tsv` | `0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c` |

---

## 2. Experiment A — Retrieval Comparison

- **Index**: `scifact_full` (5,183 docs, 300 `test` queries).
- **Setup**: `BAAI/bge-small-en-v1.5` with BGE query prefix (`Represent this sentence for searching relevant passages: `), `bm25s` (Lucene BM25, English Snowball stemmer + stopwords), RRF (`k = 60`, top-100 per engine), cross-encoder over RRF top-20 (ranks 21..100 preserved behind).
- **Full artifact**: [`artifacts/experiment_a_retrieval.json`](../artifacts/experiment_a_retrieval.json).

| Variant | nDCG@10 | MRR@10 | Recall@5 | Recall@20 | Recall@100 | Latency P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Dense (`bge-small-en-v1.5` + prefix, pgvector HNSW) | 0.7111 | 0.6811 | 0.7557 | 0.8697 | 0.9417 | 7.56 / 8.71 |
| BM25 (`bm25s` `k1=1.5, b=0.75`, stem + stopwords) | 0.6863 | 0.6492 | 0.7362 | 0.8569 | 0.9127 | 0.22 / 0.26 |
| **Hybrid RRF (top-100, k=60)** | **0.7221** | **0.6873** | **0.7664** | **0.8902** | **0.9683** | **7.87 / 9.05** |
| Hybrid RRF + `ms-marco-MiniLM-L-6-v2` (top-20) | 0.7022 | 0.6677 | 0.7472 | 0.8902 | 0.9683 | 135.50 / 137.38 |
| Hybrid RRF + `BAAI/bge-reranker-base` (top-20) | 0.7231 | 0.6906 | 0.7759 | 0.8902 | 0.9683 | 871.33 / 957.86 |
| *BEIR reference (Elasticsearch BM25)* | *~0.665* | — | — | — | — | *(+0.0213)* |

### Paired Differences (95% bootstrap CI, 10,000 resamples, `seed=42`)

| Comparison (`B - A`) | Δ nDCG@10 [95% CI] | Δ MRR@10 [95% CI] | Δ Recall@5 [95% CI] |
|---|---:|---:|---:|
| **Hybrid RRF vs BM25** | **+0.0358 [+0.0151, +0.0560] \*** | **+0.0381 [+0.0144, +0.0620] \*** | +0.0302 [+0.0009, +0.0594] \* |
| Hybrid RRF vs Dense | +0.0110 [-0.0094, +0.0315] | +0.0063 [-0.0180, +0.0302] | +0.0107 [-0.0197, +0.0420] |
| Hybrid + `MiniLM-L-6-v2` vs Hybrid RRF | -0.0198 [-0.0457, +0.0059] | -0.0197 [-0.0516, +0.0119] | -0.0192 [-0.0600, +0.0214] |
| Hybrid + `bge-reranker-base` vs Hybrid RRF | +0.0010 [-0.0227, +0.0253] | +0.0032 [-0.0250, +0.0326] | +0.0095 [-0.0242, +0.0433] |

---

## 3. Component-Disjoint Unanswerable Protocol

- **Isolated index**: `scifact_abstention` (4,979 docs, 204 removed from 172 connected components of the joint train+test bipartite graph).
- **Why repartition the 172 removed components?** In the raw BEIR `train`/`test` split, 49 of the 74 removed components containing `test` queries (`55/89` queries) were `mixed` components that also contained `train` queries. Using `train` to calibrate τ and `test` to measure FAR therefore shared 49 components across calibration and evaluation.
- **Disjoint partition**: all **172** removed unanswerable components (323 queries total across `train` and `test`) are randomly partitioned into **115 calibration components (~2/3)** and **57 evaluation components (~1/3)**, keeping each whole component strictly on one side (`cal_components ∩ eval_components = ∅`, verified by unit test). Answerable coverage is always measured on the exact same **211** `test` answerable queries (`575` `train` answerable queries remain on the calibration side).

---

## 4. Repeated Disjoint Partition — 200 Seeds (`115` cal / `57` eval clusters, `211` answerable)

Reported as **median `[p05, p95]`** across `seeds = 0..199` (`artifacts/experiment_b_extensions.json`, key `repeated_partition_200_seeds`):

| Variant | τ median `[p05, p95]` | Coverage (`/211`) | Query FAR | Component FAR (`/57`) | Global Precision |
|---|---:|---:|---:|---:|---:|
| `dense_cosine` (empirical, cal FAR ≤ 5%) | `0.8379` `[0.8316, 0.8391]` | 24.2% `[23.2%, 28.5%]` | 4.3% `[0.9%, 11.4%]` | 5.3% `[1.8%, 14.0%]` | 89.3% `[81.9%, 96.0%]` |
| `dense_cosine` (cluster conformal `m=1`, `k≤1/115`) | `0.9544` `[0.8621, 0.9544]` | **0.0%** `[0.0%, 12.3%]` | 0.0% `[0.0%, 3.9%]` | **0.0%** `[0.0%, 3.5%]` | 0.0% `[0.0%, 86.4%]` |
| `dense_cosine` (cluster conformal `m=3`, `k=0/115`) | `0.9544` `[0.8621, 0.9544]` | **0.0%** `[0.0%, 12.3%]` | 0.0% `[0.0%, 3.9%]` | **0.0%** `[0.0%, 3.5%]` | 0.0% `[0.0%, 86.4%]` |
| `bge-reranker-base` (empirical, cal FAR ≤ 5%) | `0.9701` `[0.9457, 0.9761]` | 26.5% `[25.1%, 32.7%]` | 4.4% `[0.9%, 10.2%]` | 7.0% `[1.8%, 14.0%]` | 90.2% `[83.6%, 96.4%]` |
| `bge-reranker-base` (cluster conformal `m=1`, `k≤1/115`) | `0.9995` `[0.9937, 0.9995]` | **4.3%** `[4.3%, 17.1%]` | 0.0% `[0.0%, 3.4%]` | **0.0%** `[0.0%, 5.3%]` | 100.0% `[90.0%, 100.0%]` |
| `bge-reranker-base` (cluster conformal `m=3`, `k=0/115`) | `0.9995` `[0.9937, 0.9995]` | **4.3%** `[4.3%, 17.1%]` | 0.0% `[0.0%, 3.4%]` | **0.0%** `[0.0%, 5.3%]` | 100.0% `[90.0%, 100.0%]` |
| `multisignal_fast` (7 signals, emp. OOF)\* | `0.9298` `[0.9108, 0.9474]` | 22.8% `[16.6%, 29.9%]` | 3.7% `[0.0%, 11.1%]` | 5.3% `[0.0%, 12.3%]` | 92.2% `[83.1%, 100.0%]` |
| `multisignal_fast` (7 signals, conf. OOF `m=1`)\* | `0.9824` `[0.9713, 0.9952]` | **4.7%** `[1.4%, 9.5%]` | 0.0% `[0.0%, 1.9%]` | **0.0%** `[0.0%, 3.5%]` | 100.0% `[90.0%, 100.0%]` |

*\*Learned gates only: 141/211 answerable test queries share a connected component with `train` (see § 7).*

---

## 5. Single Reference Split (`seed=42`, `cal=209 q / 115 clusters`, `eval=114 q / 57 clusters`)

All 95% confidence intervals use **cluster bootstrap** over the 230 evaluation components (10,000 resamples). Full artifacts: [`artifacts/experiment_b_abstention.json`](../artifacts/experiment_b_abstention.json) and [`artifacts/experiment_b_extensions.json`](../artifacts/experiment_b_extensions.json).

### Empirical Gates (Experiment B — calibration FAR ≤ 5%)

| Gate (τ frozen on `cal`) | Query FAR (`/114`) | Component FAR (`/57`) | Coverage (`/211`) | Global Precision | Abstention F1 | AUROC *(desc.)* |
|---|---:|---:|---:|---:|---:|---:|
| **`bge-reranker-base`** *(cal winner, `τ=0.9651`)* | 7.0% (8/114) `[2.0%, 12.9%]` | 10.5% (6/57) `[3.5%, 19.3%]` | 27.5% (58/211) `[20.8%, 34.8%]` | 86.4% `[75.8%, 95.3%]` | 0.5684 `[0.4771, 0.6475]` | 0.6960 |
| `dense_cosine` *(baseline, `τ=0.8387`)* | 2.6% (3/114) `[0.0%, 6.1%]` | 5.3% (3/57) `[0.0%, 12.3%]` | 23.2% (49/211) `[17.0%, 30.1%]` | 92.3% `[84.1%, 98.4%]` | 0.5736 `[0.4815, 0.6540]` | 0.7109 |

- **Paired cluster-bootstrap difference (`bge-reranker-base - dense_cosine`, 95% CI)**:
  - `Δ FAR = +4.39 pts [-1.14%, +10.57%]`, `Δ Coverage = +4.27 pts [-2.04%, +10.65%]`, `Δ Abstention F1 = -0.0053 [-0.0389, +0.0273]` (all include 0).

### Extensions (`seed=42`: Cluster-Conformal LTT & Multi-Signal Logistic OOF)

| Variant (`eval`, τ frozen on `cal`) | Calib. (`k/115` clusters) | Query FAR (`/114`) | Component FAR (`/57`) | Coverage (`/211`) | Global Precision | AUROC *(desc.)* |
|---|---:|---:|---:|---:|---:|---:|
| `dense_cosine` — Cluster Conformal (`m=1`, ~8 ms) | `1/115` (`τ=0.9544`) | 0.0% (0/114) | 0.0% (0/57) | 0.0% (0/211) | — | 0.7109 |
| `bge-reranker-base` — Cluster Conformal (`m=1`, ~870 ms) | `1/115` (`τ=0.9995`) | 0.0% (0/114) | 0.0% (0/57) | 4.3% (9/211) | 100.0% | 0.6960 |
| `multisignal_fast` (7 signals, ~8 ms) — emp. OOF | `10/209` q (`τ=0.9346`) | 0.9% (1/114) | 1.8% (1/57) | 19.4% (41/211) | 97.6% | **0.7763** |
| `multisignal_fast` (7 signals, ~8 ms) — conf. approx. OOF | `1/115` (`τ=0.9853`) | 0.9% (1/114) | 1.8% (1/57) | 2.8% (6/211) | 85.7% | **0.7763** |
| `multisignal_full` (10 signals, +rerank) — emp. OOF | `10/209` q (`τ=0.9358`) | 0.9% (1/114) | 1.8% (1/57) | 21.3% (45/211) | 97.8% | 0.7773 |
| `multisignal_full` (10 signals, +rerank) — conf. approx. OOF | `1/115` (`τ=0.9829`) | 0.9% (1/114) | 1.8% (1/57) | 2.4% (5/211) | 83.3% | 0.7773 |

- **Standardized weights (`multisignal_fast`, `seed=42`)**: `dense_std_top5 (+0.81)`, `bm25_margin_ratio (+0.57)`, `top5_overlap (+0.44)`, `bm25_top1_log (+0.10)`, `rank_agreement (-0.01)`, `dense_top1 (-0.08)`, `dense_margin (-0.22)`.
- *(Note: AUROC values on the disjoint `seed=42` eval set are not directly comparable to the earlier raw `test` split because the evaluation unanswerable set differs: 114 queries across 57 disjoint components vs 89 queries across 74 components.)*

---

## 6. Deployment Calibration — All 172 Unanswerable Components (Served by the API)

When deploying the API (`src/epoche/config.py`), all **172** independent unanswerable components (323 queries) are used for cluster-conformal LTT calibration (`α = 5%`, `δ = 5%`), controlling $P(\ge 1\text{ false answer in a random unanswerable component}) \le 5\%$ with probability $\ge 95\%$ under component exchangeability:

| API Profile / Gate | Variant | Budget (`k/172` clusters) | Clopper-Pearson UCB | Frozen Threshold τ |
|---|---|---:|---:|---:|
| **`fast`** (`dense_cosine`, default) | **Single gate (`m=1`)** | **`3/172`** | **`0.0445`** | **`0.8621343024728965`** |
| `fast` (`dense_cosine`) | Bonferroni (`m=3`) | `2/172` | `0.0443` | `0.8685175337174494` |
| **`rerank`** (`bge-reranker-base`, default) | **Single gate (`m=1`)** | **`3/172`** | **`0.0445`** | **`0.9945446252822876`** |
| `rerank` (`bge-reranker-base`) | Bonferroni (`m=3`) | `2/172` | `0.0443` | `0.9956378340721130` |

---

## 7. Known Limitations

1. **Answerable component overlap for learned gates**: **141/211** answerable `test` queries share a connected component with `train` answerable queries. This does **not** affect fixed-score gates (`dense_cosine`, `bge-reranker-base`), whose calibration uses unanswerable components only (`cal ∩ eval = ∅`), nor does it affect unanswerable FAR — but it can make `multisignal_fast` / `multisignal_full` coverage estimates slightly optimistic because their logistic weights are trained on `train` answerables.
2. **Component-level vs query-level guarantee**: Clopper-Pearson LTT certifies the **component-level** false answer rate $P(\ge 1\text{ false answer in a random unanswerable component}) \le \alpha$ under component exchangeability with this synthetic removal protocol — not per individual query, and not automatically on arbitrary out-of-domain user queries.
3. **Query distribution shift (*claims* vs keywords / open questions)**: SciFact only contains declarative biomedical claims, and retrieval models measure *relevance*, not *answerability*. Under `fast` (`τ = 0.8621`), `"microRNA"` (`0.856`) and `"What is Dicer required for?"` (`0.648`) both abstain; in `rerank` mode, negations (*better outcomes* vs *poorer prognosis*) still pass with the same abstract.
4. **Incomplete BEIR annotations**: unannotated abstracts in the corpus can partially support a query labeled unanswerable.
5. **Exhausted SciFact benchmark**: multiple post-hoc extensions have been evaluated on SciFact; validating any future semantic verification stage (NLI) requires a **fresh second dataset**.
6. **API index mismatch**: `/v1/query` serves `scifact_full` (5,183 docs) with thresholds calibrated on `scifact_abstention` (4,979 docs).
