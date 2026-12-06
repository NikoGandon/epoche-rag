# Experimental Results — Épochè (`epoche-rag`)

Complete protocol, 200-seed disjoint partition quantiles, `seed=42` cluster-bootstrap confidence intervals, Experiment C LOCO calibration (572 components on `scifact_full`), label-noise audit, Experiment D NLI verifier (BEIR SciFact + SciFact-Open blind transfer), Experiment E pre-registered confirmation test of the two-stage rerank → NLI gate on CLIMATE-FEVER, and data checksums.

For architectural decisions and negative-result analysis, see [`docs/decisions.md`](decisions.md).

---

## 1. Dataset (BEIR SciFact)

- **Corpus**: 5,183 biomedical abstracts (1 passage = 1 abstract `title + text`, no chunking; canonical DB SHA-256 `761276df4f7e996dda40ab89eff7a5a81a64ffc07f94f1791a1d3088fee3b5ec`).
- **Splits**: `train` (809 queries, 919 judgments); `test` (300 queries, 339 judgments).
- **Hardware & determinism**:
  - Experiments A and B were originally run on Apple M5 (MPS), macOS (`Darwin 27.2.0`), Python `3.12.16`.
  - Experiment C and the deployed API default to **CPU `float32`** with **exact dense search** (`exact_dense_search=True`) and **pinned Hugging Face revisions** (`BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `BAAI/bge-reranker-base@2cfc18c9415c912f9d8155881c133215df768a70`). CPU vs MPS score drift is at most `3e-6` with zero flipped gate decisions.
- **Rerank score caches**: committed under `artifacts/score_cache/` — both Experiment B query-level top-20 caches (`ms-marco-MiniLM-L-6-v2` and `BAAI/bge-reranker-base`) and Experiment C's CPU pair-level cache (`pairs__bge-reranker-base__f5ac031e53f1.json`) — so all abstention evaluations and 200-seed sweeps run in seconds with zero cross-encoder inference.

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

## 6. Experiment C — LOCO Virtual Calibration on All 572 Components (`scifact_full`)

Experiment B showed that calibrating PAC-LTT on only `115` independent components (`k ≤ 1/115`) collapses median coverage to `0–4%`, while serving `scifact_full` (5,183 docs) with thresholds calibrated on `scifact_abstention` (4,979 docs) introduced an index mismatch.

**Protocol (`loco_virtual_v1`, full artifact [`artifacts/experiment_c_loco.json`](../artifacts/experiment_c_loco.json))**:
- For **every** connected component $c$ of the joint train+test bipartite graph (**572** components, **1,109** queries: 400 non-removed components $N$ + 172 really removed components $R$), exclude $c$'s own documents `docs(c)` from the candidate lists retrieved on the served `scifact_full` index (CPU `float32`, exact dense search, pinned revisions).
- This produces **572** virtual unanswerable component units (each scored by $\max_{q \in c} \text{score}(q)$) calibrated directly on `scifact_full`, increasing the effective calibration sample size by **3.3×** (`172 → 572`).
- Three calibration rules are compared at $\alpha = 5\%$ (and $\delta = 5\%$ for PAC-LTT):
  - **PAC-LTT (`pac_ltt`)**: high-probability Clopper-Pearson upper bound $\le \alpha$ ($P(\text{true FAR} > \alpha) \le \delta$).
  - **Marginal split conformal (`marginal`)**: classical split conformal guaranteeing $\mathbb{E}[\text{true FAR}] \le \alpha$ in expectation over the calibration draw, with explicit violation probability $P(\text{true FAR} > \alpha)$.
  - **Empirical (`empirical`)**: smallest $\tau$ with calibration FAR $\le \alpha$ (no finite-sample guarantee).

### E1 — Distributional Equivalence (400 Virtual Non-Removed vs 172 Real Unanswerable)

Two-sample Kolmogorov-Smirnov test with 10,000 permutations (`seed=0`):

| Gate | KS Distance | Permutation $p$-value | Virtual q50 / q95 / q99 | Real q50 / q95 / q99 |
|---|---:|---:|---:|---:|
| `dense_cosine` (`fast`) | `0.0607` | **`0.735`** | `0.7723` / `0.8495` / `0.8727` | `0.7693` / `0.8385` / `0.8640` |
| `bge-reranker-base` (`rerank`) | `0.0728` | **`0.518`** | `0.3800` / `0.9808` / `0.9972` | `0.3244` / `0.9751` / `0.9949` |

No statistically significant divergence is observed between virtual and real unanswerable component distributions; virtual upper tails are slightly heavier, making LOCO calibration mildly conservative on real unanswerables.

### E2 — External Validation (Calibrate on 400 Virtual Components, Evaluate on 172 Real Removed)

Oracle 95th-percentile FAR noise band for a gate with true FAR = 5% on 172 units: **`8.14%`**.

| Gate & Rule (calibrated on 400 virtual components) | $\tau$ | Calib. (`k/400`) | Real Component FAR (`/172`) `[95% CI]` | Real Query FAR (`/323`) | Coverage (`/211`) |
|---|---:|---:|---:|---:|---:|
| `dense_cosine` — **PAC-LTT** ($\alpha=\delta=5\%$) | `0.8575` | `12/400` (UCB `0.0482`) | **1.7%** (3/172) `[0.4%, 5.0%]` | 1.5% (5/323) | **13.7%** (29/211) |
| `dense_cosine` — Marginal ($\alpha=5\%$) | `0.8501` | `19/400` (viol. `46.8%`) | **2.3%** (4/172) `[0.6%, 5.8%]` | 1.9% (6/323) | **16.6%** (35/211) |
| `bge-reranker-base` — **PAC-LTT** ($\alpha=\delta=5\%$) | `0.9929` | `12/400` (UCB `0.0482`) | **2.3%** (4/172) `[0.6%, 5.8%]` | 1.5% (5/323) | **18.5%** (39/211) |
| `bge-reranker-base` — Marginal ($\alpha=5\%$) | `0.9810` | `19/400` (viol. `46.8%`) | **2.3%** (4/172) `[0.6%, 5.8%]` | 1.9% (6/323) | **23.7%** (50/211) |

*(Empirical thresholds on 400 units match marginal to 1 ULP and yield identical E2 counts.)*

### E3 — Repeated Disjoint Partition on 572 Virtual Components (200 Seeds: 381 Cal / 191 Eval)

Reported as **median `[p05, p95]`** across `seeds = 0..199`. Oracle 95th-percentile FAR noise band on 191 units at true FAR = 5%: **`7.85%`**.

| Gate & Rule (`381` cal / `191` eval) | $\tau$ median `[p05, p95]` | Coverage median `[p05, p95]` | Component FAR median `[p05, p95]` | Mean Comp. FAR | Seeds > Oracle Band |
|---|---:|---:|---:|---:|---:|
| `dense_cosine` — **PAC-LTT** | `0.8563` `[0.8504, 0.8608]` | **13.7%** `[9.3%, 18.4%]` | **2.6%** `[1.0%, 5.8%]` | **2.9%** | `0.0%` |
| `dense_cosine` — Marginal | `0.8484` `[0.8434, 0.8504]` | **17.6%** `[13.0%, 22.8%]` | **4.7%** `[2.1%, 7.4%]` | **4.8%** | `3.0%` |
| `bge-reranker-base` — **PAC-LTT** | `0.9929` `[0.9853, 0.9954]` | **17.0%** `[12.3%, 22.8%]` | **2.6%** `[0.5%, 5.8%]` | **2.9%** | `0.0%` |
| `bge-reranker-base` — Marginal | `0.9794` `[0.9767, 0.9837]` | **25.1%** `[20.8%, 30.2%]` | **4.7%** `[2.1%, 8.4%]` | **5.1%** | `6.0%` |

### E4 — Deployment Calibration on All 572 Components (Served by the API)

All four manifests are committed under `calibration/` and verified against the served corpus SHA-256, pinned model revisions, CPU device, and exact dense search at API startup (`GET /v1/calibration`). `make api` and `make api-rerank` serve **PAC-LTT** by default (and `src/epoche/config.py` fallback thresholds match):

| API Profile / Manifest | Guarantee | Budget (`k/572`) | Bound / Viol. Prob. | Frozen Threshold $\tau$ | Deployed Coverage (`/211`) |
|---|---|---:|---:|---:|---:|
| **`fast`** — [`calibration/fast.pac_ltt.json`](../calibration/fast.pac_ltt.json) *(default)* | **PAC-LTT** ($\alpha=\delta=5\%$) | **`19/572`** | **UCB `0.0484`** | **`0.8526199968230738`** | **15.6%** (33/211) |
| `fast` — [`calibration/fast.marginal.json`](../calibration/fast.marginal.json) | Marginal ($\alpha=5\%$) | `27/572` | Marg. `0.0489` (viol. `42.7%`) | `0.8483973326209449` | 16.6% (35/211) |
| **`rerank`** — [`calibration/rerank.pac_ltt.json`](../calibration/rerank.pac_ltt.json) *(default)* | **PAC-LTT** ($\alpha=\delta=5\%$) | **`19/572`** | **UCB `0.0484`** | **`0.9908207058906555`** | **19.0%** (40/211) |
| `rerank` — [`calibration/rerank.marginal.json`](../calibration/rerank.marginal.json) | Marginal ($\alpha=5\%$) | `27/572` | Marg. `0.0489` (viol. `42.7%`) | `0.9794397950172425` | 24.2% (51/211) |

*(Previous 172-component deployment thresholds on `scifact_abstention`, kept for reference: `fast` `τ = 0.8621343024728965`, `rerank` `τ = 0.9945446252822876`, `k = 3/172`, UCB `0.0445`.)*

### Label-Noise Audit & Sensitivity ([`evals/label_noise_audit.json`](../evals/label_noise_audit.json))

The 25 highest-scoring queries labeled unanswerable in `scifact_abstention` (union of top-15 exact dense cosine and top-15 `bge-reranker-base`) were audited against their best retrieved unannotated abstract:
- **3 high-confidence label-noise cases**: queries `213` (`REFUTES`, doc `27054878`), `214` (`SUPPORTS`, doc `27054878`), and `224` (`SUPPORTS`, doc `952111`).
- **Why Experiment B collapsed `dense_cosine` to 0%**: query `224` held the single highest unanswerable score in both dense (`0.9544`) and rerank (`0.9995`), so under the 115-cluster PAC-LTT budget (`k ≤ 1/115`) that single unannotated-support outlier forced `τ = 0.9544`.
- **Sensitivity in Experiment C (`n = 571` units after excluding `213, 214, 224`)**: with 572 LOCO units (`k = 19`), the deployed PAC-LTT thresholds (`0.8526` and `0.9908`), deployed coverage (`15.6%` / `19.0%`), and E2/E3 results are **unchanged** — larger sample size makes PAC-LTT robust to isolated annotation noise.

---

## 7. Experiment D — NLI Semantic Verifier (BEIR SciFact LOCO + SciFact-Open Blind Transfer)

- **Question**: does a deterministic, non-generative NLI verifier break the ~20–25% coverage ceiling left by retrieval scores in Experiments B and C?
- **Verifier**: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (revision `6f5cf0a2…`, trained on MNLI/FEVER/ANLI, never on SciFact), CPU `float32`, premise = abstract, hypothesis = claim, `truncation="only_first"`, labels resolved from `config.id2label` (`src/epoche/nli.py`). Sanity check: query `224` vs doc `952111` → `P(entail) = 0.999`; `213` vs `27054878` → `P(contradict) = 0.994`.
- **Pre-registered primary gate (`nli_top10`)**, frozen before SciFact-Open was inspected: score $= \max_{d \in \text{RRF top-10}} \big(1 - P(\text{neutral} \mid d, \text{claim})\big)$, PAC-LTT ($\alpha = \delta = 5\%$) on the same 572 LOCO components as Experiment C. Secondary variants (`nli_top5`, `nli_top10_max_decisive`) reuse the same cached 3-class triplets. Three **post-hoc** two-stage diagnostics were added after the results (`rr1_nli`: NLI on the rerank top-1; `rr1_prod`: rerank top-1 score × its NLI answerability; `max_prod`: best rerank × NLI product in the top-10) and are labeled as such in the artifact.
- **Full artifact**: [`artifacts/experiment_d_nli.json`](../artifacts/experiment_d_nli.json) (`make eval-d`; not part of `make reproduce` because it downloads the 287 MB SciFact-Open archive).

### D-A — BEIR SciFact, Experiment C Protocol (PAC-LTT, 572 LOCO Components, `211` Test Answerable)

| Gate | AUROC *(211 test vs 323 real unans. queries)* | KS $p$ *(virtual vs real)* | E2 real FAR (`/172`) `[95% CI]` | E3 coverage median `[p05, p95]` | E4 deployed coverage |
|---|---:|---:|---:|---:|---:|
| `dense_cosine` *(Exp. C)* | 0.699 | 0.74 | 1.7% (3) `[0.4%, 5.0%]` | 13.7% `[9.3%, 18.4%]` | 15.6% (33/211) |
| `bge-reranker-base` *(Exp. C)* | 0.711 | 0.52 | 2.3% (4) `[0.6%, 5.8%]` | 17.0% `[12.3%, 22.8%]` | **19.0%** (40/211) |
| **`nli_top10`** *(pre-registered primary)* | **0.597** | 0.073 | 3.5% (6) `[1.3%, 7.4%]` | **6.1%** `[3.4%, 9.4%]` | **7.6%** (16/211) |
| `nli_top5` | 0.621 | 0.27 | 2.9% (5) `[1.0%, 6.7%]` | 6.4% `[3.6%, 10.0%]` | 8.1% (17/211) |
| `nli_top10_max_decisive` | 0.597 | **0.041** | 3.5% (6) `[1.3%, 7.4%]` | 5.1% `[2.4%, 7.8%]` | 7.1% (15/211) |
| `rr1_nli` *(post-hoc)* | 0.678 | 0.78 | 3.5% (6) `[1.3%, 7.4%]` | 8.1% `[4.5%, 12.4%]` | 9.0% (19/211) |
| `rr1_prod` *(post-hoc)* | 0.717 | 0.98 | 2.3% (4) `[0.6%, 5.8%]` | 17.6% `[12.6%, 25.1%]` | 18.5% (39/211) |
| `max_prod` *(post-hoc)* | 0.706 | 0.59 | 2.3% (4) `[0.6%, 5.8%]` | 18.0% `[12.8%, 25.0%]` | 18.5% (39/211) |

- **Pre-registered hypothesis rejected on SciFact**: NLI alone separates answerable from unanswerable claims *worse* than retrieval (AUROC `0.60` vs `0.70`), and certified coverage halves (`7.6%` vs `15.6%–19.0%`).
- **Why — NLI saturation on a dense biomedical corpus**: among the RRF top-10, the verifier almost always finds an abstract it judges decisive. The median `nli_top10` score of the **real unanswerable** claims is already `0.943` (virtual: `0.929`), so the PAC threshold is pushed to `τ = 0.9985`.
- **LOCO exchangeability is weaker for NLI scores**: KS $p = 0.073$ for `nli_top10` and $p = 0.041$ for `nli_top10_max_decisive` (rejected at 5%), with real unanswerable scores slightly *higher* than virtual ones. Real FAR nonetheless stays under 5% in E2 (`3.5%`, upper CI `7.4%`).
- **Two-stage (relevance × NLI) adds nothing on SciFact**: `rr1_prod` / `max_prod` deploy at `18.5%`, matching `bge-reranker-base` alone (`19.0%`).

### D-B — SciFact-Open Blind Transfer (Thresholds Frozen on BEIR SciFact, PAC-LTT)

- **Data**: 279 expert claims disjoint from BEIR SciFact IDs (Wadden et al., 2022): **206 answerable**, **73 naturally unanswerable (NEI)** grouped into **61 source-paper clusters**; corpus = the 12,236 pooled candidate abstracts (all evidence documents + hard-negative distractors), ingested as index `scifact_open` with the same pinned stack. One claim (`87`) duplicates a BEIR SciFact claim text; the de-duplicated variant changes no conclusion.
- **Retrieval on the 206 answerable claims**: dense `nDCG@10 = 0.670`, Hybrid RRF `0.662` (`Recall@100` `0.974` / `0.992`).
- **Natural-NEI noise band**: an oracle gate with true FAR = 5% would show up to `9.8%` observed cluster FAR (95th percentile on 61 clusters); none of the FARs below are statistically distinguishable from 5%.

| Gate (τ frozen on BEIR SciFact LOCO) | AUROC *(206 ans. vs 73 NEI)* | NEI cluster FAR (`/61`) `[95% CI]` | Coverage (`/206`) | Evidence-grounded coverage¹ | Oracle coverage at ≤5% NEI FAR² |
|---|---:|---:|---:|---:|---:|
| `dense_cosine` | 0.673 | **8.2%** (5) `[2.7%, 18.1%]` | 22.3% | 17.5% | 19.9% |
| `bge-reranker-base` | 0.790 | 4.9% (3) `[1.0%, 13.7%]` | 25.2% | 21.8% | 19.9% |
| **`nli_top10`** *(primary)* | 0.733 | 0.0% (0) `[0.0%, 5.9%]` | 19.4% | 13.6% | 26.2% |
| `nli_top5` | 0.768 | 0.0% (0) `[0.0%, 5.9%]` | 19.4% | 13.6% | 24.8% |
| `rr1_nli` *(post-hoc)* | 0.816 | 0.0% (0) `[0.0%, 5.9%]` | 18.0% | 15.0% | **41.7%** |
| `rr1_prod` *(post-hoc)* | 0.828 | 6.6% (4) `[1.8%, 15.9%]` | 32.5% | 28.2% | 27.7% |
| `max_prod` *(post-hoc)* | **0.836** | 6.6% (4) `[1.8%, 15.9%]` | 35.0% | 30.1% | 29.6% |

*¹ Answered **and** the winning passage is an annotated evidence document. ² In-sample threshold chosen on the 61 NEI clusters themselves (3/61 false clusters): an optimistic ceiling, not a deployable result.*

- **Natural NEI behaves differently from synthetic removal**: on SciFact-Open, NLI ranks between dense and rerank (AUROC `0.73` vs `0.67` / `0.79`), and the post-hoc two-stage gates reach the best separability (`0.82–0.84`), with an in-sample ceiling up to `41.7%` coverage at 5% NEI FAR (`rr1_nli`).
- **Transfer of BEIR-calibrated thresholds is not verified**: the dense PAC threshold shows `8.2%` NEI cluster FAR (`5/61`), above α in point estimate but inside the noise band; NLI-based thresholds transfer conservatively (`0/61`) but at lower coverage.
- **In-domain recalibration** (LOCO on the 163 answerable-only SciFact-Open components, evaluated on the 73 natural NEI claims, 200 seeds): PAC median coverage `9.5%` (dense), `10.3%` (rerank), `5.7%` (`nli_top10`), `11.6%–11.7%` (`max_prod` / `rr1_prod`) — the small corpus limits the PAC budget again.
- **Conclusion**: the pre-registered NLI gate does **not** break the ceiling. The only promising signal, relevance-first two-stage verification on natural NEI claims, was found post hoc on the now-consumed SciFact-Open set and needed a pre-registered test on a third dataset. That test (Experiment E, §8) **refuted** it.

---

## 8. Experiment E — Pre-Registered Confirmation of the Two-Stage Rerank → NLI Gate (CLIMATE-FEVER)

- **Question**: does the two-stage gate, where `bge-reranker-base` picks the top-1 passage and DeBERTa NLI then checks whether it takes a position, beat rerank alone on a third dataset not derived from SciFact? Experiment D found this gate only post hoc, on SciFact-Open (§7, D-B).
- **Pre-registration**: [`docs/preregistration_experiment_e.md`](preregistration_experiment_e.md), committed as **`1669799`** before any CLIMATE-FEVER score was computed. The experiment ran **once** (`make eval-e`, clean tree, `n_boot = 10,000`, `seed = 0`), and the artifact records that hash.
  - **Gates**: two co-primary gates, `rr1_prod` = rerank(d\*) × (1 − P(neutral | d\*)) and `rr1_nli` = 1 − P(neutral | d\*), where d\* is the rerank top-1 within RRF top-10. The formulas are copied from `evals/run_nli_experiment.py`. Baselines: `dense` and `rerank`.
  - **Thresholds**: PAC-LTT (α = δ = 5 %) τ frozen on the 572 BEIR SciFact LOCO components, read from `artifacts/experiment_d_nli.json` and checked for exact equality. No CLIMATE-FEVER data touches a threshold.
- **Dataset**: CLIMATE-FEVER (Diggelmann et al., 2020), pinned commit `03de616`, SHA-256 `8a4b9032…`.
  - **Claims**: 1,535 real-world climate claims. 1,061 are answerable (654 `SUPPORTS`, 253 `REFUTES`, 154 `DISPUTED`) and **474 are natural NEI**: all 5 annotated Wikipedia sentences are `NOT_ENOUGH_INFO`.
  - **Corpus**: the 5,240 unique annotated sentences, indexed as `climate_fever` (`corpus_sha256 = 442d5ef5…`) with the same pinned CPU stack.
  - **Units**: NEI units are the connected components of the claim–sentence graph, giving **209 units** (deliberately conservative; one unit holds 253 NEI claims). Oracle band: **16/209 = 7.66 %**. Minimum detectable FAR gap: **+4.6 pts** at 80 % power.
  - **Why this dataset**: it was chosen over HealthVer (46 NEI units, MDE +11.7 pts), Check-COVID (its NEI is sentence-level: every NEI claim duplicates an answerable one), COVID-Fact (no NEI class) and ClimateCheck (gated).
  - **Licence**: the authors state no explicit licence, so the text is downloaded at run time and never committed. Artifacts hold only ids and scores.
- **Full artifact**: [`artifacts/experiment_e_climate_fever.json`](../artifacts/experiment_e_climate_fever.json); pair caches `pairs__bge-reranker-base__95d57b8f637d.json` (30,700 pairs) and `nli_pairs__DeBERTa-v3-base-mnli-fever-anli__bcc1549a2d10.json` (15,350 pairs). `make eval-e` is not part of `make reproduce`.
- **Retrieval** on the 1,061 answerable claims (gold = `SUPPORTS`/`REFUTES` sentences): dense `nDCG@10 = 0.400`, Hybrid RRF `0.431` (`Recall@100` `0.845` / `0.872`).

### E-A — Primary Metrics (τ Frozen on BEIR SciFact, PAC-LTT)

| Gate | AUROC *(1,061 ans. vs 474 NEI)* | NEI unit FAR (`/209`) `[95% CI]` | One-sided $p$ *(H0: FAR ≤ 5 %)* | Coverage (`/1,061`) | Evidence-grounded coverage¹ | ΔAUROC vs `rerank` `[97.5% CI]` |
|---|---:|---:|---:|---:|---:|---:|
| `dense_cosine` | **0.667** | 1.0% (2) `[0.1%, 3.4%]` | 1.00 | 10.3% (109) | 5.9% | — |
| `bge-reranker-base` | 0.658 | 6.7% (14) `[3.7%, 11.0%]` | 0.17 | **18.1%** (192) | 8.8% | — |
| **`rr1_prod`** *(co-primary)* | 0.606 | 1.9% (4) `[0.5%, 4.8%]` | 0.99 | 6.2% (66) | 4.0% | **−0.051** `[−0.089, −0.013]` |
| **`rr1_nli`** *(co-primary)* | 0.562 | 2.4% (5) `[0.8%, 5.5%]` | 0.98 | 4.6% (49) | 2.2% | **−0.095** `[−0.141, −0.049]` |

*¹ Answered **and** the winning passage is an annotated `SUPPORTS`/`REFUTES` sentence.*

### E-B — Pre-Registered Decision Rule

| Criterion (§7 of the pre-registration) | `rr1_prod` | `rr1_nli` |
|---|---|---|
| **S1** safety transfer: false NEI units ≤ 16 (oracle band) | ✅ 4/209, and FAR ≤ α **verified** (Clopper–Pearson upper bound ≤ 5 %, i.e. k ≤ 5) | ✅ 5/209, verified |
| **S2** ΔAUROC vs rerank, 97.5 % CI lower bound > 0 | ❌ `[−0.089, −0.013]` | ❌ `[−0.141, −0.049]` |
| **S3** coverage ≥ 10 % and ≥ rerank − 5 pts (rerank passes S1 at 18.1 %) | ❌ 6.2 % | ❌ 4.6 % |
| Refutation clause: S1 fails **or** the ΔAUROC CI lies entirely below 0 | met (CI < 0) | met (CI < 0) |

**Verdict (computed by code): `REFUTED`.** The two-stage rerank → NLI gate is **not confirmed**. On CLIMATE-FEVER both variants rank answerable vs NEI claims *significantly worse* than rerank alone. 99.9 % and 100 % of bootstrap replicates have ΔAUROC ≤ 0.

### E-C — Pre-Registered Secondary Analyses (Descriptive; Cannot Change the Verdict)

| Analysis | `dense_cosine` | `bge-reranker-base` | `rr1_prod` | `rr1_nli` |
|---|---:|---:|---:|---:|
| NEI query-level FAR (`/474`) | 1.7% (8) | 6.1% (29) | 1.1% (5) | 1.7% (8) |
| NEI FAR, `U_nei` units (`/271`, band 20) | 0.7% (2) | 7.0% (19) | 1.8% (5) | 1.8% (5) |
| NEI FAR, one unit per claim (`/474`, band 32) | 1.7% (8) | 6.1% (29) | 1.1% (5) | 1.7% (8) |
| Coverage / AUROC without `DISPUTED` (`/907`) | 10.4% / 0.667 | 18.7% / 0.655 | 6.3% / 0.605 | 4.7% / 0.563 |
| Frozen **marginal** τ: NEI unit FAR (`/209`) · coverage | 1.0% (2) · 11.2% | **8.6% (18)**, above band, $p = 0.018$ · 25.3% | 3.3% (7) · 9.5% | 2.9% (6) · 6.4% |
| Unit-level AUROC (ans. vs 209 NEI unit maxima) | 0.741 | 0.706 | 0.666 | 0.587 |
| ΔAUROC vs `dense` `[95% CI]` | — | — | −0.061 `[−0.095, −0.025]` | −0.105 `[−0.144, −0.065]` |
| In-sample oracle coverage at ≤ 5 % NEI unit FAR² | 21.4% | 13.3% | 10.9% | 9.2% |

*² Threshold chosen on the 209 NEI units themselves (10/209 false units): an optimistic ceiling, not a deployable result.*

- **Every secondary analysis agrees with the verdict.** No unit definition, answerable set, threshold rule or AUROC level puts a two-stage gate ahead of `rerank` or `dense`.

### E-D — Interpretation

- **The post-hoc SciFact-Open signal does not replicate; it reverses.** On SciFact-Open the two-stage gates had the best AUROC (`0.82–0.84` vs `0.79` for rerank). On CLIMATE-FEVER they have the worst (`0.56–0.61` vs `0.66–0.67`). This was the case where the NLI gates should have had the edge: the verifier was trained on FEVER-NLI, whose premises are Wikipedia sentences (pre-registration §9). Two explanations fit: post-hoc selection on a small, consumed set (61 clusters), or an effect specific to biomedical abstracts. This experiment cannot tell them apart, but either way the gate does not generalise.
- **The SciFact-frozen PAC thresholds transfer safely to natural NEI claims, for every gate.**
  - At the frozen PAC-LTT τ, all four gates stay within the 7.66 % noise band on 209 units.
  - `dense`, `rr1_prod` and `rr1_nli` are even **verified** below α (k ≤ 5).
  - `rerank` (6.7 %, $p = 0.17$) is compatible with 5 % but not verified.
  - The *marginal* rerank threshold does exceed the band (8.6 %, $p = 0.018$). Under domain shift, PAC-LTT's extra margin is what keeps the guarantee.
- **Safety, but no utility, for the two-stage gates**: they reach their low FAR by answering only 4.6–6.2 % of answerable claims, below the pre-registered 10 % floor. `dense` and `rerank` answer 10.3 % and 18.1 % at the same or acceptable risk.
- *Post hoc (not pre-registered)*: among the 43 single-label claims that `rr1_nli` answers, **39 are gold `REFUTES`** (base rate 253/907). It verifies with 95 % stance accuracy, but almost only by contradiction. On CLIMATE-FEVER, NLI "takes a position" mainly against contrarian claims and stays neutral on most supported ones, which weakens it as a general answerability signal.
- **Limits**:
  - NEI is defined only against each claim's 5 annotated sentences. Other sentences in the pooled corpus may support an NEI claim, which inflates every gate's FAR.
  - The S2 bootstrap treats claims as independent within each label. The unit-level AUROC gives the same ordering.
  - Wikipedia single-sentence passages differ in genre from SciFact abstracts.

#### Deviations from the Pre-Registration

- **None** in data, units, gates, thresholds, metrics or decision rule.
- **Clarification**: gates are computed from the pair-cache values as persisted, with NLI probabilities rounded to 6 decimals. That is the representation the SciFact thresholds were frozen from (e.g. `τ_rr1_nli = 0.997333`).
- **MDE precision**: the pre-registration's MDE values (+4.7 / +4.1 / +3.0 pts) were computed on a `5e-4` grid. Exact bisection gives +4.63 / +4.04 / +2.91 pts. No rule depends on them.
- **Added run guards**, which change no analysis: the runner aborts on any mismatch in the inference stack, dataset counts, corpus hash or frozen thresholds, and refuses to overwrite an existing artifact.

---

## 9. Known Limitations

1. **Answerable component overlap for learned gates**: **141/211** answerable `test` queries share a connected component with `train` answerable queries. This does **not** affect fixed-score gates (`dense_cosine`, `bge-reranker-base`), whose calibration uses unanswerable components only (`cal ∩ eval = ∅`), nor does it affect unanswerable FAR — but it can make `multisignal_fast` / `multisignal_full` coverage estimates slightly optimistic because their logistic weights are trained on `train` answerables.
2. **Component-level vs query-level guarantee & LOCO exchangeability**: Clopper-Pearson PAC-LTT certifies the **component-level** false answer rate $P(\ge 1\text{ false answer in a random unanswerable component}) \le \alpha$ under component exchangeability. Experiment C additionally relies on LOCO virtual unanswerables being exchangeable with naturally unanswerable queries — empirically supported on SciFact by E1 (KS $p = 0.74 / 0.52$) and E2 (real FAR `1.7% / 2.3%`), but not an automatic guarantee under out-of-domain shift.
3. **Query distribution shift (*claims* vs keywords / open questions)**: SciFact only contains declarative biomedical claims, and retrieval models measure *relevance*, not *answerability*. In `rerank` mode, negations (*better outcomes* vs *poorer prognosis*) still pass with the same abstract. The NLI verifier of Experiment D can label the stance (support vs refute), but as an *answerability* gate it saturates on SciFact (§ 7).
4. **Incomplete BEIR annotations**: unannotated abstracts in the corpus can support or refute a query labeled unanswerable (as documented in `evals/label_noise_audit.json` for queries `213`, `214`, `224`).
5. **Exhausted benchmarks**: multiple post-hoc extensions (B-extensions, C, D) have been evaluated on BEIR SciFact, and SciFact-Open has been used once for Experiment D (including post-hoc two-stage diagnostics). CLIMATE-FEVER has now been used once for the pre-registered Experiment E, which **refuted** the two-stage relevance × NLI gate (§8). Any new gate idea needs its own pre-registration and a fresh dataset.
6. **Resolved — API index mismatch**: resolved in Experiment C. All deployed manifests under `calibration/` are calibrated directly on `scifact_full` (5,183 docs) and verified at startup against the live database's `corpus_sha256`, pinned model revisions, CPU device, and exact dense search.
7. **Synthetic vs natural unanswerables**: all deployed thresholds are calibrated on synthetic LOCO unanswerables (relevant documents removed). On SciFact-Open's natural NEI claims, the dense PAC threshold shows `8.2%` NEI cluster FAR (`5/61`, CI `[2.7%, 18.1%]`): the guarantee is not verified to transfer to naturally unanswerable claims, and 61 clusters are too few to settle it. On CLIMATE-FEVER's 474 natural NEI claims (209 units, Experiment E), the frozen PAC thresholds stay inside the noise band for all four gates (dense `1.0%`, rerank `6.7%` CI `[3.7%, 11.0%]`), and dense is verified below 5 %. Two natural-NEI datasets therefore support the transfer, but rerank's FAR is still not verified below α, and the frozen *marginal* rerank threshold exceeds the band there (`8.6%`).
