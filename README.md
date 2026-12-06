# Épochè (`epoche-rag`)

[![CI](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml) · **English** | [Français](README.fr.md)

> **ἐποχή** (*épochè*): in Greek skepticism, suspending judgment when evidence is insufficient. **Épochè is the calibrated abstention gate before the G in RAG.**

**TL;DR** — Without an LLM, a retrieval score can certify low-risk answers on SciFact once calibrated at sufficient sample size, but still hits a ~20–25% coverage ceiling. Calibrating on **572** independent components via Leave-One-Component-Out (LOCO) virtual unanswerables lifts **PAC-certified** ($\alpha = \delta = 5\%$) coverage from **0–4%** (on 115 components) to **15.6%–19.0%** deployed (**13.7%–17.0%** median across 200 seeds), while holding FAR on the 172 real unanswerable components at **1.7%–2.3%** (under the 5% target). More calibration samples do not lift that ceiling, and neither does an off-the-shelf NLI verifier: the pre-registered NLI gate (Experiment D) saturates on SciFact and certifies only **7.6%** coverage. A pre-registered confirmation test on CLIMATE-FEVER (Experiment E) then **refuted** the rerank → NLI gate found post hoc on SciFact-Open. It ranks answerable vs naturally unanswerable claims significantly *worse* than rerank alone (ΔAUROC `−0.05`, 97.5% CI `[−0.09, −0.01]`). Even so, the PAC thresholds frozen on SciFact kept natural-NEI FAR inside the noise band for every gate (`1.0%–6.7%` on 209 independent units).

**How far can a search engine know it cannot answer, without an LLM?**
On BEIR SciFact (572 connected components of the joint query-document graph, 1,109 queries; 172 really removed unanswerable components + 400 non-removed components, 211 answerable `test` queries):
- **Experiment B (115 cal / 57 eval real components, 200 seeds)**: empirical thresholds (~5% cal FAR) reach **24.2%–26.5%** median coverage, but 95th-percentile component FAR spikes to **14.0%**; PAC-LTT ($\alpha = \delta = 5\%$) holds p95 FAR at **3.5%–5.3%** but collapses median coverage to **0.0%–4.3%** (caused by `k ≤ 1/115` and a single unannotated-support outlier, query `224`).
- **Experiment C (572 LOCO virtual components on the served `scifact_full` index, $\alpha = \delta = 5\%$)**: excluding each component's own documents from its candidate pool yields 572 calibration units that a KS test does not distinguish from the 172 real ones (KS $p = 0.74$ dense, $p = 0.52$ rerank), lifting deployed **PAC-LTT** coverage to **15.6%** (`dense_cosine`) and **19.0%** (`bge-reranker-base`) with **1.7%–2.3%** FAR on the 172 real unanswerable components.

> **Scope of the conformal guarantee**: Clopper-Pearson PAC-LTT bounds the **component-level** false answer rate — $P(\ge 1\text{ false answer in a random unanswerable component}) \le \alpha$ with probability $\ge 1 - \delta$ under component exchangeability (whereas marginal split conformal bounds $\mathbb{E}[\text{FAR}] \le \alpha$ in expectation) — **not** per individual query or under arbitrary out-of-domain shift.

## Experiment C — LOCO Calibration on 572 Components (`α = δ = 5%`, `scifact_full`, CPU)

| Metric | `dense_cosine` — **PAC-LTT** *(default `fast`)* | `dense_cosine` — Marginal | `bge-reranker-base` — **PAC-LTT** *(default `rerank`)* | `bge-reranker-base` — Marginal |
|---|---:|---:|---:|---:|
| Virtual ≈ real? (KS distance, perm. $p$) | `0.061` ($p = 0.74$) | `0.061` ($p = 0.74$) | `0.073` ($p = 0.52$) | `0.073` ($p = 0.52$) |
| Real FAR on 172 **removed** components `[95% CI]` | **1.7%** `[0.4%, 5.0%]` | 2.3% `[0.6%, 5.8%]` | **2.3%** `[0.6%, 5.8%]` | 2.3% `[0.6%, 5.8%]` |
| Mean eval component FAR (200 seeds, 381/191) | **2.9%** | 4.8% | **2.9%** | 5.1% |
| Eval coverage median `[p05, p95]` (200 seeds) | **13.7%** `[9.3%, 18.4%]` | 17.6% `[13.0%, 22.8%]` | **17.0%** `[12.3%, 22.8%]` | 25.1% `[20.8%, 30.2%]` |
| Deployed threshold $\tau$ (572 units, `k/572`) | **`0.8526`** (`19/572`) | `0.8484` (`27/572`) | **`0.9908`** (`19/572`) | `0.9794` (`27/572`) |
| Deployed coverage (`/211` `test` answerable) | **15.6%** (33/211) | 16.6% (35/211) | **19.0%** (40/211) | 24.2% (51/211) |

With 572 units, the PAC-vs-marginal gap shrinks to **1 point** in `dense_cosine` (`15.6%` vs `16.6%`, while cutting $P(\text{true FAR} > 5\%)$ from `42.7%` to `≤ 5%`), so both API profiles serve **PAC-LTT** by default (`calibration/*.pac_ltt.json`).

![Experiment B disjoint FAR vs coverage curve on BEIR SciFact](docs/risk_coverage.png)

*Full Experiment A, B (200-seed 115/57 disjoint sweep, `seed=42` cluster-bootstrap CIs, multi-signal QPP), Experiment C, Experiment D (NLI, SciFact-Open), and Experiment E (pre-registered, CLIMATE-FEVER) tables: [`docs/experiments.md`](docs/experiments.md).*

## Key Findings

- **RRF beats or matches cross-encoders at 110× lower latency**: Hybrid RRF (`pgvector` + `bm25s`, ~8 ms eval) reaches `nDCG@10 = 0.722` (+3.6 pts vs BM25, 95% CI `[+1.5, +5.6]`). `MiniLM-L-6-v2` degrades retrieval (-2.0 pts) and `bge-reranker-base` adds +0.1 pt for ~870 ms.
- **`pgvector` silent cap pitfall**: HNSW defaults to `hnsw.ef_search = 40`, silently truncating `LIMIT 100` queries to 40 results. Setting `SET LOCAL hnsw.ef_search = max(40, top_k)` lifts dense `Recall@100` by **+3.7 pts** (`0.904 → 0.942`). At SciFact scale (~5k docs), the API now defaults to **exact dense search** (`exact_dense_search=True`) so gate scores are completely independent of the HNSW graph.
- **Sample size vs retrieval signal (Experiment C)**: LOCO calibration on 572 components on `scifact_full` solves both the small-sample PAC collapse (`0–4% → 15.6%–19.0%` deployed) and the `scifact_abstention` vs `scifact_full` index mismatch. A label-noise audit ([`evals/label_noise_audit.json`](evals/label_noise_audit.json)) traced the old `τ = 0.9544` dense collapse to a single unannotated-support outlier (query `224`), while CPU vs MPS drift is `≤ 3e-6` with zero flipped decisions. Even with 572 units, coverage plateaus at **~20–25%**: the remaining limit is the retrieval signal itself.
- **NLI does not break the ceiling (Experiment D, pre-registered)**: `DeBERTa-v3-base-mnli-fever-anli` (pinned, CPU, never trained on SciFact) scoring $\max_{\text{top-10}} (1 - P(\text{neutral}))$ separates answerable from unanswerable claims *worse* than retrieval on BEIR SciFact (AUROC `0.60` vs `0.70`) because it finds a "decisive" abstract for almost any biomedical claim (median unanswerable score `0.943`). On SciFact-Open's 73 natural NEI claims, thresholds frozen on BEIR SciFact do not verifiably transfer (dense PAC: `8.2%` NEI cluster FAR, `5/61`, CI `[2.7%, 18.1%]`). Post-hoc rerank-then-NLI gates separated best there (AUROC `0.82–0.84`).
- **Rerank → NLI refuted on a third dataset (Experiment E, pre-registered)**: on CLIMATE-FEVER (1,061 answerable vs 474 natural NEI claims, 209 independent units; [pre-registration](docs/preregistration_experiment_e.md) committed before any score), both two-stage gates rank claims significantly worse than `bge-reranker-base` alone. `rr1_prod` reaches AUROC `0.606` vs `0.658` (ΔAUROC 97.5% CI `[−0.089, −0.013]`), `rr1_nli` only `0.562`, and both answer just `4.6%–6.2%` of answerable claims. On the positive side, thresholds frozen on BEIR SciFact LOCO keep natural-NEI FAR within the `7.66%` noise band for all four gates (dense `1.0%`, rerank `6.7%`); the frozen *marginal* rerank threshold does not (`8.6%`). No NLI gate is served by the API.
- **Fail-closed calibration manifests**: models are pinned to exact Hugging Face commits, default to CPU `float32`, and startup verification (`verify_manifest`) refuses to boot if the served corpus SHA-256, model revision, device, or retrieval settings differ from the loaded `calibration/*.json` manifest (exposed on `GET /v1/calibration`).

## Example

After `make reproduce` and `make api` (default `fast` profile: Hybrid RRF + 572-component LOCO PAC-LTT `dense_cosine` at `τ = 0.8526`, verified at startup via `calibration/fast.pac_ltt.json`):

```bash
curl -s -X POST http://127.0.0.1:8000/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "ADAR1 binds to Dicer to cleave pre-miRNA.", "top_k": 1}'
```

```jsonc
{
  "status": "ANSWERABLE",
  "score": 0.8759,
  "threshold": 0.8526,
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
{"status": "ABSTAINED", "score": 0.8032, "threshold": 0.8526, "passages": []}
```

`ANSWERABLE` means *"a relevant passage exists"*, **not** *"the claim is true"*: a claim and its negation pass identically with the same abstract. Judging entailment vs contradiction belongs to the next stage (NLI).

## Quickstart & API

Prerequisites: Docker (or OrbStack) and [`uv`](https://docs.astral.sh/uv/).

```bash
make reproduce   # sync, start pgvector, lint/type/test, run Exp A + B + extensions + C + plot (uses committed rerank caches)
make api         # default fast profile (calibration/fast.pac_ltt.json, 572-component PAC-LTT dense_cosine, tau=0.8526)
make api-rerank  # rerank profile (calibration/rerank.pac_ltt.json, 572-component PAC-LTT bge-reranker-base, tau=0.9908)
```

- `GET /health` — PostgreSQL status and indexed document count.
- `GET /v1/calibration` — active verified calibration manifest (`profile`, `guarantee`, `threshold`, `n_units`, `corpus_sha256`, pinned model revisions, `inference_device`; returns `404` when running without a manifest).
- `POST /v1/search` — `mode`: `dense` | `bm25` | `hybrid_rrf` | `hybrid_rerank` (defaults to active profile), with per-stage latencies.
- `POST /v1/query` — returns `ANSWERABLE` with citable passages or `ABSTAINED` (`score`, `threshold`, `passages: []`). Both `make api` and `make api-rerank` pin their verified 572-component PAC-LTT manifest via `EPOCHE_CALIBRATION_MANIFEST_PATH` (marginal manifests are also committed under `calibration/*.marginal.json`; fallback thresholds in `src/epoche/config.py` match PAC-LTT).
- **CI**: `ruff`, `mypy --strict`, and `pytest` against live `pgvector/pgvector:pg16` with injected fake models (no weight downloads).

## Documentation & Related Project

- **Full tables (Exp A–E), 200-seed quantiles, label-noise audit, limitations & SHA-256 checksums**: [`docs/experiments.md`](docs/experiments.md)
- **Experiment E pre-registration** (committed before any CLIMATE-FEVER score): [`docs/preregistration_experiment_e.md`](docs/preregistration_experiment_e.md)
- **Architecture decisions & negative results**: [`docs/decisions.md`](docs/decisions.md)
- **Related project**: [Mêtis D0](https://github.com/NikoGandon/metis-d0) audits documents with LLM agents whose citations are verified verbatim before any judgment. Épochè handles the step before: deciding, without an LLM, whether enough evidence exists to answer.

## License

[MIT](LICENSE)
