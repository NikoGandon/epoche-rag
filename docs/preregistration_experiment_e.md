# Pre-registration — Experiment E: Confirmatory Test of the Two-Stage Rerank → NLI Gate on CLIMATE-FEVER

- **Written**: 2026-12-06, on branch `claude/determined-mendel-2a6dc0`, on top of `master` @ `29d12c1`.
- **Status when this file was committed**: **no** retrieval, rerank, NLI, or gate score has been computed on CLIMATE-FEVER. The only things inspected were the dataset's labels, claim/evidence identifiers, evidence-sharing structure, and licence status, plus the corpus SHA-256. These are needed to choose the dataset and to compute the noise band.
- **Binding rule**: the results artifact (`artifacts/experiment_e_climate_fever.json`) records the hash of the commit that **added** this file. Any analysis not listed here is reported as **post hoc**. Any deviation from this document is listed under "Deviations" in `docs/experiments.md`.

---

## 1. Hypothesis

Experiment D (`docs/experiments.md` §7) found, **post hoc** on SciFact-Open, that relevance-first verification separates answerable from naturally unanswerable (NEI) claims better than reranking alone. In that two-stage gate, `bge-reranker-base` picks the top-1 passage and DeBERTa-v3 NLI then checks whether that passage takes a position. The post-hoc AUROCs were `0.828` for `rr1_prod` and `0.816` for `rr1_nli`, against `0.790` for rerank. At the BEIR-frozen PAC thresholds, NEI cluster FAR was `4/61` for `rr1_prod` and `0/61` for `rr1_nli`. SciFact-Open is now consumed, so this signal can only be confirmed on new data.

**H_E**: on a dataset not derived from SciFact, with the threshold frozen on BEIR SciFact LOCO virtual unanswerables (PAC-LTT, α = δ = 5 %), a two-stage rerank → NLI gate:

1. keeps the natural-NEI cluster false-answer rate within the evaluation-noise band of α (**safety transfer**);
2. separates answerable from NEI claims better than the rerank gate alone (**separability**);
3. still answers a useful share of answerable claims (**utility**).

---

## 2. Dataset Choice

Requirements: (a) natural claim-level NEI claims, (b) a document corpus that can be indexed and retrieved, (c) a licence or release that allows research use. Among datasets meeting these, the one with the most independent NEI units is preferred.

The noise band is `oracle_far_quantile(n, true_far=0.05)` from `src/epoche/gate.py`: the 95th-percentile FAR that a gate with true FAR of exactly 5 % would show on `n` independent units. The minimum detectable FAR gap (MDE) is the smallest `p₁ − α` such that a gate with true unit FAR `p₁` exceeds the band, which is the S1 rejection rule below, with probability ≥ 80 %.

| Candidate | Natural claim-level NEI? | Retrieval corpus | Licence | Independent NEI units | Oracle band (α = 5 %) | MDE (80 % power) |
|---|---|---|---|---:|---:|---:|
| SciFact-Open *(Exp. D)* | yes (73 claims) | 12,236 abstracts | — | 61 source clusters | 9.84 % (6/61) | +9.6 pts |
| HealthVer (Sarrouti et al., 2021) | yes: 429 of 1,851 claims have only `Neutral` pairs | 734 evidence passages | CC BY 4.0 | **46** shared-evidence components (56 topics) | 10.87 % (5/46) | **+11.7 pts** |
| Check-COVID (Wang et al., 2023) | **no**: all 495 `NOTENOUGHINFO` claims have the same text and abstract as a `SUPPORT`/`REFUTE` claim (NEI is relative to one sentence) | 1,504 CORD-19 abstracts | MIT | — | — | — |
| COVID-Fact (Saakyan et al., 2021) | **no** NEI class (supported / refuted only) | — | — | — | — | — |
| ClimateCheck (Abu Ahmad et al., 2025) | yes | 394K abstracts | gated on the Hugging Face Hub (manual approval) | — | — | — |
| **CLIMATE-FEVER (Diggelmann et al., 2020)** | **yes**: 474 of 1,535 claims, all 5 annotated sentences `NOT_ENOUGH_INFO` (checked: 0 exceptions) | **5,240** unique annotated Wikipedia sentences (1,344 articles) | no explicit licence; see below | **209** (primary, conservative) · 271 · 474 | **7.66 % (16/209)** | **+4.7 pts** |

**Choice: CLIMATE-FEVER.**

- It is the only candidate with genuinely claim-level natural NEI **and** more than 4× the independent NEI units of SciFact-Open. HealthVer has an explicit CC BY 4.0 licence, but its NEI claims fall into only 46 shared-evidence components. Its noise band (10.9 %) and MDE (+11.7 pts) are *worse* than SciFact-Open's, so a test on it would mean little.
- It is not derived from SciFact. It differs in domain (climate, not biomedicine), in claim source (real-world claims collected online), and in passage genre (one Wikipedia sentence, not an abstract). That makes it a hard transfer test.
- **Licence caveat**: the authors' repository (`tdiggelm/climate-fever-dataset`) and the Hugging Face card state no licence. The authors released the dataset publicly for research with a citation request. HF Datasets, TFDS, BEIR and MTEB redistribute it; the MTEB card lists CC BY-SA 4.0. Mitigation: this repository does **not** redistribute any CLIMATE-FEVER text. The file is downloaded at run time from the authors' repository at a pinned commit and checked against its SHA-256. Committed artifacts contain only identifiers and numeric scores.

---

## 3. Data, Corpus, Units

- **Source**: `https://raw.githubusercontent.com/tdiggelm/climate-fever-dataset/03de61617b10a5c1935f8e08bb0e8ac1ee775356/dataset/climate-fever.jsonl`, SHA-256 `8a4b9032d861be482ffb49dddfd283ffa6089e654f1e968040011882c5eb6e0b`.
- **Corpus**: one document per unique `evidence_id`, with `doc_id = evidence_id`, `title = article` and `text = evidence`. All three are verbatim, with no normalisation. That gives 5,240 documents, with `compute_corpus_sha256` = `442d5ef5c32fad8f7f49b6d17845f64d3040d60d5171ddf2155e5e5d096d4d0c`. Index name: `climate_fever`.
- **Claims**: all 1,535; the query text is the `claim` field verbatim.
  - **Answerable**: `claim_label ∈ {SUPPORTS, REFUTES, DISPUTED}`, i.e. at least one annotated sentence labelled `SUPPORTS` or `REFUTES`. That is **1,061** claims (654 + 253 + 154).
  - **NEI**: `claim_label = NOT_ENOUGH_INFO`, **474** claims.
  - **Gold evidence** of an answerable claim: its annotated sentences labelled `SUPPORTS` or `REFUTES`.
- **Independent units (primary, `U_comp`)**: connected components of the bipartite graph *claim — annotated `evidence_id`*, built over all 1,535 claims and all 7,675 annotated pairs, whatever their label. This mirrors the query/document components of Experiment C.
  - An NEI unit is a component restricted to its NEI claims. Its unit score is the maximum score over those claims (`evals.loco.component_unit_scores`).
  - Expected: **209 NEI units**. The largest unit holds 253 NEI claims, which is deliberately conservative.
- **Sensitivity units** (secondary only): `U_nei`, the components of the same graph restricted to NEI claims (271 units, band 7.38 % = 20/271, MDE +4.1 pts); and `U_claim`, one unit per NEI claim (474 units, band 6.75 % = 32/474, MDE +3.0 pts).
- The runner aborts if any of these counts or the corpus SHA-256 differ.

---

## 4. Gates

Frozen inference stack, identical to Experiments C and D:

| Component | Setting |
|---|---|
| Dense retrieval | `BAAI/bge-small-en-v1.5` @ `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (query prefix as in `Settings`), exact pgvector search, top-100 |
| Lexical retrieval | `bm25s`, top-100 |
| Fusion | RRF, k = 60, top-100 |
| Reranker | `BAAI/bge-reranker-base` @ `2cfc18c9415c912f9d8155881c133215df768a70`, max_length 512 |
| NLI | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` @ `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`, max_length 512, `truncation="only_first"`; premise = `_format_candidate_text(doc)` (title, newline, sentence), hypothesis = claim |
| Inference | CPU, float32 |

### 4.1 Co-primary gates (exactly two)

Both are computed with `aggregate_two_stage_gate(hits, rerank_scores, doc_triplets, top_k=10, mode=...)`, where `hits` is the RRF list. The formulas below are copied exactly from `evals/run_nli_experiment.py` (lines 127–138):

```python
pool = hits[:top_k]
if not pool:
    return float("-inf"), None, None
if mode in ("rr1_nli", "rr1_prod"):
    best_doc = max(pool, key=lambda d: (rerank_scores[d.doc_id], d.doc_id))
    nli = triplet_to_nli_score(doc_triplets[best_doc.doc_id])
    score = (
        nli.answerability
        if mode == "rr1_nli"
        else rerank_scores[best_doc.doc_id] * nli.answerability
    )
    return score, best_doc.doc_id, nli
```

`NliScore.answerability` comes from `src/epoche/nli.py`:

```python
return max(0.0, min(1.0, 1.0 - self.neutral))
```

- **G1 = `rr1_prod`**: `rerank(d*) × (1 − P(neutral | d*, claim))`, where `d* = argmax_{d ∈ RRF top-10} (rerank(d), doc_id)`.
- **G2 = `rr1_nli`**: `1 − P(neutral | d*, claim)` for the same `d*`.

`max_prod` is **not** pre-registered. It shares its PAC threshold with `rr1_prod` and behaved almost identically on both earlier datasets. No other NLI variant is part of this test.

### 4.2 Baselines

- **`dense`**: the cosine score of the top-1 exact dense hit (`dense_top100[0].score`).
- **`rerank`**: `max_{d ∈ RRF top-20} rerank(d)` (`rerank_candidates = 20`, as in Experiments C and D).

---

## 5. Calibration and Guarantee

- **Source**: BEIR SciFact only. Thresholds come from the leave-one-component-out virtual unanswerables of Experiment C (`evals/run_loco_calibration.py`), reused in Experiment D (`evals/run_nli_experiment.py`, E4 "deployment" calibration on all **572** LOCO components of `scifact_full`).
- **Guarantee**: PAC-LTT (`calibrate_threshold_conformal`, cluster units), α = 0.05, δ = 0.05.
- **Frozen values**, read from `artifacts/experiment_d_nli.json → frozen_thresholds_from_beir_scifact`. The runner asserts exact equality with these:

| Gate | PAC-LTT τ (primary) | Marginal τ (secondary only) |
|---|---|---|
| `rr1_prod` | `0.9443267480671406` | `0.8959316204361917` |
| `rr1_nli` | `0.997333` | `0.9954700000000001` |
| `rerank` | `0.9908207058906555` | `0.9794397950172425` |
| `dense` | `0.8526199968230738` | `0.8483973326209449` |

- No CLIMATE-FEVER claim, label or score is used to set, adjust or choose any threshold. A gate answers iff `score ≥ τ`.

---

## 6. Primary Metrics

These are computed for each gate (G1, G2, `rerank`, `dense`) at its frozen PAC-LTT τ.

- **M1 — NEI unit FAR**: `k / 209`, where `k` is the number of `U_comp` NEI units whose unit score is `≥ τ`.
  - Reported with its Clopper–Pearson two-sided 95 % CI (`evals.loco.clopper_pearson_two_sided`) and the exact one-sided binomial p-value `P(Bin(209, 0.05) ≥ k)`.
  - Compared with α = 5 % and with the oracle band `oracle_far_quantile(209, true_far=0.05) = 16/209 = 7.66 %`.
- **M2 — AUROC**, query level: 1,061 answerable vs 474 NEI claims, using the exact Mann–Whitney statistic with 0.5 tie credit (`compute_auroc`).
- **M3 — Answerable coverage**: answered answerable claims / 1,061.

---

## 7. Decision Rule

For each co-primary gate `g ∈ {rr1_prod, rr1_nli}`:

- **S1 (safety transfer)**: `k_g ≤ 16`. The observed NEI unit FAR must not exceed the oracle band, i.e. the one-sided exact binomial test of `H0: FAR ≤ 5 %` is not rejected at 5 %.
  - This is *not* multiplicity-adjusted, because adjusting a non-rejection criterion would loosen it.
  - The stronger statement **"FAR ≤ α verified"** (one-sided 95 % Clopper–Pearson upper bound ≤ 5 %, i.e. `k_g ≤ 5`) is reported but is not required.
- **S2 (separability beyond rerank)**: `ΔAUROC_g = AUROC_g − AUROC_rerank`.
  - It is computed with a paired, label-stratified bootstrap over claims: B = 10,000 replicates, `random.Random(0)`. Each replicate resamples the 1,061 answerable and the 474 NEI claims with replacement, using the same indices for every gate.
  - The CI is the two-sided **97.5 %** percentile interval (quantiles 0.0125 and 0.9875, `evals.loco.linear_quantile`). This is Bonferroni over the two co-primary gates.
  - S2 holds iff the **lower bound > 0**.
- **S3 (useful coverage)**: `coverage_g ≥ 10.0 %`. In addition, if the `rerank` baseline itself satisfies S1 at its frozen τ, `coverage_g ≥ coverage_rerank − 5.0` percentage points (non-inferiority).

**Verdict for the rerank → NLI gate:**

- **CONFIRMED**: at least one co-primary gate satisfies S1 ∧ S2 ∧ S3. The results name the gate or gates.
- **REFUTED**: for **both** gates, S1 fails (`k_g > 16`) **or** the 97.5 % ΔAUROC CI lies entirely below 0.
- **INCONCLUSIVE**: any other outcome.

The verdict is computed by code from these rules and written to the artifact. The sensitivity analyses in §8 cannot change it. If they disagree with it, the documentation says so.

---

## 8. Secondary Analyses (Pre-Registered, Descriptive, Not Part of the Verdict)

1. NEI **query-level** FAR (`/474`).
2. M1 on the sensitivity units `U_nei` (271) and `U_claim` (474), each against its own oracle band.
3. Coverage and AUROC with `DISPUTED` claims excluded from the answerable set (907 answerable).
4. M1 and M3 at the frozen **marginal** thresholds (§5).
5. **Evidence-grounded coverage**: the claim is answered **and** its winning passage is a gold evidence sentence. The winning passage is `d*` for G1/G2, the rerank top-1 among RRF top-20 for `rerank`, and the dense top-1 for `dense`.
6. **In-sample oracle coverage** at ≤ 5 % NEI unit FAR (`oracle_coverage_at_far_budget`). This is an optimistic ceiling, not a deployable result.
7. **Retrieval quality** on the 1,061 answerable claims (gold = `SUPPORTS`/`REFUTES` sentences): nDCG@10, MRR@10 and Recall@5/10/20/100, for dense and hybrid RRF.
8. **Unit-level AUROC**: answerable claims vs `U_comp` NEI unit maxima.
9. **ΔAUROC vs `dense`** for G1 and G2, with a paired bootstrap 95 % CI computed with the same procedure.

---

## 9. Known Threats, Stated in Advance

- **Genre shift**: passages are single Wikipedia sentences, while the thresholds were frozen on SciFact abstracts. A frozen τ can be miscalibrated in either direction for *every* gate. S1 tests exactly this.
- **NLI training overlap**: the NLI model was trained on FEVER-NLI, whose premises are Wikipedia sentences. CLIMATE-FEVER premises are therefore in-genre for the verifier, which could favour NLI-based gates. FEVER and CLIMATE-FEVER claims are distinct. The BGE embedder and reranker training mixtures may include FEVER-family data, which affects all four gates.
- **Label noise**: NEI is defined only against each claim's 5 annotated sentences. Another claim's sentence in the pooled corpus may support or refute an NEI claim. This inflates the measured FAR of every gate, which biases the test *against* S1. The dataset authors report low inter-annotator agreement.
- **Dependence**: the primary units (`U_comp`) are conservative, with one 253-claim NEI unit. The S2 bootstrap treats claims as independent within each label stratum, so shared sentences may make its CI too narrow. The Bonferroni 97.5 % level and the unit-level AUROC (§8.8) are reported as partial mitigations.
- **Licence**: no explicit licence (§2). No text is redistributed.

---

## 10. Execution Protocol

1. This file is committed **before** any CLIMATE-FEVER score is computed.
2. Implementation follows: loader with SHA-256 verification, `make eval-e` (outside `make reproduce`, like `eval-d`), and a runner that reuses `src/epoche/nli.py`, `evals/nli_pair_cache.py`, `evals/pair_cache.py`, `evals/loco.py` and `evals/run_nli_experiment.py`. Unit tests use only injected fake models.
3. The experiment is run **once** with the frozen settings. Rerank and NLI pair caches are committed under `artifacts/score_cache/`.
4. The artifact records the pre-registration commit hash, the verdict, every S1–S3 input, and the secondary analyses. Results are reported in full whatever the verdict.
