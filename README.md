# Épochè (`epoche-rag`)

[![CI](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml)

> **ἐποχή** (*épochè*) : chez les sceptiques grecs, la suspension du jugement faute de preuve suffisante. **Épochè est la porte d'abstention qui se place avant le G de RAG.**

**Jusqu'où un moteur de recherche peut-il savoir qu'il n'a pas la réponse, sans LLM ?** Étude reproductible sur **BEIR SciFact** (`pgvector` HNSW + `bm25s` + RRF + cross-encoder), avec découpage sans fuite par graphe biparti, protocole initial calibré sur `train` et mesuré une seule fois sur `test`, puis extensions rapportées à part.

![Abstention hors LLM sur BEIR SciFact — courbe FAR vs couverture](docs/risk_coverage.png)

## En bref

- **Quand le système répond, la réponse est appuyée à 92–96 %** : avec le profil `fast` par défaut (`dense_cosine`, seuil conformal LTT `m = 1` à `τ = 0,8428`, `~8 ms`), `93,2 %` des réponses émises sur `test` contiennent un document pertinent en top-5, pour `2,2 %` (`2/89`) de réponses à tort et `19,9 %` de couverture (jusqu'à `96,2 %` de précision / `1,1 %–3,4 %` de FAR selon les variantes conformales).
- **Répondre plus souvent impose d'accepter plus de risque — et le reranker ne vaut pas 110× la latence** : l'hybride RRF seul (`~8 ms`) obtient le meilleur compromis en recherche (`nDCG@10 = 0,722`, `+3,6 pts` sur BM25, IC `[+1,5 ; +5,6]`), les deux cross-encoders n'apportent aucun gain mesurable (`bge-reranker-base` : `+0,1 pt` pour `~870 ms`), et la calibration conformale de `bge-reranker-base` (`3/89` FAR, `24,2 %` couverture) retombe exactement sur le point déjà atteint par `dense_cosine` empirique en `~8 ms`.
- **Combiner 7 signaux simples fait gagner `+19 pts` à risque modéré, mais rien à très faible risque** : une régression logistique sur 7 signaux dense + BM25 (`~8 ms`) monte l'AUROC de `0,716 → 0,813` et porte la couverture descriptive à `FAR ≤ 10 %` (`8/89`) de `38,9 %` à `58,3 %` (`+19,4 pts`), sans gain net jusqu'à `FAR ≤ 5 %`. Pour progresser dans la zone très bas risque, les étapes suivantes sont un **second corpus vierge** (pour valider les choix promus après `test`) puis une **vérification sémantique (NLI)**.

Les résultats négatifs et le détail statistique (IC 95 % bootstrap, calibration conformale, limites hors-distribution) sont conservés ci-dessous et dans [`docs/decisions.md`](docs/decisions.md).

## Exemple

Après `make reproduce` puis `make api` (profil `fast` par défaut : `hybrid_rrf` + porte `dense_cosine` conformale `m = 1`, `~23 ms` P50 par requête API mesurés sur Apple M5, avec connexion PostgreSQL persistante, voir [§ 6](#6-reproductibilité)) :

```bash
curl -s -X POST http://127.0.0.1:8000/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "ADAR1 binds to Dicer to cleave pre-miRNA.", "top_k": 1}'
```

```jsonc
// extrait de la réponse
{
  "status": "ANSWERABLE",
  "score": 0.8759,
  "threshold": 0.8428,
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
// extrait de la réponse
{"status": "ABSTAINED", "score": 0.8032, "threshold": 0.8428, "passages": []}
```

Le corpus contient des résumés voisins (carence en vitamine D, fractures sous bisphosphonates), mais aucun ne traite la question : le système s'abstient au lieu de citer un passage proche.

`ANSWERABLE` signifie « un passage pertinent existe », **pas** « l'affirmation est vraie » : *ALDH1 expression is associated with better breast cancer outcomes* et sa négation (*poorer prognosis*) passent toutes deux la porte avec le même résumé. Trancher le sens relève de l'étape suivante (NLI).

---

## 1. Données (BEIR SciFact)

- **Corpus** : 5 183 résumés scientifiques biomédicaux (1 passage = 1 résumé `title + text`, sans chunking).
- **Splits** : `train` (`809` requêtes, `919` jugements) pour la calibration et la sélection ; `test` (`300` requêtes, `339` jugements) pour les mesures finales uniquement.
- **Intégrité** : sommes SHA-256 des fichiers dans la section [Reproductibilité](#6-reproductibilité).

---

## 2. Expérience A — Comparaison des méthodes de recherche

- **Index** : `scifact_full` (`5 183` documents, `300` requêtes `test`).
- **Matériel** : Apple M5 (MPS), macOS (`Darwin 27.2.0`), Python `3.12.16`.
- **Configuration** : `BAAI/bge-small-en-v1.5` avec préfixe de requête BGE (`Represent this sentence for searching relevant passages: `), `bm25s` avec racinisation anglaise (`PyStemmer`) et mots vides, RRF (`k = 60`, top-100 par moteur), cross-encoder sur le top-20 RRF (rangs 21..100 RRF conservés derrière).

| Variante | nDCG@10 | MRR@10 | Recall@5 | Recall@20 | Recall@100 | Latence P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Dense (`bge-small-en-v1.5` + préfixe, pgvector HNSW) | 0.7111 | 0.6811 | 0.7557 | 0.8697 | 0.9417 | 7.56 / 8.71 |
| BM25 (`bm25s` `k1=1.5, b=0.75`, stem + stopwords) | 0.6863 | 0.6492 | 0.7362 | 0.8569 | 0.9127 | 0.22 / 0.26 |
| **Hybrid RRF (top-100, k=60)** | **0.7221** | **0.6873** | **0.7664** | **0.8902** | **0.9683** | **7.87 / 9.05** |
| Hybrid RRF + `ms-marco-MiniLM-L-6-v2` (top-20) | 0.7022 | 0.6677 | 0.7472 | 0.8902 | 0.9683 | 135.50 / 137.38 |
| Hybrid RRF + `BAAI/bge-reranker-base` (top-20) | 0.7231 | 0.6906 | 0.7759 | 0.8902 | 0.9683 | 871.33 / 957.86 |
| *Référence BEIR (BM25 Elasticsearch)* | *~0.665* | — | — | — | — | *(+0.0213)* |

- **Contrôle BM25** : `k1=1.5` (`0.6863`) → `k1=1.2` (`0.6791`, dans la tolérance ±2 pts) → `k1=1.2` sans stem ni stopwords (`0.6596`).
- **Latences par étape (P50 / P95 ms)** : `embedding` `5.59 / 6.66`, `pgvector` `1.95 / 2.19`, `bm25` `0.22 / 0.26`, `fusion` `0.08 / 0.24`, `MiniLM` `127.66 / 128.86`, `bge-reranker-base` `863.68 / 949.97`.
- **Résultats détaillés** : [`artifacts/experiment_a_retrieval.json`](artifacts/experiment_a_retrieval.json).

### Différences appariées (bootstrap 95 %, 10 000 tirages, `seed=42`)

| Comparaison (`B - A`) | Δ nDCG@10 [IC 95 %] | Δ MRR@10 [IC 95 %] | Δ Recall@5 [IC 95 %] |
|---|---:|---:|---:|
| **Hybrid RRF vs BM25** | **+0.0358 [+0.0151, +0.0560] \*** | **+0.0381 [+0.0144, +0.0620] \*** | +0.0302 [+0.0009, +0.0594] \* |
| Hybrid RRF vs Dense | +0.0110 [-0.0094, +0.0315] | +0.0063 [-0.0180, +0.0302] | +0.0107 [-0.0197, +0.0420] |
| Hybrid + `MiniLM-L-6-v2` vs Hybrid RRF | -0.0198 [-0.0457, +0.0059] | -0.0197 [-0.0516, +0.0119] | -0.0192 [-0.0600, +0.0214] |
| Hybrid + `bge-reranker-base` vs Hybrid RRF | +0.0010 [-0.0227, +0.0253] | +0.0032 [-0.0250, +0.0326] | +0.0095 [-0.0242, +0.0433] |

*\* = IC 95 % excluant 0. Sur 12 tests (4 comparaisons × 3 métriques), un intervalle sur vingt peut exclure 0 par hasard : le gain RRF vs BM25 en nDCG@10 (`+0.0151` en borne basse) est solide, tandis que `Recall@5` (`+0.0009`) reste limite.*

**Conclusion** : **Hybrid RRF seul (~7,9 ms P50) est le meilleur compromis**. Aucun cross-encoder n'apporte de gain mesurable (`MiniLM` tend à dégrader de `-2,0 pts` ; `bge-reranker-base` est à `+0,1 pt` pour 110× la latence).

---

## 3. Expérience B — Abstention calibrée hors LLM

- **Index distinct de l'Expérience A** : `scifact_abstention` (`4 979` documents, `204` retirés).
- **Découpage sans fuite** : graphe biparti requêtes ↔ documents pertinents sur `train` et `test` réunis (`572` composantes connexes : `325` `train_only`, `83` `test_only`, `164` `mixed`), tirage stratifié à 30 % par catégorie (`seed=42`). Les questions avec réponse gardent 100 % de leurs documents pertinents ; les sans-réponse en gardent 0 %.
  - `train` : `575` avec réponse / `234` sans réponse (`28,9 %`)
  - `test` : `211` avec réponse / `89` sans réponse (`29,7 %`)
- **Protocole** : sur `train` uniquement, $\tau$ est le plus petit score observé donnant au plus `5 %` de réponses à tort ; la porte avec la meilleure couverture sur `train` est sélectionnée, gelée avec son $\tau$, puis évaluée **une seule fois sur `test`** aux côtés de la porte de référence `dense_cosine`.
- **Résultats détaillés** : [`artifacts/experiment_b_abstention.json`](artifacts/experiment_b_abstention.json).

### Calibration & sélection sur `train` (FAR ≤ 5 %)

| Porte candidate | $\tau$ gelé | FAR (`train`) | Couverture (`train`) | Réponse appuyée (`train`) | F1 abstention (`train`) |
|---|---:|---:|---:|---:|---:|
| Dense cosine (`bge-small-en-v1.5`) | `0.838138` | 4.70 % | 22.09 % | 21.39 % | 0.4928 |
| Cross-encoder (`ms-marco-MiniLM-L-6-v2`, top-20) | `5.973240` | 4.70 % | 22.61 % | 21.91 % | 0.4945 |
| **Cross-encoder (`BAAI/bge-reranker-base`, top-20)** *(sélectionnée)* | **`0.962920`** | **4.70 %** | **31.30 %** | **30.09 %** | **0.5235** |

### Mesure finale unique sur `test` (IC 95 % bootstrap, 10 000 tirages, `seed=42`)

*Note sur les définitions : dans les tableaux d'abstention (comme dans la figure en tête), `Couverture` mesure la part de questions **avec réponse** auxquelles le système répond (`/211`) et `FAR` la part de questions **sans réponse** auxquelles il répond à tort (`/89`). Le tableau de la courbe risque-couverture ci-dessous porte sur l'ensemble des `300` requêtes.*

| Porte ($\tau$ gelé sur `train`) | Réponses à tort (FAR) | Couverture (avec réponse) | Réponse appuyée | Précision globale des réponses | F1 abstention | AUROC *(descriptif)* |
|---|---:|---:|---:|---:|---:|---:|
| **`bge-reranker-base`** *(porte principale, `τ=0.962920`)* | **9.0 %** (`8/89`) `[3.6 %, 15.4 %]` | **28.9 %** (`61/211`) `[22.9 %, 35.0 %]` | **28.0 %** `[22.1 %, 34.1 %]` | **85.5 %** `[76.7 %, 93.1 %]` (`59/69`) | **0.5062** `[0.4373, 0.5697]` | **0.7009** |
| `dense_cosine` *(référence, `τ=0.838138`)* | 3.4 % (`3/89`) `[0.0 %, 7.5 %]` | 24.2 % (`51/211`) `[18.6 %, 30.0 %]` | 23.7 % `[18.2 %, 29.5 %]` | 92.6 % `[84.9 %, 98.3 %]` (`50/54`) | 0.5134 `[0.4472, 0.5754]` | 0.7164 |

- **3 issues sur `test` (`300` requêtes)** :
  - `bge-reranker-base` : `59` réponses appuyées, `10` sans preuve (`2` sur *avec réponse* + `8` à tort sur *sans réponse*), `231` abstentions (`81` justifiées + `150` manquées).
  - `dense_cosine` : `50` réponses appuyées, `4` sans preuve (`1` sur *avec réponse* + `3` à tort sur *sans réponse*), `246` abstentions (`86` justifiées + `160` manquées).
- **Différence appariée (`bge-reranker-base - dense_cosine`, IC 95 %)** : `Δ FAR = +5.62 pts [+0.00 %, +12.36 %]`, `Δ Couverture = +4.74 pts [-1.44 %, +10.86 %]`, `Δ F1 abstention = -0.0072 [-0.0415, +0.0252]`.
- **Analyse** :
  - `bge-reranker-base` monte à `9,0 %` de réponses à tort sur `test` (cible `5 %` dans l'IC `[3,6 %, 15,4 %]`), effet conjoint de la sélection sur 3 portes et de la taille finie (`89` sans réponse).
  - `dense_cosine` fait mieux sur `test` (`3,4 %` FAR) pour 110× moins de latence, mais n'est pas retenue a posteriori : c'est un choix suggéré pour une version future, à confirmer sur de nouvelles données.
  - **AUROC ≈ `0,70–0,72`** : un seuil sur le meilleur score de recherche sépare mal les affirmations avec et sans réponse sur un corpus biomédical dense, ce qui plafonne la couverture à `24–29 %`. Ce résultat suggère d'aller au-delà du score de recherche, par exemple vers une vérification sémantique (NLI / entailment).

### Courbe risque-couverture *(descriptive sur `test`, non utilisée pour choisir $\tau$)*

| Part de requêtes répondues (`test`) | Risque sans preuve (`bge-reranker-base`) | FAR (`bge-reranker-base`) | Risque sans preuve (`dense_cosine`) | FAR (`dense_cosine`) |
|---:|---:|---:|---:|---:|
| 10 % | 0.0 % | 0.0 % | 6.7 % | 1.1 % |
| 20 % | 10.0 % | 5.6 % | 8.3 % | 4.5 % |
| 30 % | 14.4 % | 11.2 % | 13.3 % | 9.0 % |
| 50 % | 24.0 % | 27.0 % | 24.0 % | 24.7 % |
| 70 % | 31.4 % | 50.6 % | 31.4 % | 51.7 % |
| 100 % *(sans abstention)* | 43.0 % | 100.0 % | 42.3 % | 100.0 % |

### Extensions — Calibration conformale (LTT) & porte multi-signaux

Évaluées sur le même split sans fuite `scifact_abstention` (`make eval-b-ext`, détails dans [`artifacts/experiment_b_extensions.json`](artifacts/experiment_b_extensions.json)) :

- **Calibration conformale (Learn-then-Test + Clopper-Pearson, $\alpha = 5\%$, $\delta = 5\%$)** : sur les portes à score fixe (`dense_cosine`, `bge-reranker-base`, aucun paramètre appris sur `train`), on teste les seuils en séquence fixe du plus conservateur au plus permissif tant que la borne supérieure binomiale exacte reste $\le 5\%$ (`6/234` pour une porte, `4/234` avec correction de Bonferroni $m = 3$ contre le *winner's curse*). Cela ne déplace pas la courbe : on échange de la couverture contre une garantie à taille finie sur `train`.
- **Porte multi-signaux (régression logistique L2 avant NLI)** : combine des signaux de *Query Performance Prediction* (7 signaux dense + BM25 en ~8 ms ; 10 signaux avec reranker). Les seuils $\tau$ sont calibrés sur les prédictions hors-plis (validation croisée 5 plis **groupée par composante connexe** sur `train`), puis appliqués au modèle final réentraîné sur `train`. Comme l'échelle du modèle réentraîné peut différer légèrement de celle des 5 modèles de plis, la variante conformale OOF est étiquetée **approchée** (une garantie formelle de taille finie exigerait un split dédié entraînement/calibration).

| Variante (`test`, $\tau$ gelé sur `train`) | Calib. (`k/234`) | Réponses à tort (FAR) | Couverture (avec réponse) | Précision globale | AUROC *(desc.)* |
|---|---:|---:|---:|---:|---:|
| `bge-reranker-base` — Conformal LTT (`m=1`) | `6/234` (`τ=0.9785`) | 3.4 % (`3/89`) `[0.0 %, 7.6 %]` | 24.2 % (`51/211`) `[18.5 %, 30.1 %]` | 94.4 % `[87.5 %, 100.0 %]` | 0.7009 |
| `bge-reranker-base` — Conformal LTT (`m=3`, Bonf.) | `4/234` (`τ=0.9833`) | 2.2 % (`2/89`) `[0.0 %, 5.9 %]` | 23.7 % (`50/211`) `[18.1 %, 29.6 %]` | 96.2 % `[90.0 %, 100.0 %]` | 0.7009 |
| `dense_cosine` — Conformal LTT (`m=1`, ~8 ms) | `6/234` (`τ=0.8428`) | 2.2 % (`2/89`) `[0.0 %, 5.8 %]` | 19.9 % (`42/211`) `[14.7 %, 25.5 %]` | 93.2 % `[84.8 %, 100.0 %]` | 0.7164 |
| `dense_cosine` — Conformal LTT (`m=3`, ~8 ms) | `4/234` (`τ=0.8621`) | 1.1 % (`1/89`) `[0.0 %, 3.7 %]` | 12.3 % (`26/211`) `[8.1 %, 16.9 %]` | 92.6 % `[81.0 %, 100.0 %]` | 0.7164 |
| Multi-signal rapide (7 signaux, ~8 ms) — emp. OOF | `11/234` (`τ=0.9127`) | 4.5 % (`4/89`) `[1.0 %, 9.3 %]` | 23.2 % (`49/211`) `[17.8 %, 29.1 %]` | 92.5 % `[84.5 %, 98.3 %]` | **0.8133** |
| Multi-signal rapide (7 signaux, ~8 ms) — conf. approché OOF | `6/234` (`τ=0.9371`) | 2.2 % (`2/89`) `[0.0 %, 5.7 %]` | 15.2 % (`32/211`) `[10.5 %, 20.2 %]` | 94.1 % `[85.0 %, 100.0 %]` | **0.8133** |
| Multi-signal complet (10 signaux, +rerank) — emp. OOF | `11/234` (`τ=0.9111`) | 4.5 % (`4/89`) `[1.0 %, 9.3 %]` | 30.8 % (`65/211`) `[24.8 %, 37.2 %]` | 94.2 % `[87.9 %, 98.7 %]` | 0.8069 |
| Multi-signal complet (10 signaux, +rerank) — conf. approché OOF | `6/234` (`τ=0.9302`) | 3.4 % (`3/89`) `[0.0 %, 7.6 %]` | 21.8 % (`46/211`) `[16.4 %, 27.6 %]` | 93.9 % `[86.1 %, 100.0 %]` | 0.8069 |

- **Lecture honnête des résultats** :
  - **Petits effectifs** : les écarts de FAR entre `3,4 %`, `2,2 %` et `1,1 %` représentent respectivement `3`, `2` et `1` requête sur `89`. En calibration conformale (`m = 1`), `bge-reranker-base` (`3/89`, `24,2 %`, `~870 ms`) reproduit exactement le point de `dense_cosine` empirique (`3/89`, `24,2 %`, `~8 ms`).
  - **AUROC global vs queue bas risque** : à latence égale (`~8 ms`), le multi-signal rapide gagne `+9,7 pts` d'AUROC sur `dense_cosine` (`0,716 → 0,813`), mais **sans gain net jusqu'à `FAR ≤ 5 %`** (en calibration conformale approchée, il couvre même moins que `dense_cosine` : `15,2 %` vs `19,9 %`). En lecture descriptive sur `test` (seuil a posteriori), la couverture passe de `19,4 %` à `15,2 %` à `FAR ≤ 2 %` (`1/89`), de `27,0 %` à `32,2 %` à `FAR ≤ 5 %` (`4/89`), et bondit de `38,9 %` à **`58,3 %`** (`+19,4 pts`) à `FAR ≤ 10 %` (`8/89`) : les signaux combinés aident nettement à risque modéré, pas dans la queue très stricte.
  - **Poids standardisés** (`multisignal_fast`) : les plus forts coefficients portent sur `dense_std_top5` (`+0,72`), `bm25_margin_ratio` (`+0,43`) et `top5_overlap` (`+0,32`), tandis que `dense_top1` est proche de zéro (`-0,03`). Ces signaux étant fortement corrélés, un coefficient faible traduit une redondance avec la dispersion et les marges — pas l'inutilité du score `top-1` pris isolément.
- **Note méthodologique** : ces extensions ayant été construites après la mesure unique de l'Expérience B, leurs chiffres sur `test` sont présentés séparément de la pré-inscription initiale et restent à confirmer sur un second jeu de données.

---

## 4. Limites

1. **Décalage de distribution des requêtes (*claims* vs mots-clés / questions)** : SciFact ne contient que des affirmations scientifiques complètes, et les modèles utilisés mesurent la *pertinence*, pas l'*answerability*. Hors distribution, en profil `fast` (`τ = 0,843`), un mot-clé isolé présent dans un titre comme `"microRNA"` passe `ANSWERABLE` (`0,856`) tandis qu'une question ouverte (`"What is Dicer required for?"`) s'abstient (`0,648`) ; en profil `rerank`, `"cancer"` et `"microRNA"` dépassent tous deux `0,98` et le comportement sur les négations reste variable. La porte est calibrée uniquement pour des affirmations de même forme que le jeu de calibration.
2. **Annotations SciFact incomplètes** : un résumé non annoté du corpus peut apporter une preuve partielle à une question classée « sans réponse ».
3. **Taille et épuisement du `test`** : `89` questions sans réponse entraînent des intervalles de confiance larges (`[3,6 %, 15,4 %]`). De plus, avec les extensions post-hoc (calibration conformale et porte multi-signaux), plusieurs variantes ont désormais été mesurées sur ces mêmes `89` questions : le jeu `test` SciFact est **épuisé**, et la validation définitive du profil `fast` par défaut (ainsi que toute étape NLI) devra être menée sur un **second corpus vierge**.
4. **Index de l'API** : `/v1/query` interroge l'index complet (`scifact_full`, `5 183` docs) avec un seuil calibré sur l'index réduit (`scifact_abstention`, `4 979` docs).

---

## 5. API & CI

- `GET /health` : état PostgreSQL et nombre de documents indexés.
- `POST /v1/search` : `mode` (`dense` | `bm25` | `hybrid_rrf` | `hybrid_rerank` ; omis par défaut → suit le profil actif : `hybrid_rrf` en `fast`, `hybrid_rerank` en `rerank`), `top_k`, passages, scores et latences par étape.
- `POST /v1/query` : deux profils configurables via `EPOCHE_QUERY_PROFILE` :
  - `fast` *(défaut, promu après l'Expérience B)* : `hybrid_rrf` + porte `dense_cosine` au seuil conformal LTT `m = 1` (`τ = 0.8428447842597961`, `~23 ms` P50 / `~26 ms` P95 par requête API mesurés sur Apple M5, dont `~13 ms` d'embedding de la requête, avec connexion PostgreSQL persistante, sans charger le cross-encoder en mémoire ; `93,2 %` de précision globale et `2/89` FAR sur `test`). Surchargable via `EPOCHE_FAST_ABSTENTION_THRESHOLD` (ex. `0.862134` pour la borne Bonferroni `m = 3` qui couvre formellement le choix parmi les 3 portes même a posteriori, ou `0.838138` pour le seuil empirique).
  - `rerank` : `hybrid_rerank` top-20 (`bge-reranker-base`) + `gate.decide` (`τ = 0.9629197120666504` par défaut, seuil pré-inscrit ; surchargable via `EPOCHE_ABSTENTION_THRESHOLD=0.978528` pour le seuil conformal `m = 1`, `~870 ms`).
  - Retourne `ANSWERABLE` avec passages citables ou `ABSTAINED` avec `score` (`null` si index vide) et `threshold`.
- **CI** : `ruff`, `mypy --strict` et `pytest` sur `pgvector/pgvector:pg16` avec faux modèles injectés (sans téléchargement de modèles).

---

## 6. Reproductibilité

Prérequis : Docker (ou OrbStack) et [`uv`](https://docs.astral.sh/uv/).

```bash
make reproduce
```

Lancer l'API après l'indexation :

```bash
make api         # profil par défaut : fast (RRF + porte dense_cosine conformale, ~23 ms/req API)
make api-rerank  # profil rerank (bge-reranker-base, ~870 ms/req API)
```

Sommes de contrôle des données téléchargées :

| Fichier | SHA-256 |
|---|---|
| `scifact.zip` | `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165` |
| `scifact/corpus.jsonl` | `dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6` |
| `scifact/queries.jsonl` | `8ff84a7c903f722981cd8d595c022660140c51867b27608a6d4910db86080313` |
| `scifact/qrels/train.tsv` | `a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d` |
| `scifact/qrels/test.tsv` | `0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c` |

Détail des choix techniques et résultats négatifs : [`docs/decisions.md`](docs/decisions.md).

---

## Projet lié

[Mêtis D0](https://github.com/NikoGandon/metis-d0) audite des documents avec des agents LLM dont chaque citation est vérifiée mot pour mot avant tout jugement. Épochè traite l'étape d'avant : décider, sans LLM, s'il existe de quoi répondre.

## Licence

[MIT](LICENSE)
