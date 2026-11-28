# Épochè (`epoche-rag`)

> **ἐποχή** (*épochè*) : chez les sceptiques grecs, la suspension du jugement faute de preuve suffisante.

Moteur de recherche hybride (`pgvector` HNSW + `bm25s` + RRF + cross-encoder) qui **s'abstient de répondre dans le code, sans LLM**, lorsqu'il ne trouve pas de preuve suffisante. Évalué sur **BEIR SciFact** (annotations humaines), avec un seuil d'abstention calibré sur `train` et mesuré une seule fois sur `test`.

## En bref

1. **L'hybride RRF est le meilleur compromis** : `nDCG@10 = 0,722`, soit `+3,6 pts` sur BM25 (IC 95 % `[+1,5 ; +5,6]`), pour `~8 ms`. Aucun des deux cross-encoders testés ne fait mieux (`MiniLM` : `-2,0 pts` ; `bge-reranker-base` : `+0,1 pt` pour 110× la latence).
2. **L'abstention hors LLM fonctionne, mais dépasse sa cible** : avec un seuil gelé sur `train`, **85,5 %** des réponses données sur `test` sont appuyées par un document pertinent (`59/69`), pour `28,9 %` de questions répondues. Le taux de réponses à tort monte à `9,0 %` (IC `[3,6 ; 15,4]`) contre `5 %` visés.
3. **Le score de recherche seul ne suffit pas** : AUROC `≈ 0,70`. Une question sans réponse ressemble trop aux résumés voisins du corpus. La suite logique est une vérification sémantique (NLI), pas un meilleur seuil.

Les résultats négatifs sont conservés et détaillés ci-dessous et dans [`docs/decisions.md`](docs/decisions.md).

## Exemple

Après `make reproduce` puis `make api` (voir [§ 6](#6-reproductibilité)) :

```bash
curl -s -X POST http://127.0.0.1:8000/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "ADAR1 binds to Dicer to cleave pre-miRNA.", "top_k": 1}'
```

```jsonc
// extrait de la réponse
{
  "status": "ANSWERABLE",
  "score": 0.9986,
  "threshold": 0.9629,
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
{"status": "ABSTAINED", "score": 0.4755, "threshold": 0.9629, "passages": []}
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

| Porte ($\tau$ gelé sur `train`) | Réponses à tort (FAR) | Couverture | Réponse appuyée | Précision globale des réponses | F1 abstention | AUROC *(descriptif)* |
|---|---:|---:|---:|---:|---:|---:|
| **`bge-reranker-base`** *(porte principale, `τ=0.962920`)* | **9.0 %** `[3.6 %, 15.4 %]` | **28.9 %** `[22.9 %, 35.0 %]` | **28.0 %** `[22.1 %, 34.1 %]` | **85.5 %** `[76.7 %, 93.1 %]` (`59/69`) | **0.5062** `[0.4373, 0.5697]` | **0.7009** |
| `dense_cosine` *(référence, `τ=0.838138`)* | 3.4 % `[0.0 %, 7.5 %]` | 24.2 % `[18.6 %, 30.0 %]` | 23.7 % `[18.2 %, 29.5 %]` | 92.6 % `[84.9 %, 98.3 %]` (`50/54`) | 0.5134 `[0.4472, 0.5754]` | 0.7164 |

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

---

## 4. Limites

1. **Annotations SciFact incomplètes** : un résumé non annoté du corpus peut apporter une preuve partielle à une question classée « sans réponse ».
2. **Taille du `test`** : `89` questions sans réponse entraînent des intervalles de confiance larges (`[3,6 %, 15,4 %]`).
3. **Index de l'API** : `/v1/query` interroge l'index complet (`scifact_full`, `5 183` docs) avec le seuil `τ = 0.9629197120666504` calibré sur l'index réduit (`scifact_abstention`, `4 979` docs).

---

## 5. API & CI

- `GET /health` : état PostgreSQL et nombre de documents indexés.
- `POST /v1/search` : `mode` (`dense` | `bm25` | `hybrid_rrf` | `hybrid_rerank`), `top_k`, passages, scores et latences par étape.
- `POST /v1/query` : pipeline calibré (`hybrid_rerank` top-20 + `gate.decide`, `τ = 0.9629197120666504`) → `ANSWERABLE` avec passages citables ou `ABSTAINED` avec `score` (`null` si index vide) et `threshold`.
- **CI** : `ruff`, `mypy --strict` et `pytest` sur `pgvector/pgvector:pg16` avec faux modèles injectés (sans téléchargement de modèles).

---

## 6. Reproductibilité

Prérequis : Docker (ou OrbStack) et [`uv`](https://docs.astral.sh/uv/).

```bash
make reproduce
```

Lancer l'API après l'indexation :

```bash
make api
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
