# Décisions d'architecture et enseignements (`epoche-rag`)

Ce document consigne les choix techniques majeurs, les résultats négatifs ou nuancés obtenus sur BEIR SciFact, et les limites assumées du système.

---

## 1. `bm25s` plutôt que PostgreSQL `tsvector`

- **Choix** : index lexical en mémoire via `bm25s` (scoring Lucene BM25, racinisation Snowball anglaise via `PyStemmer`, mots vides anglais), reconstruit depuis PostgreSQL en `~0,30 s` pour les 5 183 résumés.
- **Pourquoi pas `tsvector` + `ts_rank_cd`** : `ts_rank_cd` n'implémente pas BM25 (pas de saturation TF `k1` ni de normalisation de longueur `b`), ce qui empêche toute comparaison propre au chiffre de référence BEIR (`nDCG@10 ≈ 0,665`) et pénalise les résumés scientifiques longs.
- **Diagnostic de l'écart BM25 vs BEIR (`0,665`)** :
  - `bm25s` défaut (`k1=1,5, b=0,75`, stem + stopwords) : **`0,6863`** (`+0,0213` vs BEIR)
  - `bm25s` (`k1=1,2, b=0,75`, stem + stopwords) : **`0,6791`** (`+0,0141` vs BEIR, dans la tolérance ±2 pts)
  - `bm25s` (`k1=1,2, b=0,75`, sans stem ni stopwords) : **`0,6596`** (`-0,0054` vs BEIR)
  - Au sein de `bm25s`, passer `k1` de `1,2` à `1,5` ajoute `+0,72 pt` (`0,6791 → 0,6863`) et la racinisation anglaise + mots vides ajoutent `+1,95 pt` (`0,6596 → 0,6791`). Sans racinisation, on tombe à `0,5 pt` sous BEIR ; avec `k1=1,2` et racinisation, on se situe à `+1,4 pt`. Le reste de l'écart par rapport à BEIR vient des différences d'implémentation (tokenisation, analyseur).

---

## 2. Fusion RRF (`k = 60`, top-100)

- **Choix** : Reciprocal Rank Fusion sur les 100 premiers résultats Dense et BM25, avec `k = 60` et tie-breaking déterministe sur `doc_id`.
- **Pourquoi** : les scores cosinus dense (`[-1, 1]`) et les scores BM25 (`[0, +∞[`, dépendants de la longueur de la requête) ne vivent pas sur la même échelle. RRF n'utilise que les rangs, sans hyperparamètre de pondération à régler sur `test`.
- **Nuance importante** : le score RRF ne peut **pas** servir de porte d'abstention, car il ne mesure que l'accord entre rangs relatifs, pas la pertinence absolue (une question absurde a tout de même un rang 1 dans chaque moteur, donc un score RRF pouvant atteindre `2/61`).

---

## 3. Piège `pgvector` HNSW : `hnsw.ef_search = 40` par défaut

- **Constat** : en requête `LIMIT 100` sur un index HNSW pgvector, la valeur par défaut `hnsw.ef_search = 40` plafonne silencieusement le nombre de candidats retournés à **40 documents**.
- **Correctif** : `search_dense` exécute `SET LOCAL hnsw.ef_search = max(40, top_k)` avant la requête. Sur SciFact `test`, `Recall@100` dense passe ainsi de `0,9043` à **`0,9417`** (`+3,74 pts`) et `nDCG@10` de `0,7056` à **`0,7111`**.

---

## 4. Résultats honnêtes des cross-encoders (Expérience A)

Sur les 300 requêtes de test (top-20 RRF reclassé, complété par les rangs 21..100 RRF) :

- **`cross-encoder/ms-marco-MiniLM-L-6-v2`** : résultat **négatif** (`nDCG@10 = 0,7022` vs `0,7221` pour RRF seul, soit `Δ = -0,0198`, IC 95 % `[-0,0457, +0,0059]`), pour **17× plus de latence** (`135,5 ms` vs `7,9 ms` P50). Le modèle est entraîné sur des requêtes web courtes MS MARCO et souffre du transfert de domaine vers les affirmations biomédicales.
- **`BAAI/bge-reranker-base`** : gain **indiscernable du bruit** (`nDCG@10 = 0,7231` vs `0,7221`, `Δ = +0,0010`, IC 95 % `[-0,0227, +0,0253]`), pour **110× plus de latence** (`871,3 ms` vs `7,9 ms` P50).
- **Conclusion Expérience A** : sur BEIR SciFact, **Hybride RRF seul (`~7,9 ms` P50)** est le meilleur compromis en retrieval. Le seul gain statistiquement significatif est `Hybrid RRF` vs `BM25` (`Δ nDCG@10 = +0,0358 [+0,0151, +0,0560]`) ; `Hybrid RRF` vs `Dense` (`+0,0110 [-0,0094, +0,0315]`) reste non concluant sur 300 requêtes.

---

## 5. Protocole d'abstention, AUROC et lien avec Mêtis (Expérience B)

- **Construction sans fuite** : le graphe biparti requêtes ↔ documents pertinents est construit sur **`train` et `test` réunis** (`572` composantes connexes, dont **`164` mixtes** partageant des documents entre `train` et `test`). Tirer 30 % des composantes par catégorie (`train_only`, `test_only`, `mixed`, `seed=42`) et retirer tous leurs documents dans un index PostgreSQL distinct (`scifact_abstention`, `4 979` docs) garantit zéro fuite dans les deux sens.
- **Critère de calibration et de sélection (fixé avant de voir `test`)** :
  - Pour chaque porte candidate (`dense_cosine`, `ms-marco-MiniLM-L-6-v2`, `bge-reranker-base`), $\tau$ est le plus petit score observé sur les `234` questions sans réponse de `train` donnant au plus `5 %` de réponses à tort (`11/234 = 4,70 %`).
  - La gagnante est choisie sur la **meilleure couverture en `train`** : `bge-reranker-base` (`31,3 %` vs `22,1 %` pour `dense_cosine` et `22,6 %` pour `MiniLM`), gelée à `τ = 0,9629197120666504`.
- **Généralisation sur `test` (une seule mesure)** :
  - `bge-reranker-base` (porte principale) passe à **`9,0 %`** de réponses à tort `[3,6 %, 15,4 %]` (au-dessus de la cible de 5 %), avec `28,9 %` de couverture et `85,5 %` de précision globale des réponses (`59/69`).
  - `dense_cosine` (porte de référence) obtient `3,4 %` `[0,0 %, 7,5 %]` de réponses à tort, `24,2 %` de couverture et `92,6 %` de précision globale (`50/54`). On ne la retient **pas** rétroactivement après avoir vu `test` : c'est un choix suggéré pour une version future, à confirmer sur de nouvelles données.
- **Deux explications majeures** :
  1. **Effet de sélection (*winner's curse*) + taille finie** : choisir la meilleure de 3 portes sur `train` sélectionne en partie de la variance favorable sur `train`, et `test` ne compte que `89` questions sans réponse (IC 95 % large). S'y ajoute l'incomplétude des annotations SciFact (un résumé non annoté peut légitimement obtenir un score élevé).
  2. **Séparabilité intrinsèquement limitée (AUROC descriptif : `0,7009` pour `bge-reranker-base`, `0,7164` pour `dense_cosine`)** : c'est l'enseignement principal de l'Expérience B. Sur un corpus biomédical dense, une question sans réponse ressemble beaucoup, en vocabulaire et en thématique, aux résumés voisins du corpus. Un simple seuil sur le meilleur score scalaire de recherche sépare mal *avec réponse* et *sans réponse* — imposer `≤ 5 %` de réponses à tort force donc un seuil très sévère et plafonne la couverture autour de `24–29 %`.
- **Lien avec [Mêtis D0](https://github.com/NikoGandon/metis-d0)** (mon orchestrateur d'audit documentaire, où chaque citation d'un agent LLM est vérifiée mot pour mot avant tout jugement sémantique) : ce résultat montre empiriquement la limite d'une abstention purement basée sur le score de retrieval/reranking, et suggère de tester une vérification sémantique (par exemple NLI / entailment : vérifier si les phrases récupérées impliquent ou contredisent l'affirmation) au-delà du score de recherche.

---

## 6. API, tests et améliorations naturelles

- **Injection de protocoles (`Embedder`, `Reranker`)** : permet d'exécuter l'intégralité des tests (y compris FastAPI + PostgreSQL/pgvector) en ~1 s sans télécharger de poids Hugging Face en CI.
- **Sérialisation JSON sur index vide** : `gate.decide` renvoie `score = -inf` quand la liste de candidats est vide ; `/v1/query` convertit les scores non finis en `null` pour rester strictement conforme au JSON RFC 8259.
- **Connexions PostgreSQL** : l'API ouvre une connexion par requête (`psycopg.connect`), ce qui suffit pour une démo locale reproductible ; en production, l'évolution naturelle est d'injecter un pool `psycopg_pool.ConnectionPool` dans `SearchEngine`.
- **Extension et concurrence** : `connect()` n'exécute `CREATE EXTENSION vector` que si le type est absent (base neuve), pour ne pas lancer de DDL à chaque requête. Les endpoints synchrones de FastAPI tournent dans un pool de threads, et `PyStemmer` comme les modèles `torch` ne sont pas garantis thread-safe : `SearchEngine` sérialise donc l'inférence avec un verrou. Un service à fort trafic utiliserait plutôt un worker par modèle.
