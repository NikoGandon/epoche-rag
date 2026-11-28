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
- **Connexions PostgreSQL** : `SearchEngine` réutilise une connexion PostgreSQL persistante (ouverte paresseusement, protégée par verrou, encapsulée dans une transaction courte `with conn.transaction()` pour réinitialiser `SET LOCAL hnsw.ef_search`, avec reconnexion automatique en cas de coupure et fermeture propre au shutdown FastAPI) ; en production multi-workers, l'évolution naturelle reste un pool `psycopg_pool.ConnectionPool` partagé.
- **Extension et concurrence** : `connect()` n'exécute `CREATE EXTENSION vector` que si le type est absent (base neuve), pour ne pas lancer de DDL à chaque requête. Les endpoints synchrones de FastAPI tournent dans un pool de threads, et `PyStemmer` comme les modèles `torch` ne sont pas garantis thread-safe : `SearchEngine` sérialise donc l'inférence avec un verrou. Un service à fort trafic utiliserait plutôt un worker par modèle.

---

## 7. Extensions : calibration conformale (LTT), porte multi-signaux et profil rapide

- **Calibration conformale (`clopper_pearson_upper`, `calibrate_threshold_conformal` dans `src/epoche/gate.py`)** :
  - Implémentée en Python pur (CDF binomiale exacte en log-espace + dichotomie, identique à `scipy.stats.beta.ppf(1 - delta, k + 1, n - k)` à `~1e-16` près) pour ne pas alourdir les dépendances ni casser `uv sync --frozen`.
  - Applique *Learn-then-Test* (test en séquence fixe du seuil le plus conservateur au plus permissif, sans pénalité le long de la grille 1D) avec correction de Bonferroni `delta / num_hypotheses` lorsque plusieurs portes sont comparées.
  - Sur `scifact_abstention` (`n = 234` sans réponse en `train`, `α = 5 %`, `δ = 5 %`), le budget admissible passe de `11/234` (empirique) à `6/234` (`m = 1`) ou `4/234` (`m = 3`). Cela déplace simplement le curseur le long de la même courbe : sur `test`, `bge-reranker-base` échange ~5 pts de couverture (`28,9 % → 24,2 %`) pour descendre à `3,4 %` (`3/89`, `m = 1`) ou `2,2 %` (`2/89`, `m = 3`) de FAR — ce qui coïncide en `m = 1` avec le point déjà atteint par `dense_cosine` empirique (`3/89`, `24,2 %`) pour `~8 ms`.
- **Porte multi-signaux logistique (`extract_gate_features`, `fit_logistic_gate` dans `src/epoche/gate.py`)** :
  - Régression logistique L2 sur signaux de *Query Performance Prediction* (dispersion top-5 dense, marges dense et BM25, accord rang-1 et recouvrement top-5 dense/BM25 ; + signaux reranker en variante complète), résolue par Newton-Raphson (IRLS) amorti en Python pur.
  - **Calibration OOF et limite de la garantie** : les seuils `τ` sont calibrés sur les scores hors-plis (OOF) d'une validation croisée 5 plis **groupée par composante connexe** sur `train`, puis appliqués au modèle final réentraîné sur tout `train`. Comme l'échelle des probabilités du modèle réentraîné peut différer légèrement de celle des 5 modèles de plis, la variante conformale OOF est une approximation (*cross-fit*), sans garantie exacte de taille finie (contrairement aux portes fixes `dense_cosine` et `bge-reranker-base`).
  - **Résultat nuancé** : à latence égale (`~8 ms`), `multisignal_fast` porte l'AUROC de `0,716 → 0,813` (`+9,7 pts`), sans gain net jusqu'à `FAR ≤ 5 %` (en calibration conformale approchée, `15,2 %` de couverture contre `19,9 %` pour `dense_cosine`) ; en lecture descriptive sur `test`, le gain ne s'exprime vraiment qu'à `FAR ≤ 10 %` (`8/89`), où la couverture passe de `38,9 %` à `58,3 %` (`+19,4 pts`). Les poids les plus élevés (`dense_std_top5 = +0,72`, `bm25_margin_ratio = +0,43`, `top5_overlap = +0,32`, contre `-0,03` pour `dense_top1`) reflètent la colinéarité entre signaux et ne signifient pas que `dense_top1` soit inutile isolément.
- **Profil rapide par défaut (`EPOCHE_QUERY_PROFILE=fast`, `make api`)** :
  - Cohérent avec les conclusions des Expériences A et B (le reranker n'améliore ni le classement ni la frontière à `FAR ≤ 5 %` pour 110× la latence), `fast` est promu profil par défaut **a posteriori** (après observation de `test`, à confirmer sur un second corpus vierge) : `SearchEngine.from_settings` ne charge pas `CrossEncoderReranker` (gain de ~1 Go de RAM et démarrage rapide). `/v1/query` utilise par défaut le seuil conformal LTT `m = 1` de `dense_cosine` (`τ = 0.8428447842597961`, `~23 ms` P50 et `~26 ms` P95 par requête API mesurés sur Apple M5 avec connexion PostgreSQL persistante, dont `~13 ms` d'embedding de la requête et `~7 ms` de pgvector, les `~8 ms` de l'Expérience A étant mesurés en évaluation hors API, `93,2 %` de précision globale et `2/89` FAR sur `test`). Pour une garantie FWER couvrant formellement le choix post-sélection parmi les 3 portes candidates, surcharger via `EPOCHE_FAST_ABSTENTION_THRESHOLD=0.862134` (`m = 3` Bonferroni, `1/89` FAR, `12,3 %` couverture) ; le seuil empirique reste `0.838138`. Le profil `rerank` reste activable via `make api-rerank` (`EPOCHE_QUERY_PROFILE=rerank`). Sur `/v1/search`, l'omission de `mode` suit le profil actif (`hybrid_rrf` en `fast`, `hybrid_rerank` en `rerank`), et `SearchEngine` lève immédiatement une exception métier `RerankerUnavailableError` (convertie en HTTP `400` par `/v1/search`) si `hybrid_rerank` est demandé sans reranker chargé.
- **Note méthodologique** : ces extensions ont été conçues après la mesure unique de l'Expérience B ; leurs résultats sur `test` ([`artifacts/experiment_b_extensions.json`](../artifacts/experiment_b_extensions.json)) sont rapportés à part du protocole pré-inscrit initial. Avec ces variantes additionnelles mesurées sur les mêmes `89` requêtes sans réponse, `scifact/test` est désormais épuisé : toute nouvelle validation (confirmation du profil `fast`, transfert inter-corpus ou étape NLI) devra utiliser un second jeu de données vierge.
