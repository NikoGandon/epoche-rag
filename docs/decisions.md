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

## 7. Extensions : partition disjointe par composantes, calibration conformale (LTT), sweep 200 graines et profil rapide

- **Partition disjointe des 172 composantes retirées (`partition_unanswerable_components` dans `evals/split_unanswerable.py`)** :
  - **Constat** : dans le découpage BEIR brut, `49` des `74` composantes sans réponse de `test` (`55/89` requêtes) étaient des composantes `mixed` contenant aussi des requêtes `train` utilisées pour calibrer `τ`. Par ailleurs, les `234` requêtes sans réponse de `train` ne formaient que `147` composantes connexes : traiter les requêtes comme i.i.d. surestimait l'effectif réel.
  - **Correctif** : les **`172` composantes retirées** (`323` requêtes `train + test` confondues) sont réparties aléatoirement entre calibration (`115` composantes, ~2/3) et évaluation (`57` composantes, ~1/3), chaque composante entière d'un seul côté (`cal_components ∩ eval_components = ∅`, vérifié par test unitaire `verify_disjoint_cal_eval`). La couverture reste mesurée sur les `211` requêtes `test` avec réponse inchangées.
  - **Portée de la garantie** : `calibrate_threshold_conformal(..., cluster_ids=...)` agrège chaque composante par son maximum (`max_{q in c} score(q)`), appliquant Clopper-Pearson + *Learn-then-Test* à des variables binaires indépendantes au niveau composante. La garantie porte sur **$P(\ge 1\text{ réponse à tort dans une composante sans réponse}) \le \alpha$** avec probabilité $\ge 1 - \delta$ (sous échangeabilité des composantes avec ce protocole synthétique), et non sur chaque requête isolée. Tous les IC 95 % sont calculés par **bootstrap par grappes** (`cluster_bootstrap_ci`).
- **Sweep sur 200 graines disjointes (`115` cal / `57` éval)** :
  - **Seuils empiriques (`FAR cal ≤ 5 %`)** : `dense_cosine` atteint `24,2 %` `[23,2 %, 28,5 %]` de couverture médiane mais un FAR composantes au 95e centile de `14,0 %` (idem `bge-reranker-base` : `26,5 %` couverture, `14,0 %` FAR composantes p95 ; `multisignal_fast` OOF : `22,8 %` couverture, `12,3 %` FAR composantes p95).
  - **Conformal par composantes (`α = 5 %`, `δ = 5 %`, `k ≤ 1/115`)** : maintient le FAR composantes au 95e centile à **`3,5 %–5,3 %`** sur les 200 partitions aléatoires, mais `115` composantes ne laissent qu'une erreur admissible (`k ≤ 1/115`), ce qui écrase la couverture médiane (`0,0 %` `[0,0 %, 12,3 %]` pour `dense_cosine`, `4,3 %` `[4,3 %, 17,1 %]` pour `bge-reranker-base`, `4,7 %` `[1,4 %, 9,5 %]` pour `multisignal_fast` OOF).
  - **Limite spécifique aux portes apprises** : `141/211` requêtes `test` avec réponse partagent une composante connexe avec `train`. Cela n'affecte pas les portes à score fixe (`dense_cosine`, `bge-reranker-base`), ni le FAR sans réponse, mais peut rendre légèrement optimiste la couverture mesurée de `multisignal_fast` / `multisignal_full`.
- **Cache disque des scores de reranking (`evals/score_cache.py`)** :
  - Les scores `top-20` des 1 109 requêtes (`ms-marco-MiniLM-L-6-v2` et `BAAI/bge-reranker-base`) sont persistés dans `artifacts/score_cache/` par écriture atomique (`.tmp` + `os.replace`), nommés avec une empreinte courte de la clé (`modèle + hash SHA-256 du corpus + index + top_k + config retrieval`) et accompagnés des métadonnées d'exécution (`device`, `dtype`, `hf_revision`). Les scripts `run_abstention.py` et `run_abstention_extensions.py` chargent le modèle de manière paresseuse et s'exécutent en quelques secondes sur hit cache.
- **Profils API calibrés sur les 172 composantes (`src/epoche/config.py`)** :
  - En déploiement, l'API utilise la calibration conformale par composantes sur **l'ensemble des `172` composantes sans réponse** (`α = 5 %`, `δ = 5 %`, `m = 1`, `k = 3/172`, `ucb = 0,0445`) pour les deux profils :
    - `fast` *(défaut)* : `dense_cosine` à **`τ = 0.8621343024728965`** (Bonferroni `m = 3` : `0.868518`, empirique : `0.838705`), `~23 ms` P50 / `~26 ms` P95 par requête API sur Apple M5 avec connexion PostgreSQL persistante (`~13 ms` d'embedding + `~7 ms` de `pgvector`, les `~8 ms` de l'Expérience A étant mesurés en évaluation hors API).
    - `rerank` (`make api-rerank`) : `bge-reranker-base` à **`τ = 0.9945446252822876`** (Bonferroni `m = 3` : `0.995638`, empirique : `0.965119`), `~870 ms`.
  - Sur `/v1/search`, l'omission de `mode` suit le profil actif (`hybrid_rrf` en `fast`, `hybrid_rerank` en `rerank`), et `SearchEngine` lève immédiatement `RerankerUnavailableError` (HTTP `400`) si `hybrid_rerank` est demandé sans reranker chargé.
- **Note méthodologique** : les extensions (partition disjointe, calibration conformale par composantes, sweep 200 graines, porte multi-signaux) ont été construites après la mesure initiale de l'Expérience B ; leurs résultats ([`artifacts/experiment_b_extensions.json`](../artifacts/experiment_b_extensions.json)) sont rapportés à part, et toute validation d'une étape ultérieure (NLI, transfert inter-corpus) nécessitera un second jeu de données vierge.

---

## 8. Expérience C : garanties explicites, reproductibilité vérifiée, calibration LOCO (572 composantes) et audit des étiquettes

- **Garanties explicites dans `src/epoche/gate.py`** :
  - Le code distingue explicitement trois niveaux de garantie (`GuaranteeType`) :
    1. **`pac_ltt`** (haute probabilité : $P(\text{FAR vrai} > \alpha) \le \delta$ via Clopper-Pearson + *Learn-then-Test*),
    2. **`marginal`** (en moyenne : $\mathbb{E}[\text{FAR vrai}] \le \alpha$ via split conformal classique, `calibrate_threshold_split_conformal`, avec calcul exact de `violation_probability` $= P(\text{FAR vrai} > \alpha)$),
    3. **`empirical`** (aucune garantie à taille finie).
  - Ajout de `oracle_far_quantile(n_units, true_far=0.05, quantile=0.95)`, qui calcule la bande de bruit attendue en évaluation pour une porte parfaitement calibrée (`8,14 %` sur 172 unités, `7,85 %` sur 191 unités).
- **Reproductibilité et fiches de calibration vérifiées au démarrage (`src/epoche/calibration.py`, `calibration/*.json`, `GET /v1/calibration`)** :
  - **Modèles figés, CPU `float32`, recherche dense exacte** : révisions Hugging Face épinglées (`BAAI/bge-small-en-v1.5@5c38ec7c...`, `BAAI/bge-reranker-base@2cfc18c9...`), inférence sur CPU par défaut (`inference_device="cpu"`) et recherche dense exacte (`exact_dense_search=True`, quelques millisecondes à l'échelle de 5 183 documents, supprimant toute dépendance au graphe HNSW). Les deux index ont été ré-encodés sur CPU.
  - **Résultat négatif utile sur le non-déterminisme** : l'écart numérique maximal entre CPU et MPS est d'au plus **`3e-6`**, sans **aucune** décision inversée — le non-déterminisme matériel n'expliquait pas la variance du FAR observée en Expérience B.
  - **Vérification *fail-closed* au démarrage** : lorsque `EPOCHE_CALIBRATION_MANIFEST_PATH` est défini, `SearchEngine.from_settings` charge le manifeste et exécute `verify_manifest` sur le profil, le nom d'index, le `corpus_sha256` réel de la base, les modèles et révisions, le device, `exact_dense_search`, `rrf_k`, `retrieval_candidates` et `rerank_candidates`. L'API refuse de démarrer en listant chaque champ divergent. Le manifeste actif est exposé sur `GET /v1/calibration` (`404` si aucun manifeste n'est chargé).
  - **Alignement du pool de porte en mode `rerank`** : `/v1/query` évalue la porte `bge-reranker-base` exactement sur le pool calibré des top-20 RRF (`rerank_candidates`), quelle que soit la valeur de `top_k` demandée par le client.
- **Calibration LOCO sur 572 composantes virtuelles (`evals/run_loco_calibration.py`, `evals/pair_cache.py`)** :
  - **Principe** : pour chacune des `572` composantes connexes $c$ du graphe biparti, on retire virtuellement ses propres documents `docs(c)` des candidats récupérés sur l'index réellement servi `scifact_full` (5 183 docs). Cela supprime à la fois le décalage `scifact_abstention` / `scifact_full` et le goulot d'étranglement d'effectif (`172 → 572` unités indépendantes ; le budget PAC-LTT passe de `k = 1/115` en validation ou `3/172` en déploiement à **`k = 19/572`**). Les scores de reranking par paire `(qid, doc_id)` sont mis en cache incrémentalement sous `artifacts/score_cache/pairs__bge-reranker-base__f5ac031e53f1.json`.
  - **Validation empirique (`artifacts/experiment_c_loco.json`)** :
    - **E1 (équivalence de distribution)** : un test de Kolmogorov-Smirnov ne distingue pas les 400 composantes virtuelles non retirées des 172 vraies composantes sans réponse (KS `0,061`, `p = 0,74` en dense ; KS `0,073`, `p = 0,52` en rerank). C'est un non-rejet, pas une preuve d'égalité.
    - **E2 (validation externe sur les 172 vraies composantes)** : calibrée uniquement sur les 400 composantes virtuelles, la porte PAC-LTT obtient un FAR réel de **`1,7 %`** (`3/172`, IC 95 % `[0,4 % ; 5,0 %]`) en dense et **`2,3 %`** (`4/172`, `[0,6 % ; 5,8 %]`) en rerank — bien sous la cible de 5 %.
    - **E3 (200 graines, 381 cal / 191 éval)** : le FAR moyen en évaluation est de `2,9 %` pour PAC-LTT (0 % des graines au-dessus de la bande oracle `7,85 %`) et `4,8 %–5,1 %` pour la garantie marginale (`3–6 %` au-dessus de la bande oracle). La couverture médiane PAC-LTT passe de `0–4,3 %` (Expérience B) à **`13,7 %–17,0 %`**.
  - **Décision de déploiement : servir `pac_ltt` par défaut** : avec 572 unités, l'écart entre PAC-LTT et marginale fond — en dense, PAC-LTT ne coûte qu'**un point** de couverture déployée (`15,6 %` vs `16,6 %`) pour ramener la probabilité de dépasser 5 % de FAR de `42,7 %` à `≤ 5 %` (en rerank : `19,0 %` vs `24,2 %`). Les cibles `make api` et `make api-rerank` chargent donc respectivement `calibration/fast.pac_ltt.json` (`τ = 0.8526199968230738`) et `calibration/rerank.pac_ltt.json` (`τ = 0.9908207058906555`), et les seuils de repli dans `src/epoche/config.py` sont alignés sur ces mêmes valeurs. Les fiches marginales (`calibration/*.marginal.json`) restent disponibles via `EPOCHE_CALIBRATION_MANIFEST_PATH`.
- **Audit des étiquettes (`evals/label_noise_audit.json`)** :
  - L'audit des 25 requêtes sans réponse aux plus hauts scores (top-15 dense + top-15 rerank) identifie **3 cas haute confiance de bruit d'étiquette** : `213` (`REFUTES`, doc `27054878`), `214` (`SUPPORTS`, doc `27054878`) et `224` (`SUPPORTS`, doc `952111`).
  - La requête `224` détenait à elle seule le score maximal sans réponse en dense (`0,9544`) comme en rerank (`0,9995`), expliquant l'effondrement à 0 % de couverture en dense sur 115 composantes (`k ≤ 1/115`). Sur 572 composantes LOCO (`k = 19`), exclure ces 3 requêtes laisse les seuils PAC-LTT déployés **strictement inchangés** (`0,8526` et `0,9908`).
- **Conclusion** : l'Expérience C lève le verrou statistique (taille d'échantillon + décalage d'index) et confirme que le plafond restant autour de **16–24 % de couverture** vient du signal de recherche lui-même. L'Expérience D (section 9) teste ensuite un vérificateur NLI.

---

## 9. Expérience D : vérificateur NLI (résultat négatif pré-enregistré) et transfert sur SciFact-Open

- **Choix du vérificateur** : `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (révision épinglée `6f5cf0a2…`, CPU `float32`). Modèle d'encodeur à 3 classes, déterministe, jamais entraîné sur SciFact (MNLI/FEVER/ANLI), donc sans fuite vers les claims évalués. Prémisse = résumé, hypothèse = claim, `truncation="only_first"` pour ne jamais couper le claim. Les indices de classes sont lus dans `config.id2label` plutôt que supposés, et un contrôle manuel confirme le sens (`224`/`952111` → entailment `0,999` ; `213`/`27054878` → contradiction `0,994`).
- **Porte primaire pré-enregistrée (`nli_top10`)** : $\max_{d \in \text{top-10 RRF}} (1 - P(\text{neutre}))$, c'est-à-dire « un passage prend position (soutient ou réfute) », calibrée en PAC-LTT sur les 572 composantes LOCO de l'Expérience C. Les diagnostics à deux étages (`rr1_nli`, `rr1_prod`, `max_prod`) ont été ajoutés **après** les résultats et sont marqués `posthoc_diagnostic` dans l'artefact.
- **Résultat négatif sur BEIR SciFact** : l'AUROC tombe à `0,60` (contre `0,70` en dense et `0,71` en rerank) et la couverture PAC déployée à `7,6 %` (contre `15,6 %` / `19,0 %`). Le NLI **sature** : dans le top-10 RRF d'un corpus biomédical dense, il trouve presque toujours un résumé jugé décisif. Le score médian des vraies questions sans réponse vaut déjà `0,943`, ce qui pousse τ à `0,9985`. L'hypothèse pré-enregistrée (« le NLI casse le plafond ») est rejetée.
- **Hypothèse LOCO plus fragile pour le NLI** : KS `p = 0,073` (`nli_top10`) et `p = 0,041` (`max_decisive`, rejet à 5 %), avec des scores réels légèrement plus hauts que les virtuels. Le FAR réel reste toutefois sous 5 % en E2 (`3,5 %`, borne haute `7,4 %`).
- **SciFact-Open (transfert à l'aveugle, seuils gelés sur BEIR SciFact)** : 206 claims répondables et 73 claims NEI naturels (61 grappes d'articles sources), sur les 12 236 résumés candidats.
  - Le NLI se place entre dense et rerank (AUROC `0,73` contre `0,67` / `0,79`).
  - Les portes à deux étages a posteriori séparent le mieux (`0,82–0,84`).
  - Le seuil dense PAC atteint `8,2 %` de FAR sur les grappes NEI (`5/61`, IC `[2,7 % ; 18,1 %]`), au-dessus de α en estimation ponctuelle mais dans la bande de bruit (`9,8 %` sur 61 grappes). Le transfert de la garantie des questions sans réponse synthétiques aux NEI naturels n'est donc **pas vérifié**.
- **Décision** : aucune porte NLI n'est servie par l'API. Les profils `fast` et `rerank` restent calibrés comme en Expérience C. La seule piste prometteuse, vérifier d'abord la pertinence puis la prise de position (rerank top-1 → NLI), a été trouvée a posteriori sur un SciFact-Open désormais consommé : elle exige un test pré-enregistré sur un **troisième** jeu de données. Ce test (Expérience E, §10) l'a **réfutée**.

---

## 10. Expérience E : confirmation pré-enregistrée de la porte rerank → NLI sur CLIMATE-FEVER (réfutée)

- **Pourquoi cette expérience** : la seule piste positive de l'Expérience D (vérifier d'abord la pertinence avec `bge-reranker-base`, puis la prise de position avec le NLI sur le top-1) avait été trouvée **a posteriori** sur SciFact-Open. Il fallait la confirmer ou la réfuter sur des données neuves, sans pouvoir ajuster quoi que ce soit après coup.
- **Pré-enregistrement d'abord** : [`docs/preregistration_experiment_e.md`](preregistration_experiment_e.md), commité (`1669799`) **avant** tout calcul de score.
  - Il fige le jeu de données, les unités d'indépendance et les deux portes co-primaires (`rr1_prod`, `rr1_nli`, formules copiées de `evals/run_nli_experiment.py`).
  - Il fige aussi les seuils PAC-LTT gelés sur les 572 composantes LOCO de BEIR SciFact (α = δ = 5 %), les métriques, et la règle CONFIRMÉE / RÉFUTÉE / NON CONCLUANTE, calculée par le code.
  - L'expérience a été exécutée **une seule fois** (`make eval-e`, arbre propre) ; l'artefact enregistre le hash du pré-enregistrement.
- **Choix du jeu de données : CLIMATE-FEVER** :
  - **Pourquoi lui** : c'est le seul candidat qui combine des claims NEI naturels au niveau du claim (474, dont les 5 phrases annotées sont toutes `NOT_ENOUGH_INFO`) et assez d'unités indépendantes : 209 composantes claim–phrase, bande oracle `16/209 = 7,66 %`, écart de FAR détectable `+4,6 pts`.
  - **Candidats écartés** :
    - HealthVer (licence CC BY 4.0) n'a que 46 unités NEI, avec un écart détectable de `+11,7 pts`, moins puissant que SciFact-Open.
    - Check-COVID a un NEI défini au niveau de la phrase : chaque claim NEI est le double d'un claim avec réponse sur le même résumé.
    - COVID-Fact n'a pas de classe NEI.
    - ClimateCheck est en accès restreint.
  - **Licence** : CLIMATE-FEVER n'en déclare aucune explicitement. Les données sont donc téléchargées à l'exécution (commit épinglé, SHA-256 vérifié) et jamais commitées ; les artefacts ne contiennent que des identifiants et des scores.
- **Résultat : réfutée** :
  - Les deux portes à deux étages séparent les claims avec et sans réponse **significativement moins bien** que le rerank seul :
    - `rr1_prod` : AUROC `0,606` contre `0,658`, ΔAUROC `−0,051`, IC 97,5 % `[−0,089 ; −0,013]` ;
    - `rr1_nli` : `0,562`, ΔAUROC `−0,095`, IC 97,5 % `[−0,141 ; −0,049]` ;
    - elles font aussi moins bien que le dense (`0,667`).
  - Elles restent sûres (FAR NEI `1,9 %` et `2,4 %`, vérifiés sous 5 %), mais en ne répondant qu'à `6,2 %` et `4,6 %` des claims avec réponse, sous le plancher pré-enregistré de 10 %.
  - Toutes les analyses secondaires (autres unités, sans `DISPUTED`, seuils marginaux, AUROC par unité) vont dans le même sens.
  - Le signal de SciFact-Open ne se reproduit pas : il s'inverse. C'est pourtant le terrain le plus favorable au NLI, entraîné sur des prémisses Wikipédia (FEVER).
- **Ce qui est confirmé, en revanche : le transfert des seuils PAC** :
  - Aux seuils PAC-LTT gelés sur SciFact, les quatre portes restent dans la bande de bruit sur les NEI naturels : dense `1,0 %`, rerank `6,7 %` (`p = 0,17`), `rr1_prod` `1,9 %`, `rr1_nli` `2,4 %`.
  - Le seuil *marginal* du rerank, lui, sort de la bande (`8,6 %`, `p = 0,018`). Sous changement de domaine, la marge de PAC-LTT est ce qui préserve la garantie.
- **Observation a posteriori (non pré-enregistrée)** : parmi les 43 claims à étiquette unique auxquels `rr1_nli` répond, 39 sont des `REFUTES` (taux de base 253/907). Sur ce corpus, le NLI « prend position » presque uniquement par contradiction.
- **Décision** :
  - Aucune porte NLI, ni à un ni à deux étages, n'est servie par l'API. Les profils `fast` (dense) et `rerank` restent inchangés, avec leurs fiches PAC-LTT de l'Expérience C.
  - La piste « vérificateur NLI prêt à l'emploi comme porte d'abstention » est close.
  - Toute nouvelle idée de porte exigera son propre pré-enregistrement et un jeu de données neuf, puisque CLIMATE-FEVER est désormais consommé.
