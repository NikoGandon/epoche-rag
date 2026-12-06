# Épochè (`epoche-rag`)

[![CI](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml) · [English](README.md) | **Français**

> **ἐποχή** (*épochè*) : chez les sceptiques grecs, la suspension du jugement faute de preuve suffisante. **Épochè est la porte d'abstention calibrée qui se place avant le G de RAG.**

**En bref** — Sans LLM, un score de recherche permet bien de certifier des réponses à faible risque sur SciFact dès que la taille d'échantillon est suffisante, mais reste plafonné autour de 20–25 % de couverture. En calibrant sur **572** composantes indépendantes via des composantes sans réponse virtuelles *Leave-One-Component-Out* (LOCO), la couverture **certifiée PAC** ($\alpha = \delta = 5\%$) passe de **0–4 %** (sur 115 composantes) à **15,6 %–19,0 %** en déploiement (**13,7 %–17,0 %** médiane sur 200 graines), tout en maintenant le FAR sur les 172 vraies composantes sans réponse à **1,7 %–2,3 %** (sous la cible de 5 %). Davantage d'exemples de calibration ne lèvent pas ce plafond, et un vérificateur NLI prêt à l'emploi non plus : la porte NLI pré-enregistrée (Expérience D) sature sur SciFact et ne certifie que **7,6 %** de couverture. Un test de confirmation pré-enregistré sur CLIMATE-FEVER (Expérience E) a ensuite **réfuté** la porte rerank → NLI trouvée a posteriori sur SciFact-Open. Elle classe les claims avec réponse contre les claims naturellement sans réponse significativement *moins bien* que le rerank seul (ΔAUROC `−0,05`, IC à 97,5 % `[−0,09 ; −0,01]`). En revanche, les seuils PAC gelés sur SciFact maintiennent le FAR NEI naturel dans la bande de bruit pour toutes les portes (`1,0 %–6,7 %` sur 209 unités indépendantes).

**Jusqu'où un moteur de recherche peut-il savoir qu'il n'a pas la réponse, sans LLM ?**
Sur BEIR SciFact (572 composantes connexes du graphe biparti requêtes ↔ documents, 1 109 requêtes ; 172 composantes réellement retirées + 400 non retirées, 211 questions `test` avec réponse) :
- **Expérience B (115 grappes cal / 57 éval réelles, 200 graines)** : les seuils empiriques (FAR cal ≤ 5 %) atteignent **24,2 %–26,5 %** de couverture médiane mais leur FAR composantes au 95e centile monte à **14,0 %** ; PAC-LTT ($\alpha = \delta = 5\%$) maintient le p95 à **3,5 %–5,3 %** mais écrase la couverture médiane à **0,0 %–4,3 %** (à cause de `k ≤ 1/115` et d'un seul outlier soutenu par un résumé non annoté, la requête `224`).
- **Expérience C (572 composantes virtuelles LOCO sur l'index réellement servi `scifact_full`, $\alpha = \delta = 5\%$)** : retirer virtuellement les documents de chaque composante de ses candidats fournit 572 unités qu'un test KS ne distingue pas des 172 vraies (KS $p = 0,74$ en dense, $p = 0,52$ en rerank), portant la couverture déployée **PAC-LTT** à **15,6 %** (`dense_cosine`) et **19,0 %** (`bge-reranker-base`) pour **1,7 %–2,3 %** de FAR sur les 172 vraies composantes sans réponse.

> **Portée de la garantie conformale** : Clopper-Pearson PAC-LTT borne le taux de réponses à tort **au niveau des composantes** — $P(\ge 1\text{ réponse à tort dans une composante sans réponse}) \le \alpha$ avec probabilité $\ge 1 - \delta$ sous échangeabilité des composantes (tandis que le split conformal marginal borne $\mathbb{E}[\text{FAR}] \le \alpha$ en espérance) — **pas** sur chaque requête isolée ni sous dérive hors domaine.

## Expérience C — Calibration LOCO sur 572 composantes (`α = δ = 5 %`, `scifact_full`, CPU)

| Métrique | `dense_cosine` — **PAC-LTT** *(défaut `fast`)* | `dense_cosine` — Marginale | `bge-reranker-base` — **PAC-LTT** *(défaut `rerank`)* | `bge-reranker-base` — Marginale |
|---|---:|---:|---:|---:|
| Virtuelles ≈ vraies ? (écart KS, $p$ perm.) | `0,061` ($p = 0,74$) | `0,061` ($p = 0,74$) | `0,073` ($p = 0,52$) | `0,073` ($p = 0,52$) |
| FAR mesuré sur les 172 **vraies** composantes `[IC 95 %]` | **1,7 %** `[0,4 % ; 5,0 %]` | 2,3 % `[0,6 % ; 5,8 %]` | **2,3 %** `[0,6 % ; 5,8 %]` | 2,3 % `[0,6 % ; 5,8 %]` |
| FAR composantes moyen en éval (200 graines, 381/191) | **2,9 %** | 4,8 % | **2,9 %** | 5,1 % |
| Couverture éval médiane `[p05, p95]` (200 graines) | **13,7 %** `[9,3 % ; 18,4 %]` | 17,6 % `[13,0 % ; 22,8 %]` | **17,0 %** `[12,3 % ; 22,8 %]` | 25,1 % `[20,8 % ; 30,2 %]` |
| Seuil déployé $\tau$ (572 unités, `k/572`) | **`0,8526`** (`19/572`) | `0,8484` (`27/572`) | **`0,9908`** (`19/572`) | `0,9794` (`27/572`) |
| Couverture déployée (`/211` `test` avec réponse) | **15,6 %** (33/211) | 16,6 % (35/211) | **19,0 %** (40/211) | 24,2 % (51/211) |

Avec 572 unités, l'écart entre PAC-LTT et garantie en moyenne tombe à **1 point** en `dense_cosine` (`15,6 %` contre `16,6 %`, tout en ramenant $P(\text{FAR vrai} > 5\%)$ de `42,7 %` à `≤ 5 %`) ; les deux profils de l'API servent donc **PAC-LTT** par défaut (`calibration/*.pac_ltt.json`).

![Courbe FAR vs couverture disjointe de l'Expérience B sur BEIR SciFact](docs/risk_coverage.png)

*Tableaux complets des Expériences A, B (sweep disjoint 200 graines 115/57, IC bootstrap par grappes `seed=42`, QPP multi-signaux) Expérience C, Expérience D (NLI, SciFact-Open) et Expérience E (pré-enregistrée, CLIMATE-FEVER) : [`docs/experiments.md`](docs/experiments.md).*

## Enseignements clés

- **L'hybride RRF égale ou bat les cross-encoders pour 110× moins de latence** : RRF (`pgvector` + `bm25s`, ~8 ms en éval) atteint `nDCG@10 = 0,722` (+3,6 pts vs BM25, IC 95 % `[+1,5 ; +5,6]`). `MiniLM-L-6-v2` dégrade (-2,0 pts) et `bge-reranker-base` n'ajoute que +0,1 pt pour ~870 ms.
- **Piège silencieux de `pgvector`** : par défaut `hnsw.ef_search = 40` tronque silencieusement les requêtes `LIMIT 100` à 40 résultats. Forcer `SET LOCAL hnsw.ef_search = max(40, top_k)` fait gagner **+3,7 pts** de `Recall@100` dense (`0,904 → 0,942`). À l'échelle de SciFact (~5k docs), l'API utilise désormais une **recherche dense exacte** par défaut (`exact_dense_search=True`) pour rendre les scores de la porte totalement indépendants du graphe HNSW.
- **Taille d'échantillon vs signal de recherche (Expérience C)** : calibrer en LOCO sur 572 composantes sur `scifact_full` résout à la fois l'effondrement PAC à petite taille (`0–4 % → 15,6 %–19,0 %` déployés) et le décalage d'index `scifact_abstention` / `scifact_full`. Un audit des étiquettes ([`evals/label_noise_audit.json`](evals/label_noise_audit.json)) montre que l'ancien seuil `τ = 0,9544` venait d'un seul outlier soutenu par un résumé non annoté (requête `224`), tandis que l'écart CPU vs MPS reste `≤ 3e-6` sans aucune décision inversée. Même à 572 unités, la couverture plafonne à **~20–25 %** : la limite restante vient du signal de recherche lui-même.
- **Le NLI ne lève pas le plafond (Expérience D, pré-enregistrée)** : `DeBERTa-v3-base-mnli-fever-anli` (figé, CPU, jamais entraîné sur SciFact), avec le score $\max_{\text{top-10}} (1 - P(\text{neutre}))$, sépare *moins bien* que la recherche les claims avec et sans réponse sur BEIR SciFact (AUROC `0,60` contre `0,70`), car il trouve un résumé « décisif » pour presque tout claim biomédical (score médian des sans-réponse : `0,943`). Sur les 73 claims NEI naturels de SciFact-Open, les seuils gelés sur BEIR SciFact ne transfèrent pas de façon vérifiable (dense PAC : `8,2 %` de FAR sur les grappes NEI, `5/61`, IC `[2,7 % ; 18,1 %]`). Les portes a posteriori « rerank puis NLI » y séparaient le mieux (AUROC `0,82–0,84`).
- **Rerank → NLI réfuté sur un troisième jeu de données (Expérience E, pré-enregistrée)** : sur CLIMATE-FEVER (1 061 claims avec réponse contre 474 NEI naturels, 209 unités indépendantes ; [pré-enregistrement](docs/preregistration_experiment_e.md) commité avant tout score), les deux portes en deux étapes classent les claims significativement moins bien que `bge-reranker-base` seul. `rr1_prod` atteint une AUROC de `0,606` contre `0,658` (IC à 97,5 % du ΔAUROC `[−0,089 ; −0,013]`), `rr1_nli` seulement `0,562`, et toutes deux ne répondent qu'à `4,6 %–6,2 %` des claims avec réponse. Côté positif, les seuils gelés sur le LOCO de BEIR SciFact maintiennent le FAR NEI naturel dans la bande de bruit de `7,66 %` pour les quatre portes (dense `1,0 %`, rerank `6,7 %`) ; le seuil rerank *marginal* gelé, lui, la dépasse (`8,6 %`). Aucune porte NLI n'est servie par l'API.
- **Fiches de calibration vérifiées au démarrage** : les modèles sont figés sur un commit Hugging Face exact, exécutés sur CPU `float32` par défaut, et `verify_manifest` refuse de démarrer l'API si le SHA-256 du corpus, la révision d'un modèle, le device ou les paramètres de recherche divergent de la fiche `calibration/*.json` chargée (exposée sur `GET /v1/calibration`).

## Exemple

Après `make reproduce` puis `make api` (profil `fast` par défaut : hybride RRF + porte `dense_cosine` LOCO PAC-LTT sur 572 composantes à `τ = 0,8526`, vérifiée au démarrage via `calibration/fast.pac_ltt.json`) :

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

`ANSWERABLE` signifie « un passage pertinent existe », **pas** « l'affirmation est vraie » : une affirmation et sa négation passent la porte avec le même résumé. Trancher implication vs contradiction relève de l'étape suivante (NLI).

## Démarrage & API

Prérequis : Docker (ou OrbStack) et [`uv`](https://docs.astral.sh/uv/).

```bash
make reproduce   # sync, pgvector, lint/type/test, Exp A + B + extensions + C + figure (utilise les caches de reranking commités)
make api         # profil fast par défaut (calibration/fast.pac_ltt.json, PAC-LTT 572 grappes dense_cosine, tau=0.8526)
make api-rerank  # profil rerank (calibration/rerank.pac_ltt.json, PAC-LTT 572 grappes bge-reranker-base, tau=0.9908)
```

- `GET /health` : état PostgreSQL et nombre de documents indexés.
- `GET /v1/calibration` : fiche de calibration active vérifiée (`profile`, `guarantee`, `threshold`, `n_units`, `corpus_sha256`, révisions figées des modèles, `inference_device` ; renvoie `404` sans manifeste chargé).
- `POST /v1/search` : `mode` (`dense` | `bm25` | `hybrid_rrf` | `hybrid_rerank`, suit le profil actif si omis), avec latences par étape.
- `POST /v1/query` : renvoie `ANSWERABLE` avec passages citables ou `ABSTAINED` (`score`, `threshold`, `passages: []`). `make api` et `make api-rerank` épinglent leur fiche PAC-LTT sur 572 composantes via `EPOCHE_CALIBRATION_MANIFEST_PATH` (les fiches marginales sont également commitées sous `calibration/*.marginal.json` ; les seuils de repli dans `src/epoche/config.py` suivent PAC-LTT).
- **CI** : `ruff`, `mypy --strict` et `pytest` sur `pgvector/pgvector:pg16` avec faux modèles injectés (sans téléchargement de poids).

## Documentation & projet lié

- **Tableaux complets (Exp A–E), quantiles 200 graines, audit des étiquettes, limites et SHA-256** : [`docs/experiments.md`](docs/experiments.md)
- **Pré-enregistrement de l'Expérience E** (commité avant tout score CLIMATE-FEVER) : [`docs/preregistration_experiment_e.md`](docs/preregistration_experiment_e.md)
- **Décisions d'architecture et résultats négatifs** : [`docs/decisions.md`](docs/decisions.md)
- **Projet lié** : [Mêtis D0](https://github.com/NikoGandon/metis-d0) audite des documents avec des agents LLM dont chaque citation est vérifiée mot pour mot avant tout jugement. Épochè traite l'étape d'avant : décider, sans LLM, s'il existe de quoi répondre.

## Licence

[MIT](LICENSE)
