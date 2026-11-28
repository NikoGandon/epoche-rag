# Épochè (`epoche-rag`)

[![CI](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NikoGandon/epoche-rag/actions/workflows/ci.yml) · [English](README.md) | **Français**

> **ἐποχή** (*épochè*) : chez les sceptiques grecs, la suspension du jugement faute de preuve suffisante. **Épochè est la porte d'abstention calibrée qui se place avant le G de RAG.**

**En bref** — Sans LLM, un score de recherche ne permet pas de certifier des réponses à faible risque sur SciFact : les portes certifiées ne répondent qu'à 0–5 % des questions répondables (en médiane), tandis que les seuils non certifiés atteignent ~25 % mais dépassent la cible de 5 % d'erreurs sur de nombreux découpages. L'écart entre les deux vient du faible nombre d'exemples indépendants sans réponse ; le plafond d'environ 25 % vient, lui, du signal de recherche.

**Jusqu'où un moteur de recherche peut-il savoir qu'il n'a pas la réponse, sans LLM ?**
Sur BEIR SciFact (172 composantes connexes sans réponse réparties de manière disjointe sur 200 graines aléatoires : 115 en calibration / 57 en évaluation, zéro composante partagée, 211 questions `test` avec réponse) :
- **Les seuils empiriques** (FAR ≤ 5 % en calibration) atteignent **24,2 %–26,5 % de couverture médiane**, mais leur **FAR composantes au 95e centile monte à 14,0 %**.
- **La calibration conformale par composantes (LTT)** ($\alpha = 5\%$, $\delta = 5\%$) maintient le **FAR composantes au 95e centile à 3,5 %–5,3 %**, au prix d'une couverture médiane qui chute à **0,0 %–4,7 %** (jusqu'à 12,3 %–17,1 % au 95e centile) sur 115 composantes de calibration.

> **Portée de la garantie conformale** : Clopper-Pearson LTT borne le taux de réponses à tort **au niveau des composantes** — $P(\ge 1\text{ réponse à tort dans une composante sans réponse}) \le \alpha$ avec probabilité $\ge 1 - \delta$ sous échangeabilité des composantes avec ce protocole synthétique — **pas** sur chaque requête prise isolément.

![Abstention hors LLM sur BEIR SciFact — courbe FAR vs couverture](docs/risk_coverage.png)

## Évaluation disjointe sur 200 graines (115 grappes cal / 57 grappes éval, `cal ∩ éval = ∅`, 211 `test` avec réponse)

Valeurs : **médiane `[p05, p95]`** sur 200 partitions aléatoires disjointes des 172 composantes sans réponse :

| Porte (calibrée sur 115 grappes, évaluée sur 57 grappes disjointes) | Latence éval | Couverture (`/211`) | FAR requêtes | FAR composantes (`/57`) |
|---|---:|---:|---:|---:|
| `dense_cosine` (empirique, FAR cal ≤ 5 %) | ~8 ms | 24,2 % `[23,2 %, 28,5 %]` | 4,3 % `[0,9 %, 11,4 %]` | 5,3 % `[1,8 %, 14,0 %]` |
| `dense_cosine` (conformal grappes LTT, `m=1`) | ~8 ms | **0,0 %** `[0,0 %, 12,3 %]` | 0,0 % `[0,0 %, 3,9 %]` | **0,0 %** `[0,0 %, 3,5 %]` |
| `bge-reranker-base` (empirique, FAR cal ≤ 5 %) | ~870 ms | 26,5 % `[25,1 %, 32,7 %]` | 4,4 % `[0,9 %, 10,2 %]` | 7,0 % `[1,8 %, 14,0 %]` |
| `bge-reranker-base` (conformal grappes LTT, `m=1`) | ~870 ms | **4,3 %** `[4,3 %, 17,1 %]` | 0,0 % `[0,0 %, 3,4 %]` | **0,0 %** `[0,0 %, 5,3 %]` |
| `multisignal_fast` (7 signaux QPP, emp. OOF)\* | ~8 ms | 22,8 % `[16,6 %, 29,9 %]` | 3,7 % `[0,0 %, 11,1 %]` | 5,3 % `[0,0 %, 12,3 %]` |
| `multisignal_fast` (7 signaux QPP, conf. OOF `m=1`)\* | ~8 ms | **4,7 %** `[1,4 %, 9,5 %]` | 0,0 % `[0,0 %, 1,9 %]` | **0,0 %** `[0,0 %, 3,5 %]` |

*\*Portes apprises uniquement : 141/211 requêtes `test` avec réponse partagent une composante connexe avec `train` (les portes à score fixe `dense_cosine` et `bge-reranker-base` ne sont pas concernées). Tableaux complets `seed=42`, IC 95 % par bootstrap par grappes et sensibilité Bonferroni `m=3` : [`docs/experiments.md`](docs/experiments.md).*

## Enseignements clés

- **L'hybride RRF égale ou bat les cross-encoders pour 110× moins de latence** : RRF (`pgvector` HNSW + `bm25s`, ~8 ms) atteint `nDCG@10 = 0,722` (+3,6 pts vs BM25, IC 95 % `[+1,5 ; +5,6]`). `MiniLM-L-6-v2` dégrade (-2,0 pts) et `bge-reranker-base` n'ajoute que +0,1 pt pour ~870 ms.
- **Piège silencieux de `pgvector`** : par défaut `hnsw.ef_search = 40` tronque silencieusement les requêtes `LIMIT 100` à 40 résultats. Forcer `SET LOCAL hnsw.ef_search = max(40, top_k)` fait gagner **+3,7 pts** de `Recall@100` dense (`0,904 → 0,942`).
- **Pourquoi la certification à taille finie demande plus de composantes et un signal plus fort** : sur 115 composantes indépendantes, Clopper-Pearson (`α=5 %`, `δ=5 %`) n'autorise qu'au plus `k=1/115` erreur — un seul outlier sans réponse à score élevé pousse `dense_cosine` à `τ=0,9544` (0 % de couverture). Calibrer en déploiement sur **les 172 composantes** relâche le budget à `k=3/172` (`τ=0,8621` pour `fast`, `τ=0,9945` pour `rerank`), mais dépasser ~15–20 % de couverture à très bas risque nécessite probablement une vérification sémantique de type NLI (non testée ici ; piste future), évaluée sur un second corpus vierge.

## Exemple

Après `make reproduce` puis `make api` (profil `fast` par défaut : hybride RRF + porte `dense_cosine` conformale sur 172 composantes à `τ = 0,8621`, ~23 ms P50 / ~26 ms P95 par requête API sur Apple M5 avec connexion PostgreSQL persistante) :

```bash
curl -s -X POST http://127.0.0.1:8000/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "ADAR1 binds to Dicer to cleave pre-miRNA.", "top_k": 1}'
```

```jsonc
{
  "status": "ANSWERABLE",
  "score": 0.8759,
  "threshold": 0.8621,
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
{"status": "ABSTAINED", "score": 0.8032, "threshold": 0.8621, "passages": []}
```

`ANSWERABLE` signifie « un passage pertinent existe », **pas** « l'affirmation est vraie » : une affirmation et sa négation passent la porte avec le même résumé. Trancher implication vs contradiction relève de l'étape suivante (NLI).

## Démarrage & API

Prérequis : Docker (ou OrbStack) et [`uv`](https://docs.astral.sh/uv/).

```bash
make reproduce   # sync, pgvector, lint/type/test, Exp A + B + extensions + figure (utilise le cache de reranking commité)
make api         # profil fast par défaut (dense_cosine conformal 172 grappes, tau=0.8621, ~23 ms P50 API)
make api-rerank  # profil rerank (bge-reranker-base conformal 172 grappes, tau=0.9945, ~870 ms/req)
```

- `GET /health` : état PostgreSQL et nombre de documents indexés.
- `POST /v1/search` : `mode` (`dense` | `bm25` | `hybrid_rrf` | `hybrid_rerank`, suit le profil actif si omis), avec latences par étape.
- `POST /v1/query` : renvoie `ANSWERABLE` avec passages citables ou `ABSTAINED` (`score`, `threshold`, `passages: []`). Les deux profils servent par défaut leur seuil conformal par composantes sur 172 grappes (`m=1`, `k=3/172`, `ucb=0,0445`), surchargables via `EPOCHE_FAST_ABSTENTION_THRESHOLD` / `EPOCHE_ABSTENTION_THRESHOLD`.
- **CI** : `ruff`, `mypy --strict` et `pytest` sur `pgvector/pgvector:pg16` avec faux modèles injectés (sans téléchargement de poids).

## Documentation & projet lié

- **Tableaux complets, quantiles 200 graines, IC par grappes `seed=42`, limites et SHA-256** : [`docs/experiments.md`](docs/experiments.md)
- **Décisions d'architecture et résultats négatifs** : [`docs/decisions.md`](docs/decisions.md)
- **Projet lié** : [Mêtis D0](https://github.com/NikoGandon/metis-d0) audite des documents avec des agents LLM dont chaque citation est vérifiée mot pour mot avant tout jugement. Épochè traite l'étape d'avant : décider, sans LLM, s'il existe de quoi répondre.

## Licence

[MIT](LICENSE)
