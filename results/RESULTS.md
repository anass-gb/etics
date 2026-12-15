# Résultats expérimentaux (générés par `python -m eval.report` à partir de `results/*.json`)

## unfair_tos (LexGLUE) — test officiel n=1607 ; échantillon commun n=300 (34 phrases abusives) ; date 2026-12-15

| Modèle | Test complet macro-F1 | Test complet micro-F1 | F1 binaire (abusif) | Échantillon macro-F1 [IC95] | Échantillon F1 binaire [IC95] | Δ macro-F1 vs M1 [IC95] | Couverture | Latence |
|---|---|---|---|---|---|---|---|---|
| M0 Dummy (stratifié) | 0.021 | 0.021 | 0.114 | 0.018 [0.000–0.050] | 0.100 [0.000–0.206] | -0.528 [-0.630–-0.321] | 100% | 0.00 ms/ex. |
| M1 TF-IDF + LogReg | 0.724 | 0.743 | 0.825 | 0.546 [0.341–0.639] | 0.767 [0.625–0.868] | 0.000 [0.000–0.000] | 100% | 0.17 ms/ex. |
| M2 TF-IDF + LinearSVM | 0.709 | 0.732 | 0.817 | 0.551 [0.331–0.662] | 0.710 [0.566–0.824] | 0.005 [-0.095–0.099] | 100% | 0.17 ms/ex. |
| M3 Embeddings + LogReg | 0.639 | 0.639 | 0.701 | 0.489 [0.293–0.592] | 0.667 [0.525–0.790] | -0.057 [-0.160–0.060] | 100% | 0.06 ms/ex. |
| M4 Embeddings + LinearSVM | 0.676 | 0.677 | 0.727 | 0.544 [0.365–0.636] | 0.685 [0.548–0.800] | -0.002 [-0.137–0.161] | 100% | 0.02 ms/ex. |
| M5 LLM zero-shot | — | — | — | 0.425 [0.294–0.517] | 0.471 [0.364–0.566] | -0.121 [-0.253–0.056] | 100% | 7.6 s/appel (25 ex.) |
| M6 LLM few-shot | — | — | — | 0.424 [0.300–0.513] | 0.525 [0.417–0.625] | -0.122 [-0.244–0.053] | 100% | 11.3 s/appel (25 ex.) |
| M7 LLM + RAG (kNN train) | — | — | — | 0.530 [0.368–0.644] | 0.681 [0.562–0.780] | -0.016 [-0.161–0.162] | 100% | 10.2 s/appel (25 ex.) |

Consommation API et sorties invalides (LLM) :

| Modèle | Appels live | Appels en cache | Lots en échec | Jetons entrée | Jetons sortie | Sorties invalides | Labels hors schéma | Ids manquants |
|---|---|---|---|---|---|---|---|---|
| M5 LLM zero-shot | 0 | 12 | 0 | 13237 | 5954 | 0 | 0 | 0 |
| M6 LLM few-shot | 1 | 11 | 0 | 30313 | 5892 | 0 | 0 | 0 |
| M7 LLM + RAG (kNN train) | 0 | 12 | 0 | 63507 | 5465 | 0 | 0 | 0 |

## Civil Comments — train 10000, validation 5000, test 5000 (sous-échantillons des splits officiels) ; échantillon commun n=300 (24 toxiques)

| Modèle | Test F1 | Précision | Rappel | ROC-AUC | AP | Échantillon F1 [IC95] | Δ F1 vs M1 [IC95] | Couverture |
|---|---|---|---|---|---|---|---|---|
| M0 Dummy (stratifié) | 0.085 | 0.085 | 0.084 | nan | nan | 0.083 [0.000–0.208] | -0.406 [-0.565–-0.221] | 100% |
| M1 TF-IDF + LogReg | 0.428 | 0.393 | 0.469 | 0.835 | 0.443 | 0.490 [0.294–0.654] | 0.000 [0.000–0.000] | 100% |
| M2 TF-IDF + LinearSVM | 0.419 | 0.476 | 0.375 | 0.834 | 0.448 | 0.537 [0.316–0.706] | 0.047 [-0.046–0.133] | 100% |
| M3 Embeddings + LogReg | 0.402 | 0.371 | 0.439 | 0.839 | 0.385 | 0.400 [0.244–0.549] | -0.090 [-0.256–0.090] | 100% |
| M4 Embeddings + LinearSVM | 0.417 | 0.365 | 0.485 | 0.842 | 0.396 | 0.393 [0.235–0.548] | -0.097 [-0.279–0.090] | 100% |
| M5 LLM zero-shot | — | — | — | — | — | 0.368 [0.162–0.562] | -0.121 [-0.346–0.100] | 100% |
| M6 LLM few-shot | — | — | — | — | — | 0.444 [0.256–0.606] | -0.045 [-0.262–0.190] | 100% |
| M7 LLM + RAG (kNN train) | — | — | — | — | — | 0.378 [0.160–0.571] | -0.111 [-0.356–0.111] | 100% |

Consommation API et sorties invalides (LLM) :

| Modèle | Appels live | Appels en cache | Lots en échec | Jetons entrée | Jetons sortie | Sorties invalides | Labels hors schéma | Ids manquants |
|---|---|---|---|---|---|---|---|---|
| M5 LLM zero-shot | 12 | 0 | 0 | 21395 | 6276 | 0 | 0 | 0 |
| M6 LLM few-shot | 12 | 0 | 0 | 32699 | 5615 | 0 | 0 | 0 |
| M7 LLM + RAG (kNN train) | 12 | 0 | 0 | 92497 | 5403 | 0 | 0 | 0 |

## CUAD — split officiel test (102 contrats)

### Recherche de passages (RAG)

| Récupérateur | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | n questions |
|---|---|---|---|---|---|---|
| M0 aléatoire | 0.134 | 0.232 | 0.300 | 0.470 | 0.213 | 1244 |
| TF-IDF (≈M1/M2) | 0.381 | 0.584 | 0.668 | 0.776 | 0.504 | 1244 |
| Embeddings multilingues (≈M3/M4) | 0.209 | 0.370 | 0.469 | 0.617 | 0.321 | 1244 |

### Extraction de clauses par LLM (échantillon borné : 8 contrats × 4 questions)

| Mode | n | Réponses trouvées (F1 jetons ≥ 0,5) | F1 jetons moyen | Abstentions correctes | Citations hallucinées | Citations réalignées | Appels live/cache | Latence moy. | Jetons entrée/sortie |
|---|---|---|---|---|---|---|---|---|---|
| M5 LLM contrat entier | 32 | 0.56 | 0.59 | 0.94 | 0.06 | 0.00 | 8/0 | 6.37 s | 41066/2707 |
| M7 LLM + RAG | 32 | 0.50 | 0.48 | 0.94 | 0.00 | 0.00 | 8/0 | 6.97 s | 14853/2458 |
