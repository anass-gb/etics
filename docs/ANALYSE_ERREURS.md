# Analyse des erreurs

_Généré par `python -m eval.errors` à partir de `results/` — ne pas éditer à la main._

## 1. unfair_tos (clauses abusives, multilabel) — échantillon commun n = 300

Erreur = au moins un label différent de l'annotation de référence.

| Modèle | Phrases en erreur | Faux positifs purs (aucun label attendu) | Faux négatifs purs (label manqué, rien prédit) | Mauvaise catégorie |
|---|---|---|---|---|
| M0 Dummy (stratifié) | 56 (19%) | 23 | 31 | 2 |
| M1 TF-IDF + LogReg | 18 (6%) | 3 | 11 | 4 |
| M2 TF-IDF + LinearSVM | 21 (7%) | 6 | 12 | 3 |
| M3 Embeddings + LogReg | 27 (9%) | 12 | 11 | 4 |
| M4 Embeddings + LinearSVM | 25 (8%) | 14 | 9 | 2 |
| M5 LLM zero-shot | 80 (27%) | 70 | 2 | 8 |
| M6 LLM few-shot | 69 (23%) | 56 | 2 | 11 |
| M7 LLM + RAG (kNN train) | 34 (11%) | 26 | 3 | 5 |

Labels sur-prédits (faux positifs par label) — modèles LLM :

| Label | M5 | M6 | M7 |
|---|---|---|---|
| Limitation of liability | 28 | 17 | 11 |
| Arbitration | 25 | 21 | 7 |
| Unilateral change | 9 | 11 | 5 |
| Unilateral termination | 5 | 6 | 3 |
| Contract by using | 7 | 5 | 1 |
| Jurisdiction | 4 | 5 | 2 |
| Content removal | 3 | 4 | 2 |
| Choice of law | 2 | 3 | 3 |

Labels manqués (faux négatifs par label) — tous modèles sauf M0 :

| Label | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---|---|---|---|---|---|---|
| Unilateral change | 6 | 7 | 5 | 5 | 1 | 1 | 3 |
| Unilateral termination | 2 | 3 | 2 | 2 | 1 | 1 | 2 |
| Limitation of liability | 2 | 2 | 3 | 2 | 0 | 0 | 0 |
| Contract by using | 1 | 1 | 2 | 1 | 0 | 0 | 0 |
| Arbitration | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| Choice of law | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Jurisdiction | 1 | 0 | 0 | 0 | 0 | 0 | 0 |

- Phrases mal classées par **tous** les modèles M1–M7 : **4**.
- Phrases mal classées par les trois LLM mais par aucun modèle classique : **14**.

Exemples d'erreurs communes à tous les modèles (texte tronqué à 160 caractères) :

- id 492 — référence [] — « by using the services , you agree that :… »
- id 568 — référence [] — « the courts in some countries may not apply the laws of england and wales to some disputes related to these terms .… »
- id 741 — référence ['Unilateral termination'] — « we may change or discontinue any of our services .… »
- id 759 — référence ['Unilateral change'] — « we have the right to limit how you connect and interact on our services .… »

Longueur moyenne (caractères) des phrases en erreur : M0 204, M1 192, M2 182, M3 185, M4 187, M5 193, M6 188, M7 192.

## 2. Civil Comments (toxicité langagière, binaire) — échantillon commun n = 300 (24 toxiques)

| Modèle | Erreurs | Faux positifs | Faux négatifs | Longueur moy. FP | Longueur moy. FN |
|---|---|---|---|---|---|
| M0 Dummy (stratifié) | 44 | 22 | 22 | 334 | 282 |
| M1 TF-IDF + LogReg | 25 | 13 | 12 | 237 | 308 |
| M2 TF-IDF + LinearSVM | 19 | 6 | 13 | 382 | 333 |
| M3 Embeddings + LogReg | 36 | 24 | 12 | 233 | 376 |
| M4 Embeddings + LinearSVM | 34 | 21 | 13 | 257 | 355 |
| M5 LLM zero-shot | 24 | 7 | 17 | 234 | 312 |
| M6 LLM few-shot | 30 | 18 | 12 | 175 | 355 |
| M7 LLM + RAG (kNN train) | 23 | 6 | 17 | 265 | 296 |

- Commentaires toxiques manqués par **tous** les modèles M1–M7 : **5** (ids : [888, 2193, 3697, 3843, 4842]).
- Commentaires non toxiques signalés par **tous** les modèles : **1**.
- Les textes ne sont pas reproduits ici (contenus injurieux) ; ils sont consultables dans `results/civil_comments_errors.json`.

## 3. CUAD (RAG et extraction de clauses)

- M5 LLM contrat entier : 32 questions (16 avec réponse), réponses trouvées 56%, abstentions correctes 94%, citations hallucinées 6%.
- M7 LLM + RAG : 32 questions (16 avec réponse), réponses trouvées 50%, abstentions correctes 94%, citations hallucinées 0%.

## 4. Moteur ETICS (calibration) — erreurs de gravité

| Tranche de score | n | Score moyen | Taux réel de clauses abusives |
|---|---|---|---|
| 0.0–0.1 | 240 | 0.00 | 0.04 |
| 0.5–0.6 | 2 | 0.60 | 0.00 |
| 0.6–0.7 | 12 | 0.70 | 0.33 |
| 0.7–0.8 | 3 | 0.75 | 1.00 |
| 0.8–0.9 | 29 | 0.81 | 0.31 |
| 0.9–1.0 | 14 | 0.91 | 0.64 |

## 5. Lecture qualitative (à partir des tableaux ci-dessus et des exemples)

- **LLM zero/few-shot sur unfair_tos** : la majorité des erreurs sont des faux positifs (phrases jugées abusives
  sans label de référence), surtout « Limitation of liability ». Les LLM appliquent une notion d'abus plus large que
  le guide d'annotation de LexGLUE (ex. clauses de non-remboursement ou d'absence de contrôle des contenus tiers).
  Le RAG par plus proches voisins (M7) réduit fortement ces faux positifs en montrant des phrases annotées proches.
- **Modèles classiques** : M1 et M2 (TF-IDF) se trompent surtout par faux négatifs, en particulier sur
  « Unilateral change » (formulations peu fréquentes dans le train) ; M3/M4 (embeddings) répartissent leurs
  erreurs entre faux positifs et faux négatifs.
- **Civil Comments** : les 5 commentaires toxiques manqués par tous les modèles ne contiennent pas d'insulte
  explicite (insinuation sur une personne, stéréotype national, ton condescendant) ; certains relèvent d'un
  désaccord d'annotation possible. D'où l'ajout au moteur d'une consigne « toxicité explicite / implicite ».
  M5 et M7 privilégient la précision (peu de faux positifs, davantage de faux négatifs).
- **Calibration** : le score de gravité brut est surconfiant (tranche 0,8–0,9 : environ un tiers de clauses
  réellement abusives sur l'échantillon) ; il est donc présenté comme un indicateur ordinal, pas une probabilité.

Limites : échantillon de 300 exemples par jeu (IC larges), benchmarks en anglais alors que l'application vise
aussi le français ; aucun gold humain français n'a encore été constitué (voir docs/GUIDE_ANNOTATION.md).
