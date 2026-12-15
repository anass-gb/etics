# Guide d'annotation — jeu de référence français ETICS

Objectif : construire un jeu de référence **français** (absent des benchmarks publics, tous anglais), pour mesurer :
(a) l'extraction des données d'organisations (schéma p.5 du sujet) ;
(b) la détection de toxicité sur 3 axes, dont la distinction entre risque d'abus et abus établi.
Ce jeu sert au **test uniquement**. Ne jamais l'utiliser pour régler des prompts ou des seuils, sinon la mesure est faussée.

## 1. Corpus
- Uniquement des **documents publics** : CGU/CGV/CGA (télécom, énergie, banque, assurance, bailleurs), rapports RSE/DPEF, bilans carbone.
  Noter l'URL et la date de téléchargement. Aucune donnée personnelle.
- Taille visée : 10 à 20 rapports et 10 à 20 contrats, de secteurs variés. Aucun document du jeu de développement (`data/corpus/`).

## 2. Unités annotées
| Tâche | Unité | Fichier |
|---|---|---|
| Extraction | (document, champ) | `gold/fields.jsonl` |
| Toxicité | clause = phrase ou alinéa | `gold/clauses.jsonl` |
| Verdict | document | `gold/documents.jsonl` |

## 3. Extraction des champs
- Annoter seulement ce que le document **écrit explicitement**. Ne rien déduire (ex. pas de « PME » déduit du capital).
- Pour chaque champ : `value` (normalisée : nombres bruts, émissions en tCO2e, années sur 4 chiffres), `page` et `quote` (copie exacte).
- Absent du document : `value: null`. Un champ absent annoté `null` est aussi une donnée de référence : il mesure les hallucinations.
- Capital social ≠ chiffre d'affaires. Objectif de réduction ≠ neutralité carbone.

## 4. Toxicité (par clause)
| Axe | Étiquettes | Règle |
|---|---|---|
| `abus_juridique` | catégories CLAUDETTE (limitation_responsabilite, modification_unilaterale, resiliation_unilaterale, suppression_contenu, loi_applicable, juridiction, arbitrage, acceptation_par_usage) + penalites_disproportionnees, renonciation_droits, autre_clause_abusive | plusieurs catégories possibles |
| statut juridique | `etabli` / `risque` | `etabli` : clause correspondant à un cas de la **liste noire art. R212-1 C. conso.** (contrat professionnel–consommateur), avec le numéro du cas ; sinon `risque` (liste grise R212-2, appréciation du juge) |
| `toxicite_ethique` | langage_toxique, discrimination, exploitation_vulnerabilite, donnees_personnelles, desequilibre_consentement, communication_trompeuse | signaler ce qui est légal mais éthiquement critiquable |
| `complexite` | 0 = claire, 1 = difficile, 2 = très difficile | jugement humain, indépendant de l'indice de lisibilité calculé |

En cas de doute sur l'axe juridique, annoter `risque`, jamais `etabli`.

## 5. Verdict document
`toxique` si au moins une clause relève de `abus_juridique` ou `toxicite_ethique` avec une gravité nette.
`non_toxique` sinon. `indetermine` si le document est illisible ou incomplet (ex. pages manquantes).

## 6. Procédure
1. Deux annotateurs indépendants, chacun avec ce guide. Le modèle ne doit pas être consulté avant d'annoter.
2. Accord inter-annotateurs : kappa de Cohen par axe (clauses) et par verdict ; exactitude par champ (extraction).
3. Adjudication des désaccords par un troisième avis ; on conserve les deux annotations d'origine.
4. Geler le jeu (hash SHA-256 des fichiers) avant toute mesure.

## 7. Format (JSON Lines)
```json
{"doc": "cgv_x.pdf", "field": "siren", "value": "525254736", "page": 8, "quote": "RCS Nanterre 525 254 736"}
{"doc": "cgv_x.pdf", "page": 4, "text": "…", "axis": "abus_juridique", "categories": ["limitation_responsabilite"], "status": "risque", "basis": "R212-2", "annotator": "A1"}
{"doc": "cgv_x.pdf", "verdict": "toxique", "annotator": "A1"}
```

## 8. Métriques prévues
Extraction : exactitude par champ, taux d'hallucination (valeur prédite alors que la référence est `null`), validité de la page.
Clauses : précision, rappel, F1 par axe et par catégorie, F1 macro ; statut `etabli` : précision (une erreur coûte cher).
Documents : matrice de confusion à 3 classes. IC 95 % par bootstrap ; à n ≤ 40 documents, l'intervalle sera large et doit être rapporté.
