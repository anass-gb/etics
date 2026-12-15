# Guide utilisateur

L'application se lance avec `streamlit run etics/app.py`. On navigue avec le menu latéral, et le champ
**Annotateur** (en bas du menu) identifie la personne qui valide ou corrige les résultats.

## 1. Analyser des documents — « Analyse documentaire »
1. Glisser-déposer un ou plusieurs fichiers (PDF, DOCX, TXT, MD, CSV, XLSX, images ; 50 Mo maximum chacun).
2. Cliquer sur **Lancer l'analyse**. Chaque fichier affiche sa progression : lecture et OCR, indexation,
   extraction, toxicité.
3. Une carte de résultat s'affiche par document (verdict, score, couverture, complétude, avertissements).
   Un document déjà analysé (même empreinte) n'est pas retraité, sauf si l'option « Réanalyser » est cochée.

## 2. Lire un résultat — « Toxicité »
- **Verdict** (toxique, non toxique, indéterminé), avec son motif et le niveau de gravité.
- **Jauge /100** : gravité maximale des constats prouvés. Le **radar** montre les six dimensions.
- **Fiabilité** : part du texte analysée, citations vérifiées (exactes ou réalignées), propositions écartées,
  avancement de la revue humaine.
- Onglets par axe. Chaque constat donne la catégorie, l'abus établi ou le risque juridique, la gravité, la nature
  (explicite ou implicite), la page, la citation et la justification. Boutons disponibles :
  - **Passage source** : le texte du document autour de la citation, surlignée ;
  - **Confirmer / Écarter** : revue humaine (le nom de l'annotateur est obligatoire) ;
  - **Corriger la catégorie** : catégorie correcte et commentaire ;
  - **Proposer une reformulation** : version plus équilibrée générée par l'IA, comparaison avant/après,
    modifications et points à vérifier. **À valider par un juriste.**
- **Lecteur du document** : la page PDF avec les passages surlignés (couleur selon la gravité) et un accès
  direct aux pages qui contiennent des constats.
- **Contrôles** : incohérences de données (ex. total ≠ somme des scopes), contradictions internes (deux citations),
  tentatives d'injection de prompt, pages ou analyse incomplètes.
- **Revue humaine** : comparaison prédiction / verdict après revue / verdict corrigé, correction du verdict
  (justification obligatoire) et historique.
- **Rapport d'audit PDF** (en haut à droite) : identification, résumé, score, dimensions, preuves,
  contrôles, données extraites, recommandations et limites.

## 3. Données — « Données structurées » et « Matrice Doc × Questions »
- Chaque champ a un statut : **Prouvée** (page et citation), **Saisie utilisateur**, **Manquante** (absente du
  document), **Rejetée** (preuve absente, incohérente ou valeur implausible, ex. SIREN invalide),
  **Non applicable** (sans objet pour ce type de document).
- Recherche, filtres, tri, export CSV/JSON, complétude par document. Les questions de l'agent permettent de
  compléter une valeur manquante, enregistrée avec la provenance « saisie utilisateur ».
- La matrice montre, pour chaque document et chaque question, la page de la preuve. Choisir une cellule affiche la citation.

## 4. Assistant RAG
Poser une question en langage naturel, ou choisir une suggestion. Chaque réponse cite ses sources [S1], [S2]…
avec le document et la page. Une réponse sans source est signalée comme non fiable. Les conversations sont
conservées dans l'historique.

## 5. Comparaison
- **Plusieurs documents** : scores, verdicts et radar superposé.
- **Deux versions d'un contrat** : paragraphes modifiés (avant/après), ajoutés et supprimés, ainsi que les
  catégories problématiques apparues ou disparues.
- **Doublons et contradictions** : quasi-doublons ; valeurs divergentes pour une même organisation (identité,
  ou chiffres d'une même année).

## 6. Annotations, pilotage et paramètres
- **Annotations humaines** : historique signé de toutes les corrections, filtrable, exportable en JSONL ou CSV
  (jeu de référence pour une évaluation future). Les prédictions d'origine ne sont jamais modifiées.
- **Dashboard** : distribution des scores, verdicts par type, constats par catégorie, comparaison des
  organisations, émissions déclarées.
- **Benchmark scientifique** : résultats M1–M7 (métriques, IC 95 %, matrices de confusion, ROC, latence),
  CUAD et calibration du score. Ils sont lus dans `results/` ; une évaluation non exécutée n'est pas affichée.
- **Paramètres** : moteur LLM, état de la clé (jamais affichée), consommation mesurée, informations techniques.

## Bonnes pratiques
- Un verdict automatique est une **aide à la décision**. Confirmez les constats importants avant de les utiliser.
- « Indéterminé » signifie que l'analyse est incomplète (quota, panne) : relancez l'analyse.
- Vérifiez le panneau **Contrôles** pour les documents scannés ou incomplets.
