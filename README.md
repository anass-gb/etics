# ETICS — des données non structurées aux données structurées

Projet de Master 2 EID2 (USPN, 2026-2027). ETICS analyse des documents d'organisations (contrats, rapports RSE,
messages, scans ; PDF, DOCX, TXT, CSV/XLSX, images) et :

1. construit une **base de données structurée** (SQLite, schéma du sujet p.5). Chaque valeur est prouvée par une
   page et une citation ; une valeur sans preuve reste vide ;
2. dit si un document est **toxique** selon trois axes distincts : toxicité éthique, abus juridique (risque ou abus
   établi) et complexité (indicateur seul). Un verdict sans preuves suffisantes est « indéterminé ».

Briques : OCR (Tesseract), LLM (Gemini, Groq en secours), agent d'extraction, RAG (embeddings multilingues),
chatbot, tableaux de bord, benchmark scientifique.

## Démarrage rapide
Prérequis : Linux ou macOS (sous Windows, utiliser WSL), Python 3.13, [uv](https://docs.astral.sh/uv/), Tesseract
(`sudo apt install tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng`) et une clé Gemini gratuite
(https://aistudio.google.com/apikey).
```bash
git clone https://github.com/anass-gb/etics.git && cd etics
uv venv -p python3.13 .venv && uv pip install -p .venv/bin/python -r requirements.txt
cp .env.example .env                       # puis coller votre clé après GEMINI_API_KEY=
.venv/bin/streamlit run etics/app.py       # interface sur http://localhost:8501
.venv/bin/python -m pytest -q              # 62 tests, LLM simulé
```
Dans l'application : **Analyse documentaire** (importer un fichier) → **Toxicité** (verdict, preuves, rapport PDF)
→ **Données structurées** → **Assistant RAG**.
Détails : [docs/INSTALLATION.md](docs/INSTALLATION.md) · utilisation : [docs/GUIDE_UTILISATEUR.md](docs/GUIDE_UTILISATEUR.md).

## Fonctionnalités
| Domaine | Ce que fait l'application |
|---|---|
| Ingestion | Multi-format, OCR français/anglais des pages scannées, imports multiples, doublons exacts refusés (SHA-256) |
| Extraction | Un appel LLM groupé (champs et questions), champs adaptés au type de document, validation (citation retrouvée, nombre présent, SIREN/TVA/années plausibles), incohérences entre champs |
| Toxicité | Trois axes, toxicité explicite et implicite, analyse en contexte, abus établi (R212-1) ou risque, contradictions internes prouvées par deux citations, score /100 et gravité |
| Sécurité | Document délimité et marqué comme donnée, repérage des injections de prompt, sorties LLM validées, clés jamais affichées, échappement HTML |
| Visualisation | Lecteur PDF avec surlignage selon la gravité, navigation directe vers les pages, passage source surligné |
| Rapport | Rapport d'audit PDF (identification, résumé, score, dimensions, preuves, données, recommandations, limites) |
| Reformulation | Proposition de clause plus équilibrée, avant/après, explications, avertissement juridique |
| Revue humaine | Confirmer ou écarter, corriger la catégorie et le verdict ; annotations signées et stockées à part ; historique ; export JSONL/CSV |
| Comparaison | Plusieurs documents (radar), deux versions d'un contrat (diff), quasi-doublons, contradictions entre documents |
| RAG / chatbot | Réponses citées [S#] avec document et page, historique des conversations, suggestions |
| Pilotage | Dashboard Plotly, benchmark M1–M7, calibration, paramètres et consommation API |

## Évaluation scientifique
Résultats complets, protocole et justification des choix : **[docs/EVALUATION.md](docs/EVALUATION.md)**.
Analyse des erreurs : [docs/ANALYSE_ERREURS.md](docs/ANALYSE_ERREURS.md) · limites : [docs/LIMITES.md](docs/LIMITES.md).

Points clés (échantillon commun de 300 exemples, IC 95 % bootstrap) :
- unfair_tos : meilleur F1 « clause abusive » pour TF-IDF + LR (0,767) ; le LLM avec RAG d'exemples (M7) atteint
  0,681, différence de macro-F1 non significative ;
- Civil Comments : F1 de 0,37 à 0,54 selon le modèle, aucun écart significatif avec M1 ;
- CUAD : le RAG supprime les citations hallucinées (0 % contre 6 % avec le contrat entier) ;
- score de l'application : seuil 0,5 confirmé sur validation, score surconfiant (ECE 0,11, réduite à 0,03 après calibration isotone).

```bash
.venv/bin/python -m eval.data && .venv/bin/python -m eval.unfair_tos --n-llm 300
.venv/bin/python -m eval.civil_comments --n-llm 300 && .venv/bin/python -m eval.cuad --contracts 8 --questions 4
.venv/bin/python -m eval.calibration --n-val 300 && .venv/bin/python -m eval.report && .venv/bin/python -m eval.errors
```

## Organisation du dépôt
```
etics/            moteur (ingest, filters, index, evidence, extract, toxicity, validate, security, pipeline,
                  annotations, rewrite, report, viewer, compare, chat, llm, db, schema) + ui/ (Streamlit)
prompts/          prompts versionnés (extraction, toxicité, reformulation)
eval/             benchmarks reproductibles → results/
tests/            pytest (unitaires, intégration, robustesse ; LLM simulé uniquement ici)
docs/             évaluation, erreurs, limites, installation, guide utilisateur, guide d'annotation
```
Conception : [ARCHITECTURE.md](ARCHITECTURE.md) · avancement : [PROGRESS.md](PROGRESS.md).
