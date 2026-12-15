# ETICS — des données non structurées aux données structurées

Projet M2 EID2 (USPN, 2026-2027). Le système analyse des documents d'organisations (PDF, DOCX, TXT, CSV/XLSX, images) pour :
1. construire une **base structurée** (SQLite) des organisations (schéma du sujet p.5), chaque valeur avec sa page et sa citation ;
2. dire si un document est **toxique**, selon 3 axes distincts : toxicité éthique, abus juridique, complexité (indicateur seul).
   Un verdict sans preuve suffisante est « indéterminé ».

## Installation
```bash
uv venv -p python3.13 .venv && uv pip install -p .venv/bin/python -r requirements.txt
cp .env.example .env   # renseigner GEMINI_API_KEY (gratuit), GROQ_API_KEY en option
```
OCR : Tesseract avec les langues `fra` et `eng` (`sudo apt install tesseract-ocr-fra`).

## Utilisation
```bash
.venv/bin/streamlit run etics/app.py                       # interface
.venv/bin/python -m etics.pipeline [--force] fichier.pdf   # traitement en ligne de commande
.venv/bin/python -m pytest -q                              # tests (LLM simulé)
```
Conception : `ARCHITECTURE.md`. Avancement : `PROGRESS.md`.

## Évaluation scientifique (phase 5)
```bash
.venv/bin/python -m eval.data                      # splits officiels, échantillons bornés (≈ 135 Mo conservés)
.venv/bin/python -m eval.unfair_tos --n-llm 300    # clauses abusives (LexGLUE), M0–M7
.venv/bin/python -m eval.civil_comments --n-llm 300 # toxicité langagière, M0–M7
.venv/bin/python -m eval.cuad --contracts 8 --questions 4  # RAG : recherche + extraction de clauses
.venv/bin/python -m eval.report                    # tableaux results/RESULTS.md + figures results/figures/
```
- Modèles : M0 Dummy (stratifié), M1 TF-IDF+LogReg, M2 TF-IDF+LinearSVM, M3 Embeddings+LogReg, M4 Embeddings+LinearSVM,
  M5 LLM zero-shot, M6 LLM few-shot (exemples fixes du train), M7 LLM + RAG (plus proches voisins du train).
- Protocole : hyperparamètre C et seuils choisis sur **validation** ; test jamais utilisé pour régler.
  Tous les modèles sont comparés sur le **même échantillon** de test (seed 42). IC 95 % par bootstrap apparié (1 000 tirages).
- Les appels LLM sont mis en cache : une seconde exécution est gratuite et reproductible. Si le quota est épuisé, les lots
  manquants sont comptés (`failed_batches`, `coverage`) et le modèle est exclu des comparaisons. Rien n'est inventé.
- Résultats : onglet « Benchmark des modèles » de l'interface. Analyse d'erreurs : `docs/ANALYSE_ERREURS.md`.
  Guide d'annotation du jeu français : `docs/GUIDE_ANNOTATION.md`.
