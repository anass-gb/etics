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
