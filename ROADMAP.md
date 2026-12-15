# ROADMAP — ETICS

Légende priorité : **MVP** = à livrer ce soir (2026-12-15) · **V1** = version de soutenance · **Bonus**.

## Phase 0 — Analyse & planification ✅
Livrables : REQUIREMENTS, ARCHITECTURE, ROADMAP, CLAUDE.md, PROGRESS.
Validation : exigences R1–R9 tracées vers des modules.

## Phase 1 — Socle (MVP) ✅
- [x] `git init`, `.gitignore`, venv `.venv` (Py 3.13, uv), `requirements.txt`, `.env.example`, `config.yaml`
- [x] `llm.py` : Gemini principal, Groq secours, cache, JSON, appels groupés
- [x] `schema.py` (schéma p.5 + 3 axes + verdict indéterminé), `toxicity.aggregate`, `db.py` (SQLite)
- [x] Clé Gemini dans `.env` + appel réel de vérification (Groq optionnel)
- **Validation** : `pytest` vert (mocks LLM) ✅ ; un appel LLM JSON réel réussi ✅.

## Phase 2 — Ingestion & filtres (MVP) ✅
- [x] `ingest.py` PDF/DOCX/TXT/XLSX/CSV, texte par page ; OCR Tesseract (images, PDF scannés) — **obligatoire avant V1**
- [x] `filters.py` (nettoyage, langue, type de document)
- [x] `chunk.py` + `index.py` (fastembed, top-k)
- **Validation** : tests sur 1 fichier de chaque format (fixtures générées dans `tests/`) ; recherche retourne la bonne page sur un cas connu.

## Phase 3 — Agent d'extraction + toxicité (MVP) ✅
- [x] `extract.py` : un appel LLM groupé par document → JSON → validation → preuve obligatoire → questions manquantes
- [x] `toxicity.py` : détection par axes (abus juridique, toxicité éthique : LLM groupé ; complexité : déterministe) → `aggregate` (déjà fait)
- [x] `grid.py` + `questions.yaml` : matrice Doc × Q
- **Validation** : sur 2–3 documents publics réels (1 rapport RSE, 1 CGU, 1 texte toxique), résultats stockés en BD avec page de preuve ; vérification manuelle notée dans PROGRESS.

## Phase 4 — Interface (MVP) ✅
- [x] `app.py` Streamlit : Upload · Documents/BD · Matrice Doc×Q · Toxicité (preuves) · Chat RAG · Dashboard (barres, histogramme, camembert…)
- [x] Export CSV/JSON
- **Validation** : démo bout-en-bout upload → verdict → chat → graphique, sans erreur.

**➜ Jalon MVP atteint le 2026-12-15** : application fonctionnelle de bout en bout (voir PROGRESS).

## Phase 5 — Évaluation scientifique (V1) ✅
- [x] `eval/unfair_tos.py` : M0–M7, F1 macro/micro, bootstrap apparié
- [x] `eval/civil_comments.py` (échantillon borné)
- [ ] Gold manuel FR : guide d'annotation ✅ et outil d'annotation + export ✅ ; annotation humaine à réaliser
- [x] `eval/cuad.py` (Recall@k, MRR, hallucination) ; `eval/calibration.py` ; `eval/errors.py`
- **Validation** : `results/*.json` générés par script, rejouables ; aucun chiffre hors de ces fichiers.

## Phase 6 — Qualité & docs (V1) ✅
- [x] Tests unitaires, d'intégration et de robustesse (62) ; README, installation, guide utilisateur
- [x] Analyse d'erreurs, limites, éthique (docs/)

## Phase 7 — Bonus (partiel)
- [x] Reformulation des clauses toxiques, rapport d'audit PDF, lecteur surligné, comparaison, revue humaine.
- [ ] clustering/graphe des organisations (schéma p.2 « IA/BI ») ; Qdrant/PostgreSQL ; Ollama local ; FastAPI.

## Risques
| Risque | Impact | Parade |
|---|---|---|
| **Disque : 1,5 Go libre** | install bloquée | deps légères (pas de torch) ; nettoyage sans risque ≈ 9 Go (voir PROGRESS) avec accord |
| Pas de GPU, pas d'Ollama | pas de LLM local | API gratuite Gemini (Groq en secours) ; Ollama plus tard |
| Quotas API gratuits | évaluation partielle | cache, échantillons bornés déclarés |
| Benchmarks EN vs corpus FR | validité externe | gold FR manuel, LLM multilingue |
| Définition floue de « toxique » pour un rapport RSE | évaluation ambiguë | grille D1–D5 explicite, à valider avec le professeur |
