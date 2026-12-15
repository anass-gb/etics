# PROGRESS — ETICS

| Phase | Statut | Date | Notes |
|---|---|---|---|
| 0 Analyse & planification | ✅ | 2026-12-15 | validé avec modifications (Gemini, embeddings multilingues, 3 axes, indéterminé, OCR, appels groupés) |
| 1 Socle | ✅ | 2026-12-15 | appel réel Gemini (gemini-2.5-flash) en JSON réussi |
| 2 Ingestion & filtres | ⏳ | | bloqué par le disque (pymupdf, fastembed…) |
| 3 Agent extraction + toxicité | ⏳ | | `toxicity.aggregate` déjà fait |
| 4 Interface Streamlit (jalon MVP) | ⏳ | | |
| 5 Évaluation | ⏳ | | **aucun résultat mesuré à ce jour** |
| 6 Qualité & docs | ⏳ | | |

## Phase 1 — livré
- `etics/llm.py` (Gemini → Groq en secours, cache disque, JSON), `etics/schema.py`, `etics/toxicity.py` (règle de verdict), `etics/db.py` (SQLite, colonnes validées), `etics/config.py`
- `.env.example`, `config.yaml`, `requirements.txt`, `.gitignore`, dépôt git local (sans commit)
- Tests : `python -m pytest -q` → **10 passed** (2026-12-15). Le LLM est simulé par un mock uniquement dans `tests/`.

## Environnement (constaté le 2026-12-15)
- CPU 8 cœurs, RAM 15 Go, pas de GPU NVIDIA ; Python 3.13.7 ; `uv` disponible.
- Disque : **1,5 Go libre** après installation du venv (44 Mo).
- Tesseract 5 installé avec `fra`, `eng`, `osd` → l'OCR n'exige aucune installation système.
- `~/.venv` est en **Python 3.11** (pymupdf, openai, pydantic, google-genai…) : non réutilisé, venv dédié 3.13.
- Compatibilité Python 3.13 : `uv pip install --dry-run -r requirements.txt` → les 78 paquets se résolvent (fastembed 0.10, onnxruntime 1.32, numpy 2.5, pymupdf 2.2), **sans PyTorch**.
- Installé dans `.venv` : openai, pydantic, python-dotenv, pyyaml, pytest. Restant (environ 600 Mo, estimation) : pymupdf, python-docx, openpyxl, pandas, pytesseract, pillow, fastembed, numpy, scikit-learn, streamlit, plus le modèle d'embeddings (environ 220 Mo, estimation).

## Nettoyage possible — RIEN supprimé, accord requis
| Élément | Taille | Risque | Commande |
|---|---|---|---|
| Cache de build Docker (aucun utilisé) | 4,6 Go | nul (cache) | `docker builder prune` |
| Journaux systemd | 3,6 Go | nul | `sudo journalctl --vacuum-size=200M` |
| Cache uv | 431 Mo | nul (retéléchargeable) ; le venv ETICS y est lié par des liens physiques, il reste intact | `uv cache prune` |
| Cache Chrome / Edge | 400 Mo | nul (déconnexions possibles) | via le navigateur |
| Cache pip | 169 Mo | nul | `pip cache purge` |
| Cache apt | 114 Mo | nul | `sudo apt clean` |
| Cache npm | 659 Mo | faible | `npm cache clean --force` |
| Corbeille | 131 Mo | **données perso** | à vérifier par l'utilisateur |
| Images Docker non utilisées (`instagram-*`, `docker-backend`, `postgres:16`) | ≈ 4,6 Go récupérables | **projets** | à décider par l'utilisateur |
| Volumes Docker non utilisés | 1,4 Go | **données** | à décider par l'utilisateur |
| `~/.m2` (Maven) | 1,6 Go | faible (retéléchargeable) | à décider par l'utilisateur |
Conteneurs actifs à ne pas toucher : `offerscore_postgres`, `offerscore_qdrant`.

## Décisions
- LLM : Gemini principal, Groq en secours, via un seul client OpenAI-compatible.
- Embeddings multilingues (fastembed/ONNX) ; SQLite ; 3 axes de toxicité ; verdict `indetermine` si les preuves sont insuffisantes.

## Journal
- 2026-12-15 : cadrage (phase 0) ; validation avec modifications ; inventaire disque et dépendances ; phase 1 codée et testée.
- 2026-12-15 : clé Gemini ajoutée dans `.env` (ignoré par git, droits 600) ; appel réel JSON validé. Groq non configuré (pas de secours actif).
