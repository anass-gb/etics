# Guide d'installation

## Prérequis
- Linux ou macOS, Python 3.13, [uv](https://docs.astral.sh/uv/).
- Tesseract OCR avec les langues française et anglaise :
  `sudo apt install tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng`
- Environ 1,3 Go d'espace disque (environnement virtuel environ 1 Go et modèle d'embeddings 241 Mo) ; les données
  d'évaluation ajoutent environ 135 Mo.
- Une clé API Gemini gratuite (https://aistudio.google.com). Une clé Groq est optionnelle et sert de secours.

## Installation
```bash
git clone https://github.com/anass-gb/etics.git && cd etics
uv venv -p python3.13 .venv
uv pip install -p .venv/bin/python -r requirements.txt
cp .env.example .env          # puis renseigner GEMINI_API_KEY (et GROQ_API_KEY si disponible)
```
Le modèle d'embeddings multilingue est téléchargé au premier lancement dans `data/models/`.

## Vérification
```bash
.venv/bin/python -m pytest -q            # tous les tests (LLM simulé, sans clé ni réseau)
.venv/bin/streamlit run etics/app.py     # http://localhost:8501
```
Dans l'application, la page **Paramètres** affiche l'état de la clé (« configurée » ou « absente ») et propose
un test de connexion (1 appel).

## Variables d'environnement (`.env`)
| Variable | Rôle | Défaut |
|---|---|---|
| `GEMINI_API_KEY` / `GROQ_API_KEY` | clés des fournisseurs | — |
| `LLM_PROVIDER` / `LLM_FALLBACK` | fournisseur principal / de secours | `gemini` / `groq` |
| `GEMINI_MODEL` / `GROQ_MODEL` | modèles | `gemini-2.5-flash` / `llama-3.3-70b-versatile` |
| `LLM_MIN_INTERVAL` | délai minimal entre deux appels (quota gratuit) | `6.5` s |
| `LLM_ROUNDS`, `LLM_BACKOFF` | tentatives en cas d'erreur transitoire, attente | `3`, `30` s |
| `ETICS_DB_PATH` | base SQLite alternative | `data/etics.db` |

## Traitement en ligne de commande
```bash
.venv/bin/python -m etics.pipeline [--force] fichier1.pdf fichier2.docx
```
`--force` retraite un document déjà présent. Ce retraitement est refusé si le document porte des annotations
humaines, pour éviter de les perdre.
