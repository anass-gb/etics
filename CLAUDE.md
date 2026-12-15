# CLAUDE.md — Projet ETICS (M2, toxicité des documents)

Lire d'abord : `REQUIREMENTS.md` (exigences), `ARCHITECTURE.md` (conception), `ROADMAP.md` (phases), `PROGRESS.md` (état). Mettre à jour `PROGRESS.md` à la fin de chaque tâche.

## Règles absolues
- **Aucune donnée, métrique ou résultat inventé.** Tout chiffre cité provient d'un fichier `results/` produit par un script du dépôt. Sinon écrire « non mesuré ».
- **Aucune dépense** : uniquement outils gratuits/open source et paliers gratuits. Demander l'accord avant toute API payante.
- Valeur extraite sans preuve (page + extrait) ⇒ `null`, jamais devinée.
- Ne jamais committer `.env`, clés API, documents privés ni `data/raw/` volumineux.
- Disque très limité (~1,5 Go libre) : pas de PyTorch / modèles lourds sans accord. Ne rien supprimer hors du projet sans accord.
- Mocks LLM **uniquement dans `tests/`** ; le code applicatif échoue explicitement sans clé (`LLMError`).
- Toxicité : 3 axes distincts (`toxicite_ethique`, `abus_juridique`, `complexite`) ; preuves insuffisantes ⇒ `indetermine`.
- Regrouper les extractions LLM (un JSON multi-champs par appel) pour économiser les quotas.

## Conventions
- Python 3.13, venv `.venv` à la racine créé avec `uv` (`uv pip install -p .venv/bin/python …`), dépendances dans `requirements.txt`. LLM : Gemini principal, Groq secours (`.env`, voir `.env.example`).
- Code dans `etics/`, tests dans `tests/` (pytest), évaluations dans `eval/`, prompts versionnés dans `prompts/`, configuration dans `config.yaml`.
- Un module = une responsabilité (voir ARCHITECTURE §3). Pas d'abstraction non demandée.
- Validation Pydantic à toutes les frontières (sortie LLM, entrée utilisateur).
- Tous les appels LLM passent par `etics/llm.py` (cache + retry + JSON strict).
- Docstrings courtes ; commentaires uniquement pour le « pourquoi ».
- Documentation et UI en français ; identifiants de code en anglais.
- Expériences : seed fixé, taille d'échantillon et version du modèle enregistrées dans le fichier résultat.

## Commandes
```
source .venv/bin/activate
python -m pytest -q
streamlit run etics/app.py
python -m eval.unfair_tos --n 300 --seed 42
```

## Économie de tokens
Lire seulement les fichiers nécessaires ; ne pas relire le PDF du professeur (résumé dans REQUIREMENTS.md).
