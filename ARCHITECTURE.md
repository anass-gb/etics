# ARCHITECTURE — ETICS

## 1. Vue d'ensemble (fidèle au schéma p.2)
```
upload/dossier ─► [1 Ingestion] ─► [2 Filtres] ─► [3 Chunk+Index] ─► [4 Agent d'extraction] ─► [6 BD SQLite]
 PDF DOCX TXT       parse+OCR      nettoyage,       embeddings          LLM JSON + validation         │
 XLSX CSV IMG                      langue, type     (RAG store)         + questions manquantes        ▼
                                                        │          [5 Analyse toxicité] ─────► verdict + preuves
                                                        └──────► [7 Chatbot RAG]      [8 Dashboard BI + matrice Doc×Q]
```

## 2. Choix techniques (gratuits / open source)
| Brique | Choix MVP | Pourquoi | Évolution |
|---|---|---|---|
| Langage | Python 3.13, venv projet | déjà installé | — |
| Parsing | PyMuPDF (PDF), python-docx, openpyxl/pandas, texte brut | léger, sans torch | Docling / Unstructured |
| OCR (images, PDF scannés) | Tesseract 5 (`fra`+`eng` **déjà installés**) via `pytesseract` — **obligatoire avant la version finale** | gratuit, local | — |
| LLM | Client **OpenAI-compatible** unique (`openai`) ; **Gemini API (principal)**, **Groq (secours automatique)**, paliers gratuits ; config `.env` | aucun GPU, disque limité | Ollama local si disque libéré |
| Embeddings | **multilingues par défaut** : `fastembed` (ONNX) + `paraphrase-multilingual-MiniLM-L12-v2` (disponibilité dans fastembed à vérifier à l'installation) | FR/EN, pas de PyTorch | `multilingual-e5` / Qdrant |
| Index vectoriel | numpy cosinus sur embeddings stockés dans SQLite | suffisant < ~50k passages | Qdrant |
| Agent | Orchestrateur maison en étapes explicites (outils Python) | traçable, testable, sans dépendance lourde | LangGraph |
| Sortie structurée | Pydantic v2 (schéma = p.5) + JSON mode du LLM | validation à la frontière | — |
| BD | SQLite (stdlib `sqlite3`) | zéro installation | PostgreSQL (image présente) |
| Baseline ML | scikit-learn TF-IDF + LogisticRegression | référence reproductible | fine-tuning CamemBERT/LegalBERT (GPU) |
| UI | Streamlit (upload, chat, dashboard, matrice) | un seul process | FastAPI + front |
| Tests | pytest | — | CI GitHub Actions |

## 3. Modules (`etics/`)
| Module | Rôle | Entrée → Sortie |
|---|---|---|
| `ingest.py` | détection format, extraction texte **par page** | fichier → `Document{id, name, type, pages[]}` |
| `filters.py` | Filtre1 nettoyage (en-têtes, espaces), Filtre2 langue, Filtre3 type de document (contrat / rapport / message) | texte → texte + métadonnées |
| `index.py` | découpage (1 200 caractères, chevauchement 200, couverture totale), embeddings multilingues, recherche top-k (table `chunk` SQLite) | Document → passages ; requête → passages+page |
| `evidence.py` | vérification des citations (normalisation, ellipses) et des nombres | citation, texte → bool |
| `llm.py` | appel LLM unique, retry, JSON strict, cache disque (économie quota) | prompt → texte/JSON |
| `schema.py` | modèles Pydantic : `Organization`, `Report`, `Clause`, `ToxicityResult` | — |
| `extract.py` (agent) | **un seul appel LLM par document/lot de chunks** regroupant tous les champs (JSON) → validation → **valeur trouvée dans le texte ?** sinon `null` + question listée | Document → `Organization` + `missing_questions[]` |
| `toxicity.py` | voir §4 | Document → `ToxicityResult` |
| `questions.yaml` | questions Q1..Qj → matrice Doc × Q (schéma p.2), traitées **dans le même appel** que l'extraction | — |
| `pipeline.py` | orchestration (agent), retraitement `--force`, réponses manuelles aux questions de l'agent | fichier → BD |
| `db.py` | schéma SQL, insert/upsert, export CSV/JSON | objets → tables |
| `chat.py` | RAG conversationnel avec citations [doc, page] | question → réponse sourcée |
| `app.py` | Streamlit : Upload · Documents · Matrice · Toxicité · Chat · Dashboard | — |
| `eval/` | scripts d'évaluation reproductibles (seed, split, taille d'échantillon loggés) | → `results/*.json` |

## 4. Analyse de toxicité (multi-dimensionnelle, contextuelle — R7, R8)
Trois **axes distincts**, chacun avec son score et son verdict (`etics/toxicity.py`, implémenté) :
- `toxicite_ethique` (D1, D4, D5) — **bloquant** ;
- `abus_juridique` (D2) — **bloquant** ;
- `complexite` (D3) — **indicateur seul** : un texte complexe n'est pas toxique à lui seul.

Règle de décision : un constat sans citation est écarté ; axe `toxique` si un constat cité ≥ seuil ; sinon `indetermine` si la couverture d'analyse < `min_coverage`, sinon `non_toxique`. Verdict global : `toxique` si un axe bloquant est toxique, `indetermine` si un axe bloquant est indéterminé, sinon `non_toxique`. Le type de document (Filtre3) sélectionne les dimensions pertinentes.

| Dimension | Méthode | Sortie |
|---|---|---|
| D1 Langagière (insulte, menace, harcèlement) | LLM zero/few-shot ; baseline TF-IDF+LR entraînée sur Jigsaw/Civil Comments | score 0–1 + extraits |
| D2 Clauses abusives | classification clause par clause : 8 catégories CLAUDETTE (limitation de responsabilité, modification unilatérale, résiliation unilatérale, suppression de contenu, loi applicable, juridiction, arbitrage, acceptation par usage) + listes noire/grise FR (art. R212-1/R212-2 C. conso.) | clauses marquées + catégorie |
| D3 Transparence | métriques déterministes : longueur, lisibilité (Flesch FR Kandel-Moles), densité de renvois/jargon | score |
| D4 Données personnelles | détection de clauses de collecte/partage/transfert + LLM | clauses |
| D5 Discrimination / vulnérabilité | LLM avec grille explicite | clauses |

Seuils dans `config.yaml`, à fixer sur un jeu de validation, **jamais sur le test**. Chaque verdict porte ses preuves (citation, page, catégorie).

## 5. Modèle de données (SQLite, implémenté dans `etics/db.py`)
```
organization(id PK, company_name, siren, vat_number, country, region, industry_sector, company_size, number_of_employees)
document(id PK, organization_id FK, file_name, file_type, doc_type, language, report_title, report_year, report_source, extraction_date, n_pages)
report(document_id PK/FK, report_title, report_year, report_source, extraction_date, turnover, net_income, ebitda,
       total_emissions_tco2e, scope_1..3_emissions, carbon_neutrality_target_year, has_sustainability_policy,
       esg_goals, climate_risk_management, certifications)
field_provenance(document_id FK, field, value, page, quote)
finding(id PK, document_id FK, axis, category, score, page, quote, rationale)
toxicity(document_id FK, axis, score, verdict, model)                     -- une ligne par axe
question_answer(document_id FK, question_id, answer, page)                -- matrice Doc × Q
missing_info(document_id FK, field, question)                              -- questions de l'agent (R3)
```

## 6. Principes transverses
- **Anti-hallucination** : toute valeur extraite doit avoir une preuve textuelle (page + extrait) ; sinon `NULL`.
- **Reproductibilité** : seed fixé, prompts versionnés dans `prompts/`, cache LLM, résultats bruts sauvegardés.
- **Économie de quota/tokens** : extractions **regroupées** (un JSON multi-champs par appel), cache disque, échantillons d'évaluation bornés.
- **Coût** : 0 €. Toute API payante exige l'accord explicite de l'utilisateur.
- **Vie privée** : documents traités localement ; seul le texte des passages part vers l'API LLM — prévenir l'utilisateur, proposer Ollama pour les documents sensibles.

## 7. Datasets publics d'évaluation
| Tâche | Dataset | Accès | Usage |
|---|---|---|---|
| Clauses abusives (D2) | **LexGLUE `unfair_tos`** (CLAUDETTE, ~9 400 phrases de CGU, 8 catégories) | HF `coastalcph/lex_glue`, config `unfair_tos` | métrique principale toxicité contractuelle |
| Extraction de clauses contractuelles | **CUAD** (510 contrats, 41 types de clauses) | HF `theatticusproject/cuad-qa` | évaluation RAG / extraction |
| Toxicité langagière (D1) | **Jigsaw / Civil Comments** | HF `google/civil_comments` | métrique D1 |
| Toxicité implicite (option) | ToxiGen | HF `toxigen/toxigen-data` (accès conditionné) | robustesse |
| Extraction RSE (schéma p.5) | pas de gold public adapté → **jeu gold annoté manuellement** (10–20 rapports RSE publics FR, annotation documentée) | rapports publics d'entreprises | précision par champ |
| Contrats FR | **jeu manuel** de contrats/CGU FR publics annotés selon la grille D2 | sites publics (CGU banque, télécom, énergie) | test hors-domaine FR |

Noms/identifiants HF à vérifier au téléchargement (phase 4) ; aucun résultat n'est annoncé avant exécution.

## 8. Méthodologie et métriques
- **D2 (unfair_tos)** : split officiel ; comparer (a) TF-IDF+LR, (b) LLM zero-shot, (c) LLM few-shot (exemples tirés du train). Métriques : précision, rappel, **F1 macro et micro**, F1 par catégorie, matrice de confusion. Échantillon test borné si quota limité (taille déclarée) + **IC à 95 % par bootstrap**.
- **D1 (civil_comments)** : F1, ROC-AUC (baseline), seuil fixé sur validation.
- **Extraction (gold manuel)** : exactitude par champ (numérique : tolérance relative déclarée), complétude, **taux d'hallucination** (valeur sans preuve dans le texte), validité de `page_reference`.
- **RAG/chatbot** : Recall@k et MRR des passages sur questions annotées (CUAD ou gold) ; fidélité des citations (vérifiée par échantillonnage manuel).
- **Système** : latence par document, appels LLM par document, coût (0 €).
- **Analyse d'erreurs** qualitative + limites (biais EN→FR, taille du gold, dépendance au LLM).
