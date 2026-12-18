# PROGRESS — ETICS

| Phase | Statut | Date | Notes |
|---|---|---|---|
| 0 Analyse & planification | ✅ | 2026-12-15 | validé avec modifications (Gemini, embeddings multilingues, 3 axes, indéterminé, OCR, appels groupés) |
| 1 Socle | ✅ | 2026-12-15 | appel réel Gemini (gemini-2.5-flash) en JSON réussi |
| 2 Ingestion & filtres | ✅ | 2026-12-15 | OCR fra+eng, embeddings multilingues vérifiés |
| 3 Agent extraction + toxicité | ✅ | 2026-12-15 | testé sur documents publics réels |
| 4 Interface Streamlit (jalon MVP) | ✅ | 2026-12-15 | **MVP de bout en bout** |
| 5 Évaluation | ✅ | 2026-12-15 | M0–M7 sur unfair_tos, Civil Comments, CUAD ; calibration ; analyse des erreurs |
| 6 Qualité & docs | ✅ | 2026-12-15 | 62 tests ; README, installation, guide utilisateur, évaluation, limites |

## Phase 1 — livré
- `etics/llm.py` (Gemini → Groq en secours, cache disque, JSON), `etics/schema.py`, `etics/toxicity.py` (règle de verdict), `etics/db.py` (SQLite, colonnes validées), `etics/config.py`
- `.env.example`, `config.yaml`, `requirements.txt`, `.gitignore`, dépôt git local (sans commit)
- Tests : `python -m pytest -q` → **10 passed** (2026-12-15). Le LLM est simulé par un mock uniquement dans `tests/`.

## Phases 2 à 4 — livré
- `ingest.py` (PDF, DOCX avec images OCR, TXT, CSV/XLSX, images ; OCR Tesseract `fra+eng` pour les pages sans texte), `filters.py`, `index.py`, `evidence.py`, `extract.py`, `toxicity.py`, `chat.py`, `pipeline.py`, `app.py`.
- Tests : `python -m pytest -q` → **25 passed** (LLM simulé uniquement dans `tests/`). Interface vérifiée avec `streamlit.testing.AppTest` (aucune exception) et serveur réel (`/_stcore/health` = ok).
- Embeddings : `paraphrase-multilingual-MiniLM-L12-v2` disponible dans fastembed 0.10 (384 dim., 241 Mo téléchargés). Contrôle : similarité FR↔EN d'une phrase traduite = 0,376 contre ≈ 0 pour une phrase sans rapport.

## Exécution réelle sur documents publics (2026-12-15, gemini-2.5-flash)
Observations qualitatives sur 6 documents, **ce n'est pas une évaluation** (pas de vérité terrain, pas de métrique).
| Document (source publique) | Type détecté | Verdict global | Remarques vérifiées manuellement |
|---|---|---|---|
| `cga_laposte_mobile.pdf` (CGA La Poste Mobile, 8 p.) | contrat | toxique | clauses abus juridique citées (plafond de responsabilité à 3 mois d'abonnement, délai de contestation de facture, modification de tarifs) ; SIREN 525 254 736 extrait p.8 |
| `rse_engie_solutions_2024.pdf` (19 p.) | rapport | non toxique | 9 champs prouvés (SIREN, effectif, scopes…) ; CA rejeté (citation introuvable) |
| `bilan_carbone_geofit_2024.pdf` (8 p.) | rapport | non toxique | total 6 826 tCO2e prouvé p.1 ; scopes 1-3 rejetés (citations reformulées par le LLM) |
| `civil_comments_toxiques.txt` (13 commentaires réels, toxicity ≥ 0,5) | message | toxique | 5 constats « langage_toxique » cités |
| `civil_comments_non_toxiques.txt` (13 commentaires réels, toxicity < 0,1) | message | non toxique | 0 constat |
| `scan_cga_laposte_p3-3.png` (page 3 des CGA rendue en image) | contrat | toxique | OCR seul ; 5 clauses citées et vérifiées dans le texte OCR |
Chatbot : question sur les limitations de responsabilité → réponse avec sources [S1] pointant les CGA La Poste.

### Défauts trouvés et corrigés pendant les tests réels
- Gemini : erreurs 503 transitoires → nouvelles tentatives avec attente (`LLM_ROUNDS`, `LLM_BACKOFF`) ; JSON invalide → un nouvel essai, réponse invalide jamais mise en cache.
- Capital social pris pour le chiffre d'affaires, et « PME » déduit de ce montant → contrôle par mots-clés de la citation selon le champ (`FIELD_KEYWORDS`) + règle dans le prompt.
- Objectif de réduction pris pour une année de neutralité carbone → mot-clé « neutralité » exigé.
- Lisibilité : seuil de 70 trop haut (tous les passages étaient signalés) → recalé sur 50 (« difficile » sur l'échelle de Flesch/Kandel-Moles).

### Limites connues
- Le LLM reformule parfois les citations : des valeurs vraies sont alors rejetées (on préfère la précision au rappel).
- Le type de document est déduit par mots-clés ; la langue par comptage de mots-outils.
- Le DOCX n'a pas de pages : il est découpé en pseudo-pages de 3 000 caractères.
- Au-delà de 60 000 caractères, l'extraction ne reçoit que les passages les plus pertinents (part indiquée dans les avertissements). La toxicité, elle, analyse toujours tout le texte.
- Quotas du palier gratuit Gemini : 6,5 s minimum entre deux appels, cache disque.

## Environnement (constaté le 2026-12-15)
- CPU 8 cœurs, RAM 15 Go, pas de GPU NVIDIA ; Python 3.13.7 ; `uv` disponible.
- Disque : 1,2 Go → **4,3 Go libres** après nettoyage autorisé (cache de build Docker, uv, pip, npm) ; environ 3 Go libres après installation complète (venv 826 Mo + modèle 241 Mo).
- Tesseract 5 installé avec `fra`, `eng`, `osd` → l'OCR n'exige aucune installation système.
- `~/.venv` est en **Python 3.11** (pymupdf, openai, pydantic, google-genai…) : non réutilisé, venv dédié 3.13.
- Compatibilité Python 3.13 : `uv pip install --dry-run -r requirements.txt` → les 78 paquets se résolvent (fastembed 0.10, onnxruntime 1.32, numpy 2.5, pymupdf 2.2), **sans PyTorch**.
- Installé dans `.venv` : openai, pydantic, python-dotenv, pyyaml, pytest. Restant (environ 600 Mo, estimation) : pymupdf, python-docx, openpyxl, pandas, pytesseract, pillow, fastembed, numpy, scikit-learn, streamlit, plus le modèle d'embeddings (environ 220 Mo, estimation).

## Nettoyage — fait le 2026-12-15 pour les caches de build Docker, uv, pip et npm uniquement (accord de l'utilisateur) ; le reste n'a pas été touché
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
- 2026-12-15 : phases 2 à 4 livrées, MVP de bout en bout ; commits après chaque phase.
- 2026-12-15 : clé Gemini ajoutée dans `.env` (ignoré par git, droits 600) ; appel réel JSON validé. Groq non configuré (pas de secours actif).

## Refonte UI/UX (2026-12-15)
- Navigation latérale multipage (`st.navigation`) : Accueil, Analyse documentaire, Toxicité, Données structurées, Matrice Doc × Q, Assistant RAG, Dashboard, Benchmark, Paramètres. Code UI dans `etics/ui/` (`core.py` + `pages/`), `etics/app.py` réduit au routage.
- Identité (révisée à la demande de l'utilisateur) : thème unique clair et sobre, fond blanc, un seul accent bleu marine (#1f3a5f), pas de mode sombre, pas de dégradés ni de couleurs vives ; logo SVG ETICS monochrome ; graphiques Plotly en gris/marine.
- Toxicité : score /100 = 100 × gravité max. des constats prouvés sur axes bloquants (`toxicity.score_100`), niveau de gravité, jauge, radar par dimension (`dimension_scores`), onglets par axe, abus établi vs risque, passage source surligné, revue humaine.
- Données : champs applicables selon le type (`extract.FIELDS_BY_TYPE`, contrats = identité seulement, messages = aucun) ; statuts Prouvée / Saisie / Manquante / Rejetée / Non applicable ; recherche, filtres, export CSV/JSON, complétude.
- Assistant : conversations persistées (tables `conversation`, `message`), suggestions, sources avec pages.
- Benchmark : lu uniquement depuis `results/*.json` ; modèles à couverture < 100 % exclus ; Accuracy calculée depuis la matrice de confusion enregistrée si absente ; ROC uniquement si présente dans le fichier (ajoutée à `eval.common.binary_metrics` pour les prochains runs). Tâches non encore évaluées masquées.
- Paramètres : moteur, statut de clé (jamais affichée), consommation mesurée depuis le cache, infos techniques.
- Tests : 41 passed ; les 9 pages rendues sans exception (AppTest) et vérifiées visuellement dans Chrome (thème sombre).
- Limite : les documents déjà traités gardent leurs champs extraits avant `FIELDS_BY_TYPE` (affichés « Non applicable » si hors type) ; retraiter pour une extraction ciblée.

## Finalisation avancée (2026-12-15)
- **Évaluation** : benchmarks M0–M7 terminés (résultats commités dans `results/`). `eval/calibration.py` applique le moteur réel à
  unfair_tos (300 validation → 300 test, 24 appels réels) : seuil 0,5 conservé (seuil de validation 0,8 : Δ F1 test −0,064,
  IC95 [−0,175 ; 0,025]) ; ECE 0,112 → 0,030 après régression isotone. `eval/errors.py` → `docs/ANALYSE_ERREURS.md`.
  Justification des modèles : `docs/EVALUATION.md` §4.
- **Moteur** : `validate.py` (SIREN/Luhn, TVA FR, années, signes ; cohérence scopes/total, CA, taille/effectif, objectif
  carbone), `security.py` (délimitation, consigne, repérage FR/EN des injections), toxicité explicite/implicite et
  analyse en contexte (prompt), contradictions internes à double citation, table `issue`, documents incomplets.
  Vérifié sur Gemini : La Poste retraitée (12 constats « explicites », 0 « établi » — variabilité notée dans LIMITES) ;
  contrat piégé réel : injection ignorée, verdict toxique, 3 clauses prouvées.
- **Fonctionnalités** : lecteur PDF surligné selon la gravité (`viewer.py`), rapport d'audit PDF (`report.py`), reformulation
  (`rewrite.py`), annotations humaines signées et séparées (`annotations.py` ; `set_review` délègue ; retraitement
  refusé si annotations), comparaison (`compare.py`), pages Comparaison et Annotations, onglet Calibration.
- **Robustesse** : `tests/test_robustness.py` (≈ 700 000 caractères, PDF scanné + page blanche, contradictions,
  ES/DE/EN, injection, imports multiples, panne API, échappement HTML, clé jamais affichée). Langues FR/EN/ES/DE/IT ;
  lisibilité limitée à FR/EN.
- **Docs** : README, ARCHITECTURE (modules, modèle de données), `docs/INSTALLATION.md`, `docs/GUIDE_UTILISATEUR.md`,
  `docs/EVALUATION.md`, `docs/LIMITES.md`, ROADMAP.
- Reste : gold humain français (outil et guide prêts, annotation à réaliser) ; RAG d'exemples annotés (type M7) dans le moteur.

## Structure « portail universitaire » (2026-12-18)
- Remplace la charte orange : sidebar supprimée, en-tête blanc fixe (nom ETICS + sous-titre du projet), barre de
  navigation horizontale bleu sobre `#24527a` (`st.navigation(position="top")`, natif Streamlit 1.68, aucune
  dépendance) : Accueil · Assistant RAG · Documents ▾ · Résultats ▾ · Évaluation ▾. `url_path` inchangés.
- Fond blanc, Arial/system-ui, bordures fines, angles 2 px, ni ombres, ni dégradés, ni animations ; pleine largeur.
- Accueil : cartes KPI et accès rapides supprimés ; statistiques en liste ; tableau classique des 15 derniers documents.
- Champ « Annotateur » sur la page Annotations humaines ; le nom est conservé dans une clé de session hors widget
  (`core.annotator_input`) pour rester disponible sur les autres pages (vérifié dans le navigateur).
- Verdicts colorés : rouge (toxique), vert (non toxique), gris (indéterminé) dans les badges, tableaux et graphiques.
- Accueil : bouton « Importer un document » ; titre ETICS agrandi ; espace sous la navbar réduit.
- Logique métier inchangée (seules les couleurs du rapport PDF changent). Tests : 62 passed ; 11 pages rendues sans
  exception (AppTest + navigateur, copie de la base) ; menu déroulant Évaluation › Paramètres vérifié par clic.

## Déploiement Streamlit Community Cloud (2026-12-18)
- `packages.txt` (Tesseract fra/eng installé par apt) ; `streamlit>=1.50` exigé (navbar horizontale).
- Déployé le 2026-12-18 : https://etics-master2.streamlit.app (dépôt `anass-gb/etics`, branche `master`,
  `etics/app.py`, Python 3.13, secret `GEMINI_API_KEY`). Vérifié : accueil, navbar, page Paramètres (clé configurée,
  Streamlit 1.68, OCR eng+fra, modèle d'embeddings chargé). Analyse réelle d'un document non testée en ligne.
  Base SQLite vide, commune à tous et non persistante ; chaque `git push` sur master redéploie l'application.

## Phase A — Data Science et visualisation (2026-12-18)
- `etics/analytics.py` : vecteur document = moyenne normalisée des embeddings de ses passages (déjà en base) ;
  K-Means (k = 2..min(8, n−1), `n_init=10`, seed 42), k choisi par silhouette cosinus ; PCA 2D ; graphe
  organisations – documents – catégories de constats (complexité exclue).
- Page Évaluation › Clustering et graphe (`ui/pages/explore.py`) : projection PCA interactive (couleur = cluster,
  symbole = verdict), courbe silhouette(k), tableau des clusters ; graphe en trois colonnes (sans dépendance).
  Résultats calculés à l'affichage sur la base courante : descriptifs, ce n'est pas une évaluation.
- Dashboard : boîtes à moustaches (score par type), nuage complétude × score (taille = pages), courbe cumulée des
  analyses par verdict, courbe des émissions prouvées par année (échelle log).
- Tests : `tests/test_analytics.py` (clusters séparés retrouvés, graphe depuis la base).

## Phase B — Optimisation scientifique (2026-12-18, partielle, arrêtée à la demande de l'utilisateur)
- Fait : `etics/examples.py` (exemples annotés les plus proches, split train unfair_tos) ; `toxicity.detect(...,
  examples=)` ; option `toxicity.rag_examples` (défaut `false`) branchée dans `pipeline.process`.
- Évaluation pré-enregistrée `eval/m7_engine.py` → `results/m7_engine.json` (gemini-2.5-flash) : validation F1 0,474 →
  0,541 (Δ +0,066, IC95 [−0,069 ; +0,200]) ; test 0,484 → 0,545 (Δ +0,062, IC95 [−0,033 ; +0,170]). Règle non
  remplie ⇒ M7 non activé par défaut. Détails : `docs/EVALUATION.md` §7.
- Non terminé : second LLM (gemini-3.1-flash-lite interrompu, aucun résultat écrit ; 2.5-flash-lite 404 ; gemma 503 ;
  pas de clé Groq) ; recherche hybride RRF ; stabilité sans cache. Phases C (RSE) et D (corpus FR) non commencées.
- Tests : `tests/test_examples.py`.
