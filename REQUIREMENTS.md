# REQUIREMENTS — Projet ETICS (M2 EID2, USPN, 2026-2027, M. F. Boufarès)

Source : `2026-09-17-D-Projet_LLM_ETICS (2).pdf` (5 pages ; la page 3 est vide).
Titre : **« ETICS — Des données NON structurées vers les données structurées. Les LLM au service de la toxicité dans les contrats ou les documents. »**

## 1. Objectif central (cité du PDF, surligné par le professeur)
> Construire un système d'analyse automatisée de documents (rapports PDF, DOC, XL) centré sur les données des organisations (entreprises, hôpitaux, banques, assurances) pour **construire d'une part un dataset (BD) structuré** sur ces dernières, et **d'autre part dire si le document est considéré toxique**.

## 2. Schéma de la page 2 (pipeline attendu)
```
Données NON structurées      Boîte noire        Données textuelles        Base de données        Exploitation
(PDF, DOC, TXT, IMAGES,  ──► (LLM, Agent,  ──►  Filtre1..3            ──► (tables, relations) ──► Analyses, visualisations,
 CSV/Excel)                   Chatbot, RAG)      matrice Doc × Q1..Qj       "Données structurées"   IA/BI (clustering, graphes)
        └── Data Engineering ──┘                        └──► « Bon ou Mauvais / Toxique ou Non »   └── Data Science ──┘
```
Éléments à reproduire : (a) ingestion multi-format, y compris **images** (→ OCR) ; (b) **filtres** sur le texte ; (c) **matrice Documents × Questions** (Doc1..Docn × Q1..Qj) ; (d) **BD relationnelle** ; (e) **verdict toxique / non toxique** par document ; (f) **exploitation** : graphiques (barres, histogramme, nuage de points, lignes, boîtes à moustaches, camembert) et analyse IA (clustering/graphe).

## 3. Exigences obligatoires
| ID | Exigence | Source |
|----|----------|--------|
| R1 | Ingestion de documents non structurés : PDF, DOC/DOCX, TXT, XLS/XLSX/CSV, images | p.2 schéma, p.2 objectif |
| R2 | Extraction d'informations par **LLM** vers un format structuré (CSV/JSON/BD) | p.4 |
| R3 | **Agent** enchaînant : lecture auto de chaque fichier → identification des infos → **questions si données manquantes** → ajout au format structuré | p.4 |
| R4 | **RAG** : indexation de tous les documents, recherche de passages pertinents, génération de réponse/donnée | p.4 |
| R5 | **Chatbot** pour interroger les documents en conversation | p.4 |
| R6 | **BD structurée** (relationnelle ou CSV/JSON) des organisations, schéma type p.5 | p.2, p.5 |
| R7 | **Classification toxique / non toxique** de chaque document (« bon ou mauvais ») | p.2 |
| R8 | Prise en compte du **contexte et de la nature** du document (contrat ≠ commentaire) | p.1 |
| R9 | Exploitation : analyses et visualisations (BI) des données structurées | p.2 schéma |

## 4. Dimensions de « toxicité » à couvrir (p.1–2)
1. **Toxicité langagière** : contenus toxiques, violents, harcèlement (commentaires, messages, lettres).
2. **Toxicité contractuelle / éthique** (contrats de la vie quotidienne : banque, assurance, bailleur, employeur, énergie, télécom) :
   - déséquilibre entre les parties / consentement imposé ;
   - manque de **transparence** (clauses longues, techniques, incompréhensibles) ;
   - **clauses abusives** (protection du consommateur) ;
   - **personnes vulnérables** ;
   - usage des **données personnelles** ;
   - **discrimination** (assurance, crédit).
3. Distinction **légal vs éthique** : un contrat légal peut être éthiquement critiquable.
Finalité long terme : **prévenir, détecter, limiter** les contenus toxiques.

## 5. Schéma de données de référence (p.5, exemple reporting climat/RSE)
- Identification : `company_name`, `siret/siren/vat_number`, `country/region`, `industry_sector` (NAF/APE, NACE, GICS), `company_size` (PME/ETI/GE), `number_of_employees`
- Financier (facultatif) : `turnover`, `net_income`, `ebitda`
- Environnement : `total_emissions_tCO2e`, `scope_1/2/3_emissions`, `carbon_neutrality_target_year`
- RSE : `has_sustainability_policy` (bool), `esg_goals` (texte/JSON), `climate_risk_management`, `certifications`
- Traçabilité : `report_title`, `report_year`, `report_source`, `extraction_date`, `page_reference`

## 6. Fonctionnalités complémentaires (non exigées, valorisantes)
- Explicabilité : citation de la clause + page justifiant chaque verdict.
- Score de toxicité multi-dimensionnel (et pas seulement binaire).
- Indicateurs de qualité des données (complétude, validité, cohérence des champs extraits).
- Recommandation de reformulation d'une clause toxique (« prévenir / limiter »).
- Évaluation scientifique sur jeux publics + jeu annoté manuellement.

## 7. Contraintes du projet (étudiant)
Niveau M2 ; application fonctionnelle ; code modulaire, testé, documenté ; **aucune donnée/métrique inventée** ; **aucune dépense** sans autorisation ; MVP le jour même (2026-12-15).

## 8. Ambiguïtés à clarifier avec le professeur
- Définition opérationnelle attendue de « toxique » pour un rapport RSE (vs contrat).
- Langue du corpus cible (FR probable) — les benchmarks publics sont surtout EN.
- Livrables attendus (rapport, soutenance, démo, dépôt de code) et dates.
