# Limites connues

## Validité scientifique
- **Benchmarks en anglais** (unfair_tos, Civil Comments, CUAD) alors que l'application cible surtout des documents
  français. Aucun jeu de référence français annoté par des humains n'existe encore. Le guide
  (`docs/GUIDE_ANNOTATION.md`) et l'export des annotations (page « Annotations humaines ») permettent de le constituer.
- **Échantillons de 300 exemples** pour comparer les LLM : intervalles de confiance larges (souvent ± 0,1 de F1).
  La plupart des écarts entre modèles ne sont pas significatifs.
- **Un seul LLM évalué** (gemini-2.5-flash, palier gratuit). Le secours Groq n'a pas été évalué.
- **Variabilité du LLM** : retraiter le même contrat avec des versions successives du prompt a donné 4, puis 3,
  puis 0 « abus établi » (les constats eux-mêmes restent présents comme « risque »). La qualification « établi »
  dépend de la base légale citée par le modèle. Sa stabilité n'a pas été mesurée systématiquement.
- **Score /100** : gravité maximale des constats, surconfiante (voir `docs/EVALUATION.md` §3). Ce n'est pas une probabilité.
- **Moteur de l'application** sur CGU anglaises : F1 0,532 contre 0,767 pour TF-IDF + LR entraîné dans le domaine.

## Fonctionnelles
- **Contradictions internes** : détectées par le LLM à l'intérieur d'un lot (≈ 30 000 caractères) ; deux passages
  éloignés dans un long document peuvent échapper à la détection. Les incohérences de données sont, elles,
  calculées par règles sur toutes les valeurs prouvées.
- **Extraction** : sur les longs rapports, seuls les passages les plus pertinents (≤ 60 000 caractères) sont
  transmis ; la part transmise est affichée. Une mise en page en colonnes peut séparer une valeur de son libellé
  (ex. effectif d'ENGIE rejeté car « 16 000 » et « collaborateurs » ne sont pas contigus).
- **Lecteur PDF** : le surlignage graphique repose sur la recherche du texte dans la page ; une citation coupée par
  la mise en page n'est pas toujours localisée (elle reste visible dans le texte extrait). Pour les images,
  le surlignage porte sur le texte OCR et non sur l'image.
- **Lisibilité** : calculée seulement en français et en anglais ; la détection de langue (FR, EN, ES, DE, IT)
  repose sur des mots-outils.
- **Injection de prompt** : le repérage par motifs ne couvre pas toutes les formulations. La protection principale
  reste structurelle : document délimité, consigne système, et seules les sorties dont la citation est vérifiée
  sont acceptées.
- **Reformulation** : proposition d'IA sans garantie de conformité juridique, à faire valider par un juriste.
- **Comparaison** : différences calculées paragraphe par paragraphe (difflib) ; un paragraphe déplacé apparaît
  comme supprimé puis ajouté.

## Éthique et confidentialité
- Les documents sont envoyés au fournisseur LLM (Gemini, palier gratuit). Ne pas y traiter de données personnelles
  sensibles sans accord. Les clés restent dans `.env` (jamais versionné ni affiché).
- La base SQLite et les fichiers déposés sont locaux et non chiffrés (`data/`, exclu du dépôt git).
- Les biais des jeux d'entraînement (Civil Comments : annotations participatives) et du LLM peuvent se répercuter
  sur les verdicts : la revue humaine reste nécessaire avant toute décision.
