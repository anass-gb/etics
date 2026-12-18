"""Interface ETICS : streamlit run etics/app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etics.ui import core  # noqa: E402
from etics.ui.pages import assistant, benchmark, documents, explore, overview, review, settings, toxicity  # noqa: E402

st.set_page_config(page_title="ETICS", page_icon=str(core.ASSETS / "icon.svg"), layout="wide",
                   initial_sidebar_state="collapsed")
core.inject_css()
core.site_header()
if not core.resources()[1].available:
    st.error("Aucune clé API LLM configurée : l'analyse et l'assistant sont désactivés. Renseignez GEMINI_API_KEY ou "
             "GROQ_API_KEY dans le fichier .env (voir Paramètres) ; la consultation des résultats reste possible.")

# Navigation horizontale : la clé "" donne un lien direct, chaque autre section devient un menu déroulant.
core.PAGES.update({
    "": [st.Page(overview.home, title="Accueil", url_path="accueil", default=True),
         st.Page(assistant.page, title="Assistant RAG", url_path="assistant")],
    "Documents": [
        st.Page(documents.analysis, title="Analyse documentaire", url_path="analyse"),
        st.Page(documents.data, title="Données structurées", url_path="donnees"),
        st.Page(documents.matrix, title="Matrice Doc × Questions", url_path="matrice"),
    ],
    "Résultats": [
        st.Page(toxicity.page, title="Analyse de toxicité", url_path="toxicite"),
        st.Page(review.comparison, title="Comparaison", url_path="comparaison"),
        st.Page(review.annotations_page, title="Annotations humaines", url_path="annotations"),
    ],
    "Évaluation": [
        st.Page(overview.dashboard, title="Dashboard analytique", url_path="dashboard"),
        st.Page(explore.page, title="Clustering et graphe", url_path="exploration"),
        st.Page(benchmark.page, title="Benchmark scientifique", url_path="benchmark"),
        st.Page(settings.page, title="Paramètres", url_path="parametres"),
    ],
})
nav = st.navigation(core.PAGES, position="top")
nav.run()
