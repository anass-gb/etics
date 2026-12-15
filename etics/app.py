"""Interface ETICS : streamlit run etics/app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etics.ui import core  # noqa: E402
from etics.ui.pages import assistant, benchmark, documents, overview, review, settings, toxicity  # noqa: E402

st.set_page_config(page_title="ETICS", page_icon=str(core.ASSETS / "icon.svg"), layout="wide")
st.logo(str(core.ASSETS / "logo.svg"), icon_image=str(core.ASSETS / "icon.svg"), size="large")
core.inject_css()
if not core.resources()[1].available:
    st.error("Aucune clé API LLM configurée : l'analyse et l'assistant sont désactivés. Renseignez GEMINI_API_KEY ou "
             "GROQ_API_KEY dans le fichier .env (voir Paramètres) ; la consultation des résultats reste possible.")

core.PAGES.update({
    "Plateforme": [
        st.Page(overview.home, title="Accueil", icon=":material/space_dashboard:", url_path="accueil", default=True),
        st.Page(documents.analysis, title="Analyse documentaire", icon=":material/upload_file:", url_path="analyse"),
    ],
    "Résultats": [
        st.Page(toxicity.page, title="Toxicité", icon=":material/gpp_maybe:", url_path="toxicite"),
        st.Page(documents.data, title="Données structurées", icon=":material/table_view:", url_path="donnees"),
        st.Page(documents.matrix, title="Matrice Doc × Questions", icon=":material/grid_on:", url_path="matrice"),
        st.Page(review.comparison, title="Comparaison", icon=":material/compare:", url_path="comparaison"),
        st.Page(assistant.page, title="Assistant RAG", icon=":material/forum:", url_path="assistant"),
    ],
    "Pilotage": [
        st.Page(overview.dashboard, title="Dashboard analytique", icon=":material/monitoring:", url_path="dashboard"),
        st.Page(review.annotations_page, title="Annotations humaines", icon=":material/rate_review:", url_path="annotations"),
        st.Page(benchmark.page, title="Benchmark scientifique", icon=":material/science:", url_path="benchmark"),
        st.Page(settings.page, title="Paramètres", icon=":material/settings:", url_path="parametres"),
    ],
})
nav = st.navigation(core.PAGES, position="sidebar")
st.sidebar.text_input("Annotateur (revue humaine)", key="annotator", placeholder="Prénom Nom",
                      help="Obligatoire pour confirmer, écarter ou corriger une prédiction : chaque annotation est signée.")
nav.run()
