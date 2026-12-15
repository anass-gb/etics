"""Paramètres : moteur LLM, statut API, consommation, informations techniques (aucune clé affichée)."""
import json
import os
import platform
import sys
from importlib.metadata import version

import pandas as pd
import pytesseract
import streamlit as st

from etics.config import ROOT
from etics.llm import PROVIDERS
from etics.ui import core


def page() -> None:
    conn, llm, _ = core.resources()
    core.header("Paramètres", "Moteur d'analyse, consommation et environnement technique")
    st.subheader("Moteur LLM")
    rows = []
    order = [os.getenv("LLM_PROVIDER", "gemini"), os.getenv("LLM_FALLBACK", "groq")]
    for name in dict.fromkeys(order):
        key_var, base_url, model_var, default = PROVIDERS.get(name, ("?", "?", "?", "?"))
        rows.append({"Rôle": "Principal" if name == order[0] else "Secours", "Fournisseur": name,
                     "Modèle": os.getenv(model_var, default), "Clé API": "configurée" if os.getenv(key_var) else "absente",
                     "Point d'accès": base_url})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    c = st.columns(3)
    core.kpi(c[0], "Intervalle entre appels", f"{llm.min_interval:.1f} s", "respect du quota gratuit")
    core.kpi(c[1], "Tentatives en cas d'erreur", str(llm.rounds), f"attente progressive de {llm.backoff:.0f} s")
    core.kpi(c[2], "Seuil de gravité", f"{core.CFG['toxicity']['finding_threshold']:.2f}",
             f"couverture min. {core.CFG['toxicity']['min_coverage']:.0%}")
    st.caption("Les clés sont lues dans le fichier .env (jamais affichées ni versionnées). Pour changer de moteur, "
               "modifiez LLM_PROVIDER / LLM_FALLBACK puis relancez l'application.")
    if st.button("Tester la connexion (1 appel)", icon=":material/network_check:", disabled=not llm.available):
        try:
            llm.complete("Réponds uniquement par OK.", f"Test de connexion ETICS {pd.Timestamp.now().isoformat()}")
            m = llm.last
            st.success(f"Connexion réussie : {m.get('model')} · {m.get('latency')} s")
        except Exception as e:
            st.error(f"Échec : {e}")

    st.subheader("Consommation API (cache local)")
    files = list((ROOT / core.CFG["llm_cache_dir"]).glob("*.json"))
    tok_in = tok_out = counted = 0
    by_model: dict[str, int] = {}
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        by_model[d.get("model", "?")] = by_model.get(d.get("model", "?"), 0) + 1
        u = d.get("usage") or {}
        if u.get("prompt_tokens") is not None:
            counted += 1
            tok_in += u["prompt_tokens"] or 0
            tok_out += u.get("completion_tokens") or 0
    c = st.columns(4)
    core.kpi(c[0], "Réponses en cache", str(len(files)), "appels réussis réutilisables")
    core.kpi(c[1], "Appels cette session", str(llm.calls), "hors réponses en cache")
    if counted:
        core.kpi(c[2], "Jetons entrée", f"{tok_in:,}".replace(",", " "), f"sur {counted} appels mesurés")
        core.kpi(c[3], "Jetons sortie", f"{tok_out:,}".replace(",", " "), "usage enregistré depuis l'ajout du suivi")
    if by_model:
        st.caption("Réponses en cache par modèle : " + ", ".join(f"{m} ({n})" for m, n in by_model.items()))

    st.subheader("Informations techniques")
    try:
        langs = ", ".join(sorted(set(pytesseract.get_languages()) & {"fra", "eng"})) or "aucune"
    except Exception:
        langs = "Tesseract indisponible"
    db_path = ROOT / core.CFG["db_path"]
    info = {"Python": sys.version.split()[0], "Système": platform.platform(terse=True), "Streamlit": version("streamlit"),
            "Base de données": f"{db_path.name} ({db_path.stat().st_size / 1e6:.1f} Mo)" if db_path.exists() else "absente",
            "Modèle d'embeddings": core.CFG["embedding_model"], "OCR (Tesseract)": langs,
            "Thème": "sombre" if core.dark() else "clair"}
    st.dataframe(pd.DataFrame(info.items(), columns=["Élément", "Valeur"]), hide_index=True, width="stretch")
    st.caption("Mode clair / sombre : menu ⋮ en haut à droite › Settings › Theme.")
