"""Interface ETICS : streamlit run etics/app.py"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etics import chat, db, pipeline  # noqa: E402
from etics.config import ROOT, load_config  # noqa: E402
from etics.extract import FIELD_MODELS, LIST_FIELDS  # noqa: E402
from etics.index import Embedder  # noqa: E402
from etics.ingest import SUPPORTED  # noqa: E402
from etics.llm import LLM  # noqa: E402

st.set_page_config(page_title="ETICS — Toxicité des documents", layout="wide")
CFG = load_config()
VERDICT_LABEL = {"toxique": "🔴 toxique", "non_toxique": "🟢 non toxique", "indetermine": "🟠 indéterminé"}
AXIS_LABEL = {"toxicite_ethique": "Toxicité éthique", "abus_juridique": "Abus juridique", "complexite": "Complexité"}


@st.cache_resource
def resources():
    return db.connect(ROOT / CFG["db_path"]), LLM(ROOT / CFG["llm_cache_dir"]), Embedder(CFG["embedding_model"])


conn, llm, embed = resources()


def q(sql: str, params=()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


st.title("ETICS — des données non structurées aux données structurées")
st.caption("Extraction de données d'organisations et détection de toxicité (éthique, abus juridique, complexité) "
           "avec preuves vérifiées. LLM : " + (", ".join(f"{n}/{m}" for n, m, _ in llm.backends) or "aucune clé configurée"))
if not llm.available:
    st.error("Aucune clé API : copier .env.example en .env et renseigner GEMINI_API_KEY (ou GROQ_API_KEY).")

docs = q("SELECT d.id, d.file_name, d.doc_type, d.language, d.n_pages, d.ocr_pages, d.tox_coverage, d.warnings, "
         "t.verdict FROM document d LEFT JOIN toxicity t ON t.document_id=d.id AND t.axis='global' ORDER BY d.id")
names = dict(zip(docs.id, docs.file_name))
tabs = st.tabs(["📥 Traiter", "📄 Documents", "☣️ Toxicité", "🧮 Matrice Doc × Q", "🗄️ Données structurées",
                "💬 Chatbot", "📊 Tableau de bord"])

with tabs[0]:
    files = st.file_uploader("Documents (PDF, DOCX, TXT, CSV, XLSX, images)", accept_multiple_files=True,
                             type=sorted(e.lstrip(".") for e in SUPPORTED))
    force = st.checkbox("Retraiter si déjà en base")
    if st.button("Analyser", type="primary", disabled=not files or not llm.available):
        for f in files:
            with st.status(f"Traitement de {f.name}", expanded=True) as status:
                try:
                    path = pipeline.save_upload(f.name, f.getvalue(), ROOT / "data" / "uploads")
                    pipeline.process(path, conn, llm, embed, CFG, log=st.write, force=force)
                    status.update(label=f"{f.name} : terminé", state="complete")
                except Exception as e:
                    st.error(f"Échec : {e}")
                    status.update(label=f"{f.name} : échec", state="error")
        st.info(f"Appels LLM réels dans cette session : {llm.calls} (les réponses déjà en cache ne sont pas recomptées).")
        st.button("Actualiser les onglets")

with tabs[1]:
    if docs.empty:
        st.info("Aucun document traité.")
    else:
        view = docs.assign(verdict=docs.verdict.map(VERDICT_LABEL), couverture=(docs.tox_coverage * 100).round(0))
        st.dataframe(view.drop(columns=["warnings", "tox_coverage"]), hide_index=True, width="stretch")
        for _, d in docs.iterrows():
            warns = json.loads(d.warnings or "[]")
            if warns:
                with st.expander(f"⚠️ {d.file_name} : {len(warns)} avertissement(s) — rien n'est ignoré en silence"):
                    st.write("\n".join(f"- {w}" for w in warns))

with tabs[2]:
    if not docs.empty:
        did = st.selectbox("Document", docs.id, format_func=names.get, key="tox_doc")
        tox = q("SELECT axis, verdict, score FROM toxicity WHERE document_id=?", (int(did),)).set_index("axis")
        g = tox.loc["global"]
        st.subheader(f"Verdict global : {VERDICT_LABEL[g.verdict]}")
        st.caption("Global = axes bloquants (toxicité éthique, abus juridique). La complexité est un indicateur séparé. "
                   "« Indéterminé » si l'analyse est incomplète et sans preuve suffisante.")
        cols = st.columns(3)
        for col, axis in zip(cols, AXIS_LABEL):
            r = tox.loc[axis]
            label = ("élevée" if r.verdict == "toxique" else "faible") if axis == "complexite" else VERDICT_LABEL[r.verdict]
            col.metric(AXIS_LABEL[axis], label, f"score max {r.score:.2f}" if pd.notna(r.score) else "aucun constat",
                       delta_color="off")
        fnd = q("SELECT axis, category, score, page, quote, rationale, status, legal_basis FROM finding "
                "WHERE document_id=? ORDER BY axis, status DESC, score DESC", (int(did),))
        legal = fnd[fnd.axis == "abus_juridique"]
        if not legal.empty:
            n_est, n_risk = int((legal.status == "etabli").sum()), int((legal.status != "etabli").sum())
            st.markdown(f"**Abus juridique** : {n_est} abus présumé(s) établi(s) (liste noire R212-1) · "
                        f"{n_risk} risque(s) d'abus à apprécier. _Qualification automatique, à confirmer par un juriste._")
        for axis, grp in fnd.groupby("axis"):
            with st.expander(f"{AXIS_LABEL[axis]} — {len(grp)} constat(s)", expanded=axis != "complexite"):
                for _, f in grp.iterrows():
                    tag = ""
                    if axis == "abus_juridique":
                        tag = (f" · ⚖️ **abus établi** ({f.legal_basis})" if f.status == "etabli"
                               else " · ⚠️ risque d'abus" + (f" ({f.legal_basis})" if f.legal_basis else ""))
                    st.markdown(f"**{f.category}** · score {f.score:.2f} · page {f.page}{tag}\n\n> {f.quote}\n\n{f.rationale}")

with tabs[3]:
    questions = pipeline.load_questions()
    st.caption("Schéma p.2 du sujet : chaque document est interrogé par les questions Q1..Qj (questions.yaml). "
               "Seules les réponses dont la citation est retrouvée dans le document sont conservées.")
    qa = q("SELECT d.file_name AS Doc, a.question_id, a.answer || ' (p.' || a.page || ')' AS r "
           "FROM question_answer a JOIN document d ON d.id=a.document_id")
    st.table(pd.DataFrame({"Question": questions}))
    if not qa.empty:
        grid = qa.pivot(index="Doc", columns="question_id", values="r").reindex(columns=list(questions))
        st.dataframe(grid.fillna("—"), width="stretch")

with tabs[4]:
    rep = q("SELECT d.file_name, o.company_name, o.siren, o.country, o.industry_sector, o.number_of_employees, r.* "
            "FROM document d LEFT JOIN organization o ON o.id=d.organization_id "
            "LEFT JOIN report r ON r.document_id=d.id")
    st.dataframe(rep.drop(columns=["document_id"]), hide_index=True, width="stretch")
    st.download_button("Exporter (CSV)", rep.to_csv(index=False), "etics_donnees.csv", "text/csv")
    st.download_button("Exporter (JSON)", rep.to_json(orient="records", force_ascii=False), "etics_donnees.json")
    with st.expander("Provenance des valeurs (page + citation)"):
        st.dataframe(q("SELECT d.file_name, p.field, p.value, p.page, p.quote FROM field_provenance p "
                       "JOIN document d ON d.id=p.document_id"), hide_index=True, width="stretch")
    st.subheader("Questions de l'agent (données manquantes)")
    miss = q("SELECT m.rowid, d.id AS doc, d.file_name, m.field, m.question FROM missing_info m "
             "JOIN document d ON d.id=m.document_id")
    if not miss.empty:
        st.dataframe(miss.drop(columns=["rowid", "doc"]), hide_index=True, width="stretch", height=220)
        with st.form("answer"):
            row = st.selectbox("Répondre à", miss.index, format_func=lambda i: f"{miss.file_name[i]} — {miss.question[i]}")
            value = st.text_input("Valeur")
            if st.form_submit_button("Enregistrer") and value:
                m = miss.loc[row]
                model = FIELD_MODELS[m.field]
                try:
                    v = [x.strip() for x in value.split(",")] if m.field in LIST_FIELDS else value
                    v = getattr(model.model_validate({m.field: v}), m.field)
                except Exception as e:
                    st.error(f"Valeur invalide : {e}")
                else:
                    pipeline.save_manual_answer(conn, int(m.doc), m.field, v, int(m.rowid))
                    st.success("Enregistré (provenance : saisie utilisateur).")
                    st.rerun()

with tabs[5]:
    scope = st.multiselect("Limiter aux documents", docs.id, format_func=names.get)
    if "history" not in st.session_state:
        st.session_state.history = []
    for h in st.session_state.history:
        st.chat_message(h["role"]).markdown(h["content"])
    if prompt := st.chat_input("Ex. : Quelles clauses limitent la responsabilité de l'opérateur ?", disabled=not llm.available):
        st.chat_message("user").markdown(prompt)
        try:
            res = chat.answer(prompt, conn, llm, embed, [int(i) for i in scope] or None)
            body = res["answer"]
            if res["sources"]:
                body += "\n\n**Sources**\n" + "\n".join(
                    f"- [S{s['n']}] {s['file_name']}, p.{s['page']} : « {s['text'][:160]}… »" for s in res["sources"])
            elif res["unsourced"]:
                body += "\n\n_⚠️ Réponse sans source citée : à ne pas considérer comme fiable._"
        except Exception as e:
            body = f"Erreur : {e}"
        st.chat_message("assistant").markdown(body)
        st.session_state.history += [{"role": "user", "content": prompt}, {"role": "assistant", "content": body}]

with tabs[6]:
    if not docs.empty:
        c1, c2 = st.columns(2)
        v = docs.verdict.fillna("indetermine").map(VERDICT_LABEL).value_counts().reset_index()
        v.columns = ["verdict", "documents"]
        c1.subheader("Verdicts globaux")
        c1.altair_chart(alt.Chart(v).mark_arc().encode(theta="documents", color="verdict", tooltip=["verdict", "documents"]),
                        width="stretch")
        cat = q("SELECT axis, category, count(*) AS n FROM finding WHERE axis!='complexite' GROUP BY 1, 2")
        c2.subheader("Constats par catégorie")
        if not cat.empty:
            c2.altair_chart(alt.Chart(cat).mark_bar().encode(x="n", y=alt.Y("category", sort="-x"), color="axis",
                                                            tooltip=["axis", "category", "n"]), width="stretch")
        c3, c4 = st.columns(2)
        sc = q("SELECT axis, score FROM finding")
        c3.subheader("Distribution des scores")
        if not sc.empty:
            c3.altair_chart(alt.Chart(sc).mark_bar().encode(alt.X("score", bin=alt.Bin(maxbins=10)), y="count()", color="axis"),
                            width="stretch")
        em = q("SELECT coalesce(o.company_name, d.file_name) AS organisation, r.scope_1_emissions AS scope_1, "
               "r.scope_2_emissions AS scope_2, r.scope_3_emissions AS scope_3, r.total_emissions_tco2e AS total "
               "FROM report r JOIN document d ON d.id=r.document_id LEFT JOIN organization o ON o.id=d.organization_id "
               "WHERE r.total_emissions_tco2e IS NOT NULL")
        c4.subheader("Émissions déclarées (tCO2e, valeurs prouvées)")
        if not em.empty:
            c4.altair_chart(alt.Chart(em.melt("organisation", var_name="périmètre", value_name="tCO2e").dropna())
                            .mark_bar().encode(x="organisation", y="tCO2e", color="périmètre", xOffset="périmètre"),
                            width="stretch")
