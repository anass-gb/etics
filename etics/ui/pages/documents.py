"""Analyse documentaire (dépôt + progression), données structurées, matrice Documents × Questions."""
import html
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from etics import pipeline
from etics.config import ROOT
from etics.extract import FIELD_MODELS, LIST_FIELDS
from etics.ingest import SUPPORTED
from etics.ui import core
from etics.ui.pages.overview import go_to

STEPS = [("pages", "Lecture et OCR"), ("passages indexés", "Indexation sémantique"),
         ("extraction", "Extraction des données"), ("toxicité", "Analyse de toxicité")]


def analysis() -> None:
    conn, llm, embed = core.resources()
    core.header("Analyse documentaire", "Déposez des PDF, DOCX, TXT, CSV, XLSX ou images : lecture, OCR, extraction et toxicité")
    files = st.file_uploader("Glissez-déposez vos documents ici", accept_multiple_files=True,
                             type=sorted(e.lstrip(".") for e in SUPPORTED), label_visibility="collapsed")
    c1, c2 = st.columns([1, 3])
    force = c2.toggle("Réanalyser les documents déjà présents", help="Le cache évite de refaire les appels déjà réussis.")
    done = []
    if c1.button("Lancer l'analyse", type="primary", icon=":material/play_arrow:", disabled=not files or not llm.available,
                 width="stretch"):
        for f in files:
            with st.status(f"{f.name} — en attente", expanded=True) as status:
                bar = st.progress(0.0, text="Préparation")

                def log(msg: str, bar=bar, status=status, name=f.name) -> None:
                    for i, (key, label) in enumerate(STEPS):
                        if key in msg:
                            bar.progress((i + 1) / len(STEPS), text=f"{label} · {msg}")
                            status.update(label=f"{name} — {label.lower()}")
                    st.caption(msg)

                try:
                    path = pipeline.save_upload(f.name, f.getvalue(), ROOT / "data" / "uploads")
                    done.append(pipeline.process(path, conn, llm, embed, core.CFG, log=log, force=force))
                    bar.progress(1.0, text="Terminé")
                    status.update(label=f"{f.name} — terminé", state="complete", expanded=False)
                except Exception as e:
                    st.error(f"Échec : {e}")
                    status.update(label=f"{f.name} — échec", state="error")
        st.session_state.last_batch = done
    docs = core.documents(conn)
    batch = [d for d in st.session_state.get("last_batch", []) if d in set(docs.id)]
    if batch:
        st.subheader("Résultats de l'analyse")
        result_cards(docs[docs.id.isin(batch)])
    if not docs.empty:
        st.subheader("Tous les documents")
        view = pd.DataFrame({
            "Document": docs.file_name, "Type": docs.doc_type.map(core.TYPE_LABEL), "Pages": docs.n_pages,
            "OCR": docs.ocr_pages, "Verdict": docs.verdict.map(lambda v: core.VERDICT.get(v, ("Non analysé",))[0]),
            "Score /100": docs.score, "Couverture": docs.tox_coverage * 100,
            "Complétude": docs.completeness * 100, "Ajouté le": docs.created_at})
        st.dataframe(core.color_verdicts(view), hide_index=True, width="stretch", column_config={
            "Couverture": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100),
            "Complétude": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100),
            "Score /100": st.column_config.NumberColumn(format="%d")})


def result_cards(docs: pd.DataFrame) -> None:
    cols = st.columns(3)
    for i, (_, d) in enumerate(docs.iterrows()):
        warns = json.loads(d.warnings or "[]")
        score = f"{int(d.score)}/100 · {d.severity}" if pd.notna(d.score) else "—"
        comp = f"{d.completeness:.0%}" if pd.notna(d.completeness) else "non applicable"
        with cols[i % 3]:
            st.markdown(f'<div class="e-card"><div style="display:flex;justify-content:space-between;gap:8px">'
                        f'<b>{html.escape(d.file_name)}</b>{core.verdict_badge(d.verdict)}</div>'
                        f'<div class="e-muted">{core.TYPE_LABEL.get(d.doc_type, d.doc_type)} · {int(d.n_pages or 0)} page(s)'
                        f' · langue {d.language}</div><div style="margin-top:8px">Score : <b>{score}</b><br>'
                        f'Couverture : <b>{d.tox_coverage:.0%}</b> · Complétude : <b>{comp}</b><br>'
                        f'<span class="e-muted">{len(warns)} avertissement(s)</span></div></div>', unsafe_allow_html=True)
            if st.button("Voir le détail", key=f"see{d.id}", icon=":material/arrow_forward:"):
                st.session_state.current_doc = int(d.id)
                go_to("toxicite")


def field_sheet(conn, docs: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (document, champ) : valeur, statut explicite, page, citation."""
    prov = core.q(conn, "SELECT document_id, field, value, page, quote, match FROM field_provenance")
    miss = core.q(conn, "SELECT document_id, field FROM missing_info")
    status_of = {"exact": "Prouvée", "aligne": "Prouvée (citation réalignée)", "utilisateur": "Saisie utilisateur"}
    rows = []
    for _, d in docs.iterrows():
        rejected = {}
        for w in json.loads(d.warnings or "[]"):
            if w.startswith("extraction rejetée : ") and " = " in w:
                rejected[w.split(" : ", 1)[1].split(" = ", 1)[0]] = w.rsplit("(", 1)[-1].rstrip(")")
        p = prov[prov.document_id == d.id].drop_duplicates("field", keep="last").set_index("field")
        m = set(miss[miss.document_id == d.id].field)
        for fld in FIELD_MODELS:
            row = {"doc_id": d.id, "Document": d.file_name, "Type": core.TYPE_LABEL.get(d.doc_type, d.doc_type),
                   "Champ": core.FIELD_LABEL.get(fld, fld), "field": fld, "Valeur": "", "Page": None, "Citation": ""}
            if fld in p.index:
                r = p.loc[fld]
                row.update(Valeur=r.value, Page=r.page, Citation=r.quote, Statut=status_of.get(r.match, "Prouvée"))
            elif core.not_applicable(d.doc_type, fld):
                row["Statut"] = "Non applicable"
            elif fld in rejected:
                row["Statut"] = f"Rejetée : {rejected[fld]}"
            elif fld in m:
                row["Statut"] = "Manquante"
            else:
                row["Statut"] = "Non extraite"
            rows.append(row)
    out = pd.DataFrame(rows)
    return out.assign(Page=pd.to_numeric(out.Page, errors="coerce").astype("Int64"))


def data() -> None:
    conn, _, _ = core.resources()
    core.header("Données structurées", "Valeurs extraites avec preuve, filtrables et exportables")
    docs = core.documents(conn)
    if docs.empty:
        st.info("Aucun document analysé.")
        return
    sheet = field_sheet(conn, docs)
    proven = sheet.Statut.str.startswith(("Prouvée", "Saisie"))
    applicable = sheet.Statut != "Non applicable"
    c = st.columns(4)
    core.kpi(c[0], "Valeurs prouvées", str(int(proven.sum())), "page et citation à l'appui")
    core.kpi(c[1], "Complétude", f"{proven.sum() / max(1, applicable.sum()):.0%}", "sur les champs applicables")
    core.kpi(c[2], "Manquantes", str(int(sheet.Statut.eq("Manquante").sum())), "absentes du document")
    core.kpi(c[3], "Rejetées", str(int(sheet.Statut.str.startswith("Rejetée").sum())), "preuve absente ou incohérente")
    st.write("")
    f1, f2, f3 = st.columns([2, 1.2, 1.6])
    search = f1.text_input("Rechercher", placeholder="Organisation, champ, valeur…", label_visibility="collapsed")
    types = f2.multiselect("Type", sorted(sheet.Type.unique()), placeholder="Tous les types", label_visibility="collapsed")
    status_kinds = ["Prouvée", "Saisie utilisateur", "Manquante", "Rejetée", "Non applicable", "Non extraite"]
    stat = f3.multiselect("Statut", status_kinds, default=["Prouvée", "Saisie utilisateur", "Manquante", "Rejetée"],
                          placeholder="Tous les statuts", label_visibility="collapsed")
    view = sheet
    if search:
        mask = view[["Document", "Champ", "Valeur", "Citation"]].astype(str).apply(
            lambda col: col.str.contains(search, case=False, regex=False)).any(axis=1)
        view = view[mask]
    if types:
        view = view[view.Type.isin(types)]
    if stat:
        view = view[view.Statut.apply(lambda s: any(s.startswith(k) for k in stat))]
    st.dataframe(view.drop(columns=["doc_id", "field"]), hide_index=True, width="stretch", height=420,
                 column_config={"Citation": st.column_config.TextColumn(width="large"),
                                "Page": st.column_config.NumberColumn(format="%d")})
    e1, e2, e3 = st.columns([1, 1, 3])
    e1.download_button("Exporter CSV", view.to_csv(index=False), "etics_donnees.csv", "text/csv", icon=":material/download:")
    e2.download_button("Exporter JSON", view.to_json(orient="records", force_ascii=False), "etics_donnees.json",
                       icon=":material/download:")
    e3.caption("Une valeur n'est enregistrée que si sa citation est retrouvée dans le document et contient la notion "
               "demandée. « Non applicable » : champ sans objet pour ce type de document (ex. émissions pour un contrat).")

    st.subheader("Complétude par document")
    comp = sheet.groupby(["Document", "Type"]).apply(
        lambda g: pd.Series({"Prouvées": int(g.Statut.str.startswith(("Prouvée", "Saisie")).sum()),
                             "Applicables": int((g.Statut != "Non applicable").sum())}), include_groups=False).reset_index()
    comp["Complétude"] = (100 * comp.Prouvées / comp.Applicables.where(comp.Applicables > 0)).round(0)
    st.dataframe(comp, hide_index=True, width="stretch", column_config={
        "Complétude": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100)})

    miss = core.q(conn, "SELECT m.rowid AS rid, d.id AS doc, d.file_name, d.doc_type, m.field, m.question FROM missing_info m "
                        "JOIN document d ON d.id=m.document_id")
    miss = miss[[not core.not_applicable(t, f) for t, f in zip(miss.doc_type, miss.field)]] if not miss.empty else miss
    with st.expander(f"Compléter les données manquantes ({len(miss)} question(s) de l'agent)"):
        if miss.empty:
            st.write("Aucune question en attente.")
        else:
            with st.form("answer"):
                i = st.selectbox("Question", miss.index, format_func=lambda i: f"{miss.file_name[i]} — {miss.question[i]}")
                value = st.text_input("Valeur (source connue de l'utilisateur)")
                if st.form_submit_button("Enregistrer", type="primary") and value:
                    m = miss.loc[i]
                    try:
                        v = [x.strip() for x in value.split(",")] if m.field in LIST_FIELDS else value
                        v = getattr(FIELD_MODELS[m.field].model_validate({m.field: v}), m.field)
                    except Exception as e:
                        st.error(f"Valeur invalide : {e}")
                    else:
                        pipeline.save_manual_answer(conn, int(m.doc), m.field, v, int(m.rid))
                        st.success("Valeur enregistrée (provenance : saisie utilisateur).")
                        st.rerun()


def matrix() -> None:
    conn, _, _ = core.resources()
    core.header("Matrice Documents × Questions", "Chaque cellule est une réponse appuyée par une citation du document")
    docs = core.documents(conn)
    if docs.empty:
        st.info("Aucun document analysé.")
        return
    questions = pipeline.load_questions()
    qa = core.q(conn, "SELECT document_id, question_id, answer, page, quote FROM question_answer")
    z, text, hover = [], [], []
    for _, d in docs.iterrows():
        rz, rt, rh = [], [], []
        for qid, qtext in questions.items():
            a = qa[(qa.document_id == d.id) & (qa.question_id == qid)]
            if d.doc_type == "message":
                rz.append(0), rt.append("n/a"), rh.append(f"{qtext}<br>Non applicable aux messages")
            elif a.empty:
                rz.append(1), rt.append("—"), rh.append(f"{qtext}<br>Aucune réponse prouvée")
            else:
                r = a.iloc[0]
                rz.append(2), rt.append(f"p.{r.page}"), rh.append(f"{qtext}<br><b>{html.escape(r.answer[:160])}</b><br>page {r.page}")
        z.append(rz), text.append(rt), hover.append(rh)
    colors = [[0, "#d3dce6"], [0.33, "#d3dce6"], [0.33, "#e3e9ef"], [0.66, "#e3e9ef"], [0.66, "#24527a"], [1, "#24527a"]]
    fig = go.Figure(go.Heatmap(z=z, x=list(questions), y=docs.file_name.tolist(), text=text, texttemplate="%{text}",
                               customdata=hover, hovertemplate="%{y}<br>%{customdata}<extra></extra>", zmin=0, zmax=2,
                               colorscale=colors, showscale=False, xgap=3, ygap=3))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(core.plotly_layout(fig, 90 + 34 * len(docs)), width="stretch")
    st.markdown(f"{core.badge('Réponse prouvée (page)', 'violet')} {core.badge('Aucune réponse prouvée', 'danger')} "
                f"{core.badge('Non applicable', 'neutral')}", unsafe_allow_html=True)
    with st.expander("Libellé des questions"):
        st.table(pd.DataFrame({"Question": questions}))
    st.subheader("Preuve d'une réponse")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        did = core.pick_document(docs, "mx_doc")
    qid = c2.selectbox("Question", list(questions), format_func=lambda k: f"{k} — {questions[k]}", key="mx_q") if did else None
    if did and qid:
        a = qa[(qa.document_id == did) & (qa.question_id == qid)]
        if a.empty:
            st.write("Aucune réponse prouvée pour cette question.")
        else:
            r = a.iloc[0]
            st.markdown(f"**{html.escape(r.answer)}**", unsafe_allow_html=True)
            st.markdown(core.source_view(pipeline.doc_chunks(conn, did), r.page, r.quote or ""), unsafe_allow_html=True)
