"""Comparaison documentaire et suivi des annotations humaines."""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from etics import annotations, compare, pipeline
from etics.toxicity import dimension_scores
from etics.ui import core

IDENTITY = ["siren", "vat_number", "country", "industry_sector", "company_size"]
YEARLY = ["number_of_employees", "turnover", "net_income", "total_emissions_tco2e", "scope_1_emissions",
          "scope_2_emissions", "scope_3_emissions", "carbon_neutrality_target_year"]


def comparison() -> None:
    conn, _, _ = core.resources()
    core.header("Comparaison documentaire", "Scores et dimensions, versions d'un contrat, doublons et contradictions")
    docs = core.documents(conn)
    if len(docs) < 2:
        st.info("Au moins deux documents analysés sont nécessaires.")
        return
    label = core.doc_label(docs)
    t1, t2, t3 = st.tabs(["Plusieurs documents", "Deux versions d'un contrat", "Doublons et contradictions"])
    with t1:
        sel = st.multiselect("Documents à comparer", docs.id.tolist(), default=docs.id.tolist()[:3], format_func=label)
        if sel:
            f = core.q(conn, "SELECT document_id, axis, category, score FROM finding")
            fig, rows = go.Figure(), []
            for i in sel:
                d = docs.set_index("id").loc[i]
                ff = f[f.document_id == i]
                dims = dimension_scores(list(zip(ff.category, ff.score)))
                fig.add_trace(go.Scatterpolar(r=[100 * v for v in dims.values()] + [100 * list(dims.values())[0]],
                                              theta=list(dims) + [list(dims)[0]], name=d.file_name, fill="toself", opacity=.55))
                rows.append({"Document": d.file_name, "Type": core.TYPE_LABEL.get(d.doc_type, d.doc_type),
                             "Verdict": core.VERDICT.get(d.verdict, ("Non analysé",))[0], "Score /100": d.score,
                             "Abus juridiques": int((ff.axis == "abus_juridique").sum()),
                             "Toxicité éthique": int((ff.axis == "toxicite_ethique").sum()),
                             "Couverture": f"{d.tox_coverage:.0%}" if pd.notna(d.tox_coverage) else "—"} |
                            {k: round(100 * v) for k, v in dims.items()})
            st.dataframe(core.color_verdicts(pd.DataFrame(rows)), hide_index=True, width="stretch")
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])))
            st.plotly_chart(core.plotly_layout(fig, 380).update_layout(margin=dict(l=110, r=110, t=30, b=40)),
                            width="stretch", config={"displayModeBar": False})
    with t2:
        a, b = st.columns(2)
        ia = a.selectbox("Version A (ancienne)", docs.id.tolist(), format_func=label, key="va")
        ib = b.selectbox("Version B (nouvelle)", docs.id.tolist(), index=1, format_func=label, key="vb")
        if ia == ib:
            st.info("Choisissez deux documents différents.")
        else:
            versions(conn, docs, int(ia), int(ib))
    with t3:
        dup_and_contradictions(conn, docs)


def versions(conn, docs, ia: int, ib: int) -> None:
    d = compare.diff_versions(pipeline.doc_chunks(conn, ia), pipeline.doc_chunks(conn, ib))
    c = st.columns(4)
    core.kpi(c[0], "Similarité textuelle", f"{d['similarity']:.0%}", "séquence de paragraphes")
    core.kpi(c[1], "Paragraphes modifiés", str(len(d["modified"])))
    core.kpi(c[2], "Ajoutés", str(len(d["added"])))
    core.kpi(c[3], "Supprimés", str(len(d["removed"])))
    f = core.q(conn, "SELECT document_id, category FROM finding WHERE axis!='complexite' AND document_id IN (?, ?)", (ia, ib))
    ca, cb = set(f[f.document_id == ia].category), set(f[f.document_id == ib].category)
    s = docs.set_index("id")
    st.markdown(f"Score : **{_fmt(s.loc[ia].score)} → {_fmt(s.loc[ib].score)}** · verdict "
                f"{core.verdict_badge(s.loc[ia].verdict)} → {core.verdict_badge(s.loc[ib].verdict)}", unsafe_allow_html=True)
    if cb - ca:
        st.markdown("Catégories problématiques **apparues** : " + ", ".join(core.CATEGORY_LABEL.get(x, x) for x in sorted(cb - ca)))
    if ca - cb:
        st.markdown("Catégories problématiques **disparues** : " + ", ".join(core.CATEGORY_LABEL.get(x, x) for x in sorted(ca - cb)))
    for title, items, kind in [("Modifiés", d["modified"], "m"), ("Ajoutés dans B", d["added"], "+"),
                               ("Supprimés de A", d["removed"], "-")]:
        with st.expander(f"{title} ({len(items)})", expanded=kind == "m" and bool(items)):
            for it in items[:60]:
                if kind == "m":
                    x, y = st.columns(2)
                    x.markdown(f"<div class='e-quote'>{html.escape(it['before'])}</div>", unsafe_allow_html=True)
                    y.markdown(f"<div class='e-quote' style='border-left-color:#9fb9d3'>{html.escape(it['after'])}</div>",
                               unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='e-quote'>{html.escape(it)}</div>", unsafe_allow_html=True)
            if len(items) > 60:
                st.caption(f"{len(items) - 60} élément(s) supplémentaire(s) non affiché(s).")


def _fmt(v) -> str:
    return f"{int(v)}/100" if pd.notna(v) else "—"


def dup_and_contradictions(conn, docs) -> None:
    texts = {int(i): " ".join(c["text"] for c in pipeline.doc_chunks(conn, int(i))) for i in docs.id}
    dups = compare.duplicates(texts)
    exact = core.q(conn, "SELECT count(*) - count(DISTINCT sha256) AS n FROM document").n[0]
    st.markdown("**Doublons**")
    st.caption("Les doublons exacts (même empreinte SHA-256) sont refusés à l'import ; les quasi-doublons sont détectés "
               "par similarité de Jaccard sur des 5-grammes de mots (seuil 0,80).")
    if dups:
        st.dataframe([{"Document A": core.doc_label(docs)(a), "Document B": core.doc_label(docs)(b), "Jaccard": j}
                      for a, b, j in dups], hide_index=True, width="stretch")
    else:
        st.write(f"Aucun quasi-doublon parmi {len(texts)} documents." + (f" ({exact} doublon(s) exact(s))" if exact else ""))
    st.markdown("**Contradictions entre documents d'une même organisation**")
    cols = ", ".join([f"o.{c}" for c in ["company_name"] + IDENTITY + ["number_of_employees"]] +
                     [f"r.{c}" for c in ["report_year"] + YEARLY if c != "number_of_employees"])
    rows = core.q(conn, f"SELECT d.file_name, {cols} FROM document d JOIN organization o ON o.id=d.organization_id "
                        "LEFT JOIN report r ON r.document_id=d.id").to_dict("records")
    found = compare.cross_contradictions(rows, IDENTITY) + compare.cross_contradictions(rows, YEARLY, by_year=True)
    if not found:
        st.write("Aucune contradiction : pas deux documents de la même organisation avec des valeurs divergentes "
                 "(identité, ou chiffres d'une même année).")
    for c in found:
        vals = " ; ".join(f"« {v} » ({', '.join(fs)})" for v, fs in c["values"].items())
        st.markdown(f"{core.badge('Contradiction', 'warning')} **{html.escape(str(c['organisation']))}**"
                    f"{' — ' + str(c['year']) if c['year'] else ''} — {core.FIELD_LABEL.get(c['field'], c['field'])} : "
                    f"{html.escape(vals)}", unsafe_allow_html=True)


def annotations_page() -> None:
    conn, _, _ = core.resources()
    core.header("Annotations humaines", "Validations et corrections signées, stockées séparément des prédictions")
    core.annotator_input()
    hist = annotations.history(conn)
    if not hist:
        st.info("Aucune annotation. Renseignez votre nom ci-dessus, puis confirmez, écartez ou corrigez "
                "des constats depuis Résultats › Analyse de toxicité.")
        return
    h = pd.DataFrame(hist)
    c = st.columns(4)
    core.kpi(c[0], "Annotations", str(len(h)))
    core.kpi(c[1], "Annotateurs", str(h.annotator.nunique()))
    core.kpi(c[2], "Documents annotés", str(h.file_name.nunique()))
    rev = h[h.field == "review"]
    core.kpi(c[3], "Constats écartés", str(int((rev.corrected == "ecarte").sum())), f"sur {len(rev)} revues de constats")
    view = h.rename(columns={"created_at": "Date", "file_name": "Document", "target": "Cible", "target_id": "Id",
                             "field": "Champ", "predicted": "Prédit", "corrected": "Corrigé", "annotator": "Annotateur",
                             "comment": "Commentaire"}).drop(columns=["id"])
    who = st.multiselect("Annotateur", sorted(h.annotator.unique()), placeholder="Tous")
    if who:
        view = view[view.Annotateur.isin(who)]
    st.dataframe(view, hide_index=True, width="stretch", height=380)
    a, b, _ = st.columns([1, 1, 3])
    a.download_button("Exporter JSONL", annotations.export(conn), "etics_annotations.jsonl", icon=":material/download:")
    b.download_button("Exporter CSV", view.to_csv(index=False), "etics_annotations.csv", icon=":material/download:")
    st.caption("L'export associe chaque correction à la prédiction d'origine (citation, page, axe prédit) : il peut "
               "servir de jeu de référence pour une évaluation future. Seules des personnes identifiées produisent "
               "ces annotations ; aucune n'est générée par l'IA.")
    agree = rev.assign(ok=rev.corrected == "confirme")
    if len(agree):
        st.caption(f"Accord humain–modèle sur les constats revus : {agree.ok.mean():.0%} confirmés "
                   f"({int(agree.ok.sum())}/{len(agree)}). Mesure descriptive, non représentative tant que l'échantillon "
                   "revu n'est pas tiré aléatoirement.")
