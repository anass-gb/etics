"""Accueil et dashboard analytique (aucune statistique sans document analysé)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from etics.ui import core


def home() -> None:
    conn, _, _ = core.resources()
    docs = core.documents(conn)
    st.markdown('<div class="e-hero"><div class="t">Analyse documentaire et contrôle éthique</div>'
                '<div class="s">ETICS transforme des documents non structurés (contrats, rapports, messages, scans) '
                'en données structurées et évalue leur toxicité sur trois axes : toxicité éthique, abus juridique et '
                'complexité. Chaque résultat est relié à une citation vérifiée dans le document source.</div></div>',
                unsafe_allow_html=True)
    if docs.empty:
        st.info("Aucun document analysé pour l'instant.")
        if st.button("Analyser un premier document", icon=":material/upload_file:", type="primary"):
            go_to("analyse")
        return
    c = st.columns(4)
    analysed = docs[docs.verdict.notna()]
    core.kpi(c[0], "Documents", str(len(docs)), f"{int(docs.n_pages.fillna(0).sum())} pages · {int(docs.ocr_pages.fillna(0).sum())} en OCR")
    if not analysed.empty:
        tox = (analysed.verdict == "toxique").mean()
        core.kpi(c[1], "Documents toxiques", f"{tox:.0%}", f"{int((analysed.verdict == 'toxique').sum())} sur {len(analysed)} analysés")
        core.kpi(c[2], "Couverture moyenne", f"{analysed.tox_coverage.mean():.0%}", "part du texte analysée")
    comp = docs.completeness.dropna()
    if not comp.empty:
        core.kpi(c[3], "Complétude extraction", f"{comp.mean():.0%}", "champs applicables prouvés")
    st.write("")
    left, right = st.columns([1.6, 1])
    with left:
        st.subheader("Activité récente")
        rows = []
        for _, d in docs.head(8).iterrows():
            score = f"{int(d.score)}/100" if pd.notna(d.score) else "—"
            rows.append(f'<div class="e-row"><div class="f">{d.file_name}</div>'
                        f'<span class="e-muted">{core.TYPE_LABEL.get(d.doc_type, d.doc_type)} · {d.created_at or ""}</span>'
                        f'<span class="e-muted" style="width:64px;text-align:right">{score}</span>'
                        f'{core.verdict_badge(d.verdict)}</div>')
        st.markdown('<div class="e-card">' + "".join(rows) + "</div>", unsafe_allow_html=True)
    with right:
        st.subheader("Accès rapides")
        for label, path, icon in [("Analyser des documents", "analyse", ":material/upload_file:"),
                                  ("Consulter la toxicité", "toxicite", ":material/gpp_maybe:"),
                                  ("Interroger l'assistant", "assistant", ":material/forum:"),
                                  ("Benchmark des modèles", "benchmark", ":material/science:")]:
            if st.button(label, icon=icon, width="stretch", key=f"go_{path}"):
                go_to(path)


def go_to(url_path: str) -> None:
    st.switch_page(next(p for group in core.PAGES.values() for p in group if p.url_path == url_path))


def dashboard() -> None:
    conn, _, _ = core.resources()
    core.header("Dashboard analytique", "Vue d'ensemble des documents analysés")
    docs = core.documents(conn)
    analysed = docs[docs.verdict.notna()] if not docs.empty else docs
    if analysed.empty:
        st.info("Aucun document analysé : le dashboard s'affichera après la première analyse.")
        return
    c = st.columns(4)
    core.kpi(c[0], "Documents analysés", str(len(analysed)))
    core.kpi(c[1], "Score moyen", f"{analysed.score.dropna().mean():.0f}/100" if analysed.score.notna().any() else "—",
             "gravité maximale prouvée")
    nf = core.q(conn, "SELECT count(*) AS n FROM finding WHERE axis!='complexite'").n[0]
    core.kpi(c[2], "Constats prouvés", str(int(nf)), "hors complexité")
    nl = core.q(conn, "SELECT status, count(*) AS n FROM finding WHERE axis='abus_juridique' GROUP BY 1").set_index("status").n
    core.kpi(c[3], "Abus juridiques", f"{int(nl.get('etabli', 0))} établis", f"{int(nl.drop('etabli', errors='ignore').sum())} risques")

    a, b = st.columns(2)
    sc = analysed.dropna(subset=["score"])
    if not sc.empty:
        sc = sc.assign(v=sc.verdict.map(lambda v: core.VERDICT[v][0]))
        fig = px.histogram(sc, x="score", nbins=10, range_x=[0, 100], color="v",
                           color_discrete_map={"Toxique": core.PALETTE["danger"], "Non toxique": core.PALETTE["success"]},
                           labels={"score": "Score de toxicité /100", "v": "Verdict"})
        a.plotly_chart(core.plotly_layout(fig.update_layout(title="Distribution des scores de toxicité", bargap=.08,
                                                            yaxis_title="Documents")),
                       width="stretch")
    t = analysed.assign(type=analysed.doc_type.map(core.TYPE_LABEL), v=analysed.verdict.map(lambda v: core.VERDICT[v][0]))
    fig = px.histogram(t, x="type", color="v", barmode="stack", labels={"type": "Type", "v": "Verdict"},
                       color_discrete_map={"Toxique": core.PALETTE["danger"], "Non toxique": core.PALETTE["success"],
                                           "Indéterminé": core.PALETTE["warning"]})
    b.plotly_chart(core.plotly_layout(fig.update_layout(title="Verdicts par type de document", yaxis_title="Documents")),
                   width="stretch")

    a, b = st.columns(2)
    cnt = t.type.value_counts()
    fig = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=.6,
                           marker=dict(colors=[core.PALETTE["violet"], core.PALETTE["cyan"], core.PALETTE["night"]])))
    a.plotly_chart(core.plotly_layout(fig.update_layout(title="Répartition par type de document")), width="stretch")
    cat = core.q(conn, "SELECT category, axis, count(*) AS n FROM finding WHERE axis!='complexite' GROUP BY 1, 2")
    if not cat.empty:
        cat["catégorie"] = cat.category.map(core.CATEGORY_LABEL)
        cat["axe"] = cat.axis.map(core.AXIS_LABEL)
        fig = px.bar(cat.sort_values("n"), x="n", y="catégorie", color="axe", orientation="h",
                     labels={"n": "Constats", "catégorie": ""})
        b.plotly_chart(core.plotly_layout(fig.update_layout(title="Constats par catégorie"), 360), width="stretch")

    org = core.q(conn, "SELECT coalesce(o.company_name, d.file_name) AS organisation, r.total_emissions_tco2e AS total, "
                       "r.scope_1_emissions AS s1, r.scope_2_emissions AS s2, r.scope_3_emissions AS s3 FROM report r "
                       "JOIN document d ON d.id=r.document_id LEFT JOIN organization o ON o.id=d.organization_id")
    by_org = analysed.assign(organisation=analysed.company_name.fillna(analysed.file_name))
    a, b = st.columns(2)
    if by_org.score.notna().any():
        g = by_org.dropna(subset=["score"]).groupby("organisation").score.max().sort_values()
        fig = px.bar(x=g.values, y=g.index, orientation="h", labels={"x": "Score max /100", "y": ""},
                     color_discrete_sequence=[core.PALETTE["violet"]])
        a.plotly_chart(core.plotly_layout(fig.update_layout(title="Comparaison des organisations (score de toxicité)")),
                       width="stretch")
    em = org.dropna(subset=["total", "s1", "s2", "s3"], how="all")
    if not em.empty:
        m = em.melt("organisation", ["s1", "s2", "s3", "total"], var_name="périmètre", value_name="tCO2e").dropna()
        m["périmètre"] = m["périmètre"].map({"s1": "Scope 1", "s2": "Scope 2", "s3": "Scope 3", "total": "Total"})
        fig = px.bar(m, x="organisation", y="tCO2e", color="périmètre", barmode="group")
        b.plotly_chart(core.plotly_layout(fig.update_layout(title="Émissions déclarées (valeurs prouvées)")),
                       width="stretch")
