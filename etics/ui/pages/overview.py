"""Accueil et dashboard analytique (aucune statistique sans document analysé)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from etics.ui import core


def home() -> None:
    conn, _, _ = core.resources()
    docs = core.documents(conn)
    core.header("Accueil", "Analyse documentaire et contrôle éthique")
    st.markdown("ETICS transforme des documents non structurés (contrats, rapports, messages, scans) en données "
                "structurées et évalue leur toxicité sur trois axes : toxicité éthique, abus juridique et complexité. "
                "Chaque résultat est relié à une citation vérifiée dans le document source. Les fonctionnalités sont "
                "accessibles depuis la barre de navigation.")
    if st.button("Importer un document", type="primary"):
        go_to("analyse")
    if docs.empty:
        st.info("Aucun document analysé pour l'instant : utilisez Documents › Analyse documentaire.")
        return
    analysed = docs[docs.verdict.notna()]
    comp = docs.completeness.dropna()
    st.subheader("Statistiques")
    lines = [f"Documents importés : **{len(docs)}** ({int(docs.n_pages.fillna(0).sum())} pages, dont "
             f"{int(docs.ocr_pages.fillna(0).sum())} lues par OCR)."]
    if not analysed.empty:
        n_tox = int((analysed.verdict == "toxique").sum())
        lines += [f"Documents jugés toxiques : **{n_tox}** sur {len(analysed)} analysés ({n_tox / len(analysed):.0%}).",
                  f"Part moyenne du texte analysée : **{analysed.tox_coverage.mean():.0%}**."]
    if not comp.empty:
        lines.append(f"Complétude moyenne de l'extraction : **{comp.mean():.0%}** des champs applicables prouvés.")
    st.markdown("\n".join(f"- {x}" for x in lines))
    st.subheader("Derniers documents analysés")
    recent = docs.head(15)
    st.dataframe(core.color_verdicts(pd.DataFrame({
        "Document": recent.file_name, "Type": recent.doc_type.map(core.TYPE_LABEL), "Pages": recent.n_pages,
        "Langue": recent.language, "Verdict": recent.verdict.map(lambda v: core.VERDICT.get(v, ("Non analysé",))[0]),
        "Score /100": recent.score, "Gravité": recent.severity, "Ajouté le": recent.created_at})),
        hide_index=True, width="stretch", column_config={"Score /100": st.column_config.NumberColumn(format="%d")})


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
                           marker=dict(colors=[core.PALETTE["navy"], core.PALETTE["slate"], core.PALETTE["grey"]])))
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
                     color_discrete_sequence=[core.PALETTE["navy"]])
        a.plotly_chart(core.plotly_layout(fig.update_layout(title="Comparaison des organisations (score de toxicité)")),
                       width="stretch")
    em = org.dropna(subset=["total", "s1", "s2", "s3"], how="all")
    if not em.empty:
        m = em.melt("organisation", ["s1", "s2", "s3", "total"], var_name="périmètre", value_name="tCO2e").dropna()
        m["périmètre"] = m["périmètre"].map({"s1": "Scope 1", "s2": "Scope 2", "s3": "Scope 3", "total": "Total"})
        fig = px.bar(m, x="organisation", y="tCO2e", color="périmètre", barmode="group")
        b.plotly_chart(core.plotly_layout(fig.update_layout(title="Émissions déclarées (valeurs prouvées)")),
                       width="stretch")

    st.subheader("Distributions et évolutions")
    t = t.assign(Verdict=t.v, Pages=t.n_pages.fillna(1), Complétude=100 * t.completeness)
    a, b = st.columns(2)
    sc = t.dropna(subset=["score"])
    if not sc.empty:
        fig = px.box(sc, x="type", y="score", points="all", hover_name="file_name",
                     labels={"type": "Type", "score": "Score de toxicité /100"}, color_discrete_sequence=[core.PALETTE["navy"]])
        a.plotly_chart(core.plotly_layout(fig.update_layout(title="Score par type de document (boîtes à moustaches)",
                                                            yaxis_range=[-5, 105])), width="stretch")
        pts = sc.dropna(subset=["Complétude"])
        if not pts.empty:
            fig = px.scatter(pts, x="Complétude", y="score", color="Verdict", size="Pages", hover_name="file_name",
                             color_discrete_map=core.VERDICT_COLOR,
                             labels={"Complétude": "Complétude de l'extraction (%)", "score": "Score de toxicité /100"})
            b.plotly_chart(core.plotly_layout(fig.update_layout(title="Complétude et score (taille = nombre de pages)")),
                           width="stretch")
    a, b = st.columns(2)
    when = t.assign(date=pd.to_datetime(t.created_at, errors="coerce")).dropna(subset=["date"]).sort_values("date")
    if not when.empty:
        when = when.assign(Documents=when.groupby("Verdict").cumcount() + 1)
        fig = px.line(when, x="date", y="Documents", color="Verdict", markers=True, line_shape="hv",
                      color_discrete_map=core.VERDICT_COLOR, hover_name="file_name", labels={"date": "Date d'analyse"})
        a.plotly_chart(core.plotly_layout(fig.update_layout(title="Documents analysés (cumul par verdict)")), width="stretch")
    yr = core.q(conn, "SELECT coalesce(o.company_name, d.file_name) AS organisation, r.report_year AS année, "
                      "r.total_emissions_tco2e AS total FROM report r JOIN document d ON d.id=r.document_id "
                      "LEFT JOIN organization o ON o.id=d.organization_id WHERE r.report_year IS NOT NULL "
                      "AND r.total_emissions_tco2e IS NOT NULL ORDER BY 2")
    if not yr.empty:
        fig = px.line(yr, x="année", y="total", color="organisation", markers=True, log_y=True,
                      labels={"total": "Émissions totales (tCO2e, échelle log)", "année": "Année du rapport"})
        fig.update_xaxes(dtick=1, tickformat="d")
        b.plotly_chart(core.plotly_layout(fig.update_layout(title="Émissions déclarées par année (valeurs prouvées)")),
                       width="stretch")
    else:
        b.caption("Courbe des émissions par année : aucune paire (année du rapport, émissions totales) prouvée en base.")
