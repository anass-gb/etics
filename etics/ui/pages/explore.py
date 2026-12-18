"""Exploration : clusters de documents (K-Means sur embeddings, PCA 2D) et graphe organisations – documents – catégories."""
import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from etics import analytics
from etics.ui import core


def page() -> None:
    conn, _, _ = core.resources()
    core.header("Clustering et graphe", "Regroupement des documents par similarité sémantique et relations entre entités")
    docs = core.documents(conn)
    ids, vecs = analytics.doc_vectors(conn)
    t1, t2 = st.tabs(["Clusters de documents", "Graphe des relations"])
    with t1:
        if len(ids) < 3:
            st.info("Au moins trois documents indexés sont nécessaires pour le clustering.")
        else:
            clusters(docs, ids, vecs)
    with t2:
        relations(conn)


def clusters(docs: pd.DataFrame, ids: list[int], vecs) -> None:
    res = analytics.cluster(vecs)
    d = docs.set_index("id").reindex(ids)
    view = pd.DataFrame({"Document": d.file_name.values, "Type": d.doc_type.map(core.TYPE_LABEL).values,
                         "Verdict": d.verdict.map(lambda v: core.VERDICT.get(v, ("Non analysé",))[0]).values,
                         "Score /100": d.score.values, "Cluster": [f"C{c + 1}" for c in res["labels"]],
                         "x": [c[0] for c in res["coords"]], "y": [c[1] for c in res["coords"]]})
    ev = res["explained_variance"]
    st.markdown(f"K-Means sur la moyenne des embeddings des passages de chaque document ({len(ids)} documents). "
                f"Nombre de clusters retenu : **k = {res['k']}** (silhouette cosinus maximale : **{res['silhouette']:.3f}**). "
                f"La projection PCA conserve {sum(ev):.0%} de la variance ({ev[0]:.0%} + {ev[1]:.0%}).")
    a, b = st.columns([2, 1])
    fig = px.scatter(view, x="x", y="y", color="Cluster", symbol="Verdict", hover_name="Document",
                     hover_data={"Type": True, "Score /100": True, "x": False, "y": False},
                     labels={"x": "Composante principale 1", "y": "Composante principale 2"})
    fig.update_traces(marker_size=12)
    a.plotly_chart(core.plotly_layout(fig.update_layout(title="Projection PCA des documents"), 440), width="stretch")
    sw = pd.DataFrame(res["sweep"])
    fig = px.line(sw, x="k", y="silhouette", markers=True, labels={"silhouette": "Silhouette (cosinus)"})
    fig.add_vline(x=res["k"], line_dash="dot", line_color=core.PALETTE["grey"])
    b.plotly_chart(core.plotly_layout(fig.update_layout(title="Choix de k"), 440), width="stretch")
    st.dataframe(core.color_verdicts(view.drop(columns=["x", "y"]).sort_values(["Cluster", "Document"])),
                 hide_index=True, width="stretch", column_config={"Score /100": st.column_config.NumberColumn(format="%d")})
    comp = pd.crosstab(view.Cluster, view.Type)
    st.caption("Composition des clusters par type de document : " + " ; ".join(
        f"{c} = " + ", ".join(f"{t} {n}" for t, n in row.items() if n) for c, row in comp.iterrows())
        + ". Le clustering est descriptif : avec peu de documents, la silhouette est instable.")


def relations(conn) -> None:
    nodes, edges = analytics.graph(conn)
    if not edges:
        st.info("Aucune relation : analysez des documents liés à une organisation ou comportant des constats.")
        return
    # Disposition en trois colonnes (organisations | documents | catégories) : lisible sans bibliothèque de graphes.
    col = {"organisation": 0, "document": 1, "categorie": 2}
    pos = {}
    for kind, x in col.items():
        group = sorted((n for n in nodes if n["kind"] == kind), key=lambda n: n["label"])
        for i, n in enumerate(group):
            pos[n["id"]] = (x, 1 - (i + .5) / max(1, len(group)))
    fig = go.Figure()
    wmax = max(e["weight"] for e in edges)
    for e in edges:
        (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(width=1 + 3 * e["weight"] / wmax, color="#b8cbe0")))
    names = {"organisation": "Organisations", "document": "Documents", "categorie": "Catégories de constats"}
    colors = {"organisation": core.PALETTE["slate"], "document": core.PALETTE["navy"], "categorie": core.PALETTE["danger"]}
    degree = {n["id"]: sum(e["weight"] for e in edges if n["id"] in (e["source"], e["target"])) for n in nodes}
    for kind in col:
        group = [n for n in nodes if n["kind"] == kind]
        labels = [core.CATEGORY_LABEL.get(n["label"], n["label"]) if kind == "categorie" else n["label"] for n in group]
        fig.add_trace(go.Scatter(
            x=[pos[n["id"]][0] for n in group], y=[pos[n["id"]][1] for n in group], mode="markers+text",
            name=names[kind], text=labels, textposition="middle left" if kind == "organisation" else "middle right",
            marker=dict(size=[8 + 3 * math.sqrt(degree[n["id"]]) for n in group], color=colors[kind]),
            hovertemplate="%{text}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[-.8, 2.9])
    fig.update_yaxes(visible=False)
    st.plotly_chart(core.plotly_layout(fig, max(420, 22 * max(len([n for n in nodes if n["kind"] == k]) for k in col))),
                    width="stretch")
    st.caption("Épaisseur d'un lien document–catégorie = nombre de constats prouvés (complexité exclue). "
               "Taille d'un nœud = somme des liens. Les documents sans organisation identifiée n'ont pas de lien à gauche.")
    shared = pd.DataFrame([{"Catégorie": core.CATEGORY_LABEL.get(n["label"], n["label"]),
                            "Documents concernés": sum(1 for e in edges if e["target"] == n["id"]),
                            "Constats": sum(e["weight"] for e in edges if e["target"] == n["id"])}
                           for n in nodes if n["kind"] == "categorie"]).sort_values("Documents concernés", ascending=False)
    st.dataframe(shared, hide_index=True, width="stretch")
