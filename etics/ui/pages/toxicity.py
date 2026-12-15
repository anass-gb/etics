"""Toxicité d'un document : score /100, jauge, radar des dimensions, constats prouvés et revue humaine."""
import html

import plotly.graph_objects as go
import streamlit as st

from etics import pipeline
from etics.toxicity import dimension_scores, severity
from etics.ui import core

SEV_KIND = {"Faible": "success", "Modéré": "info", "Élevé": "warning", "Critique": "danger"}
MATCH = {"exact": ("Citation exacte", "success"), "aligne": ("Citation réalignée", "info"),
         "calcule": ("Mesure calculée", "neutral"), None: ("Citation vérifiée", "success")}


def gauge(score: int) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": "/100", "font": {"size": 34}},
        gauge={"axis": {"range": [0, 100], "tickwidth": 1}, "bar": {"color": "#7c3aed", "thickness": .18},
               "steps": [{"range": [0, 30], "color": "#bbf7d0"}, {"range": [30, 50], "color": "#a5f3fc"},
                         {"range": [50, 80], "color": "#fde68a"}, {"range": [80, 100], "color": "#fecaca"}],
               "threshold": {"line": {"color": "#7c3aed", "width": 3}, "value": 100 * core.CFG["toxicity"]["finding_threshold"]}}))
    return core.plotly_layout(fig, 230)


def radar(dims: dict[str, float]) -> go.Figure:
    names = list(dims) + [list(dims)[0]]
    vals = [100 * v for v in dims.values()] + [100 * list(dims.values())[0]]
    fig = go.Figure(go.Scatterpolar(r=vals, theta=names, fill="toself", line=dict(color="#7c3aed"),
                                    fillcolor="rgba(124,58,237,.18)", hovertemplate="%{theta} : %{r:.0f}/100<extra></extra>"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], tickfont=dict(size=9)), bgcolor="rgba(0,0,0,0)"))
    return core.plotly_layout(fig, 300).update_layout(margin=dict(l=70, r=70, t=30, b=30))


def page() -> None:
    conn, _, _ = core.resources()
    core.header("Toxicité", "Score, dimensions et preuves vérifiables pour chaque document")
    docs = core.documents(conn)
    did = core.pick_document(docs, "tox_doc")
    if did is None:
        return
    d = docs.set_index("id").loc[did]
    if not d.verdict:
        st.warning("Ce document n'a pas encore été analysé.")
        return
    tox = core.q(conn, "SELECT axis, verdict, score, model FROM toxicity WHERE document_id=?", (did,)).set_index("axis")
    fnd = core.q(conn, "SELECT rowid AS fid, axis, category, score, page, quote, rationale, status, legal_basis, match, "
                       "review FROM finding WHERE document_id=? ORDER BY axis, status DESC, score DESC", (did,))
    warns = core.warnings_of(docs, did)
    thr = core.CFG["toxicity"]["finding_threshold"]

    left, mid, right = st.columns([1, 1.15, 1.1])
    with left:
        st.markdown(f'<div class="e-card"><div class="e-muted">VERDICT GLOBAL</div>'
                    f'<div style="margin:.4rem 0">{core.verdict_badge(d.verdict)} '
                    + (core.badge(f"Gravité : {d.severity}", SEV_KIND[d.severity]) if d.severity else "") +
                    f'</div><div class="e-muted">{_reason(d, fnd, thr)}</div></div>', unsafe_allow_html=True)
    with mid:
        if d.score is not None and d.score == d.score:
            st.plotly_chart(gauge(int(d.score)), width="stretch")
            st.caption("Score /100 = gravité maximale parmi les constats prouvés (toxicité éthique, abus juridique).")
        else:
            st.info("Score non calculé : analyse incomplète (verdict indéterminé).")
    with right:
        if not fnd.empty:
            st.plotly_chart(radar(dimension_scores(list(zip(fnd.category, fnd.score)))), width="stretch")

    c = st.columns(4)
    ver = fnd[fnd.axis != "complexite"]
    n_exact, n_align, n_old = (int((ver.match == "exact").sum()), int((ver.match == "aligne").sum()),
                               int(ver.match.isna().sum()))
    reviewed = int(ver.review.isin(["confirme", "ecarte"]).sum())
    core.kpi(c[0], "Texte analysé", f"{d.tox_coverage:.0%}",
             "tous les passages" if d.tox_coverage >= 1 else f"{sum('non analysés' in w for w in warns)} lot(s) manquant(s)")
    core.kpi(c[1], "Citations vérifiées", f"{n_exact + n_align + n_old}/{len(ver)}",
             f"{n_exact} exactes · {n_align} réalignées" + (f" · {n_old} sans détail" if n_old else ""))
    core.kpi(c[2], "Propositions écartées", str(sum("constat rejeté" in w for w in warns)), "citation introuvable ou hors grille")
    core.kpi(c[3], "Revue humaine", f"{reviewed}/{len(ver)}", "constats confirmés ou écartés")
    if reviewed:
        rv = pipeline.reviewed_verdict(conn, did, core.CFG["toxicity"])
        st.markdown(f"Verdict après revue humaine : {core.verdict_badge(rv.verdict.value)}", unsafe_allow_html=True)
    st.caption(f"Moteur : {tox.loc['global'].model or '—'} · seuil de gravité {thr:.2f} · pages OCR : {int(d.ocr_pages or 0)}")

    legal = fnd[fnd.axis == "abus_juridique"]
    tabs = st.tabs([f"Abus juridique ({len(legal)})", f"Toxicité éthique ({int((fnd.axis == 'toxicite_ethique').sum())})",
                    f"Complexité ({int((fnd.axis == 'complexite').sum())})"])
    chunks = pipeline.doc_chunks(conn, did)
    for tab, axis in zip(tabs, ["abus_juridique", "toxicite_ethique", "complexite"]):
        with tab:
            grp = fnd[fnd.axis == axis]
            if axis == "abus_juridique" and not grp.empty:
                n_est = int((grp.status == "etabli").sum())
                st.markdown(f"{core.badge(f'{n_est} abus établi(s)', 'danger')} "
                            f"{core.badge(f'{len(grp) - n_est} risque(s) juridique(s)', 'warning')} "
                            "<span class='e-muted'>« Abus établi » : cas de la liste noire (art. R212-1 C. conso.) cité par "
                            "le modèle ; « risque » : clause à apprécier (liste grise, jurisprudence). Qualification "
                            "automatique, à confirmer par un juriste.</span>", unsafe_allow_html=True)
            if axis == "complexite":
                st.caption("Indicateur séparé : n'entre pas dans le verdict ni dans le score /100.")
            if grp.empty:
                st.write("Aucun constat prouvé sur cet axe.")
            for _, f in grp.iterrows():
                finding_card(conn, f, axis, chunks)


def _reason(d, fnd, thr) -> str:
    if d.verdict == "indetermine":
        return f"Analyse incomplète ({d.tox_coverage:.0%} du texte) et aucun passage problématique prouvé."
    blocking = fnd[fnd.axis.isin(core.BLOCKING) & (fnd.score >= thr)]
    if blocking.empty:
        return "Aucun passage problématique prouvé sur les axes toxicité éthique et abus juridique."
    parts = [f"{len(g)} passage(s) « {core.AXIS_LABEL[a]} »" for a, g in blocking.groupby("axis")]
    return "Motif : " + " ; ".join(parts) + "."


def finding_card(conn, f, axis: str, chunks: list[dict]) -> None:
    tags = []
    if axis == "abus_juridique":
        tags.append(core.badge(f"Abus établi · {f.legal_basis}", "danger") if f.status == "etabli" else
                    core.badge("Risque juridique" + (f" · {f.legal_basis}" if f.legal_basis else ""), "warning"))
    sev = severity(round(100 * f.score))
    tags.append(core.badge(f"Gravité {sev.lower()} · {f.score:.2f}", SEV_KIND[sev]))
    tags.append(core.badge(*MATCH.get(f.match if isinstance(f.match, str) else None, ("Citation", "neutral"))))
    if f.review == "confirme":
        tags.append(core.badge("Confirmé", "success"))
    elif f.review == "ecarte":
        tags.append(core.badge("Écarté", "neutral"))
    with st.container(border=True):
        st.markdown(f"<b>{core.CATEGORY_LABEL.get(f.category, f.category)}</b> &nbsp;{' '.join(tags)}"
                    f"<div class='e-muted'>Page {f.page}</div><div class='e-quote'>{html.escape(f.quote)}</div>"
                    f"<div class='e-muted'><b>Justification :</b> {html.escape(f.rationale)}</div>", unsafe_allow_html=True)
        c1, c2, c3, _ = st.columns([1.4, .8, .8, 3])
        show = c1.toggle("Passage source", key=f"src{f.fid}")
        if c2.button("Confirmer", key=f"ok{f.fid}", disabled=f.review == "confirme", icon=":material/check:"):
            pipeline.set_review(conn, "finding", int(f.fid), "confirme")
            st.rerun()
        if c3.button("Écarter", key=f"ko{f.fid}", disabled=f.review == "ecarte", icon=":material/close:"):
            pipeline.set_review(conn, "finding", int(f.fid), "ecarte")
            st.rerun()
        if show:
            st.markdown(core.source_view(chunks, f.page, f.quote), unsafe_allow_html=True)
