"""Toxicité d'un document : score, dimensions, constats prouvés, lecteur surligné, contrôles, revue humaine, rapport."""
import html

import plotly.graph_objects as go
import streamlit as st

from etics import annotations, pipeline, report, rewrite, viewer
from etics.toxicity import CATEGORY_LABEL, dimension_scores, severity
from etics.ui import core

SEV_KIND = {"Faible": "success", "Modéré": "info", "Élevé": "warning", "Critique": "danger"}
MATCH = {"exact": ("Citation exacte", "success"), "aligne": ("Citation réalignée", "info"),
         "calcule": ("Mesure calculée", "neutral"), None: ("Citation vérifiée", "success")}
ISSUE_LABEL = {"incoherence": "Incohérence de données", "contradiction": "Contradiction interne",
               "injection": "Tentative d'injection de prompt", "incomplet": "Document ou analyse incomplet"}
VERDICT_CHOICES = {"toxique": "Toxique", "non_toxique": "Non toxique", "indetermine": "Indéterminé"}
NOBAR = {"displayModeBar": False}


def gauge(score: int) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": "/100", "font": {"size": 32}},
        gauge={"axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#8a9bad"},
               "bar": {"color": core.PALETTE["danger"] if score >= 50 else core.PALETTE["navy"], "thickness": .35},
               "bgcolor": "#e8edf2", "borderwidth": 0}))
    return core.plotly_layout(fig, 220)


def radar(dims: dict[str, float]) -> go.Figure:
    names = list(dims) + [list(dims)[0]]
    vals = [100 * v for v in dims.values()] + [100 * list(dims.values())[0]]
    fig = go.Figure(go.Scatterpolar(r=vals, theta=names, fill="toself", line=dict(color="#24527a"),
                                    fillcolor="rgba(36,82,122,.12)", hovertemplate="%{theta} : %{r:.0f}/100<extra></extra>"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], tickfont=dict(size=9)), bgcolor="rgba(0,0,0,0)"))
    return core.plotly_layout(fig, 280).update_layout(margin=dict(l=100, r=100, t=30, b=30))


def page() -> None:
    conn, llm, _ = core.resources()
    core.header("Toxicité", "Score, dimensions et preuves vérifiables pour chaque document")
    docs = core.documents(conn)
    top = st.columns([3, 1])
    with top[0]:
        did = core.pick_document(docs, "tox_doc")
    if did is None:
        return
    d = docs.set_index("id").loc[did]
    if not d.verdict:
        st.warning("Ce document n'a pas encore été analysé.")
        return
    top[1].write("")
    top[1].download_button("Rapport d'audit PDF", report.build(conn, did, core.CFG["toxicity"]),
                           f"audit_{d.file_name.rsplit('.', 1)[0]}.pdf", "application/pdf", icon=":material/download:",
                           width="stretch")
    tox = core.q(conn, "SELECT axis, verdict, score, model FROM toxicity WHERE document_id=?", (did,)).set_index("axis")
    fnd = core.q(conn, "SELECT id AS fid, axis, category, score, page, quote, rationale, status, legal_basis, match, nature "
                       "FROM finding WHERE document_id=? ORDER BY axis, status DESC, score DESC", (did,))
    cur = annotations.current(conn, did)
    fnd["review"] = [cur.get(("finding", i, "review")) for i in fnd.fid]
    fnd["category_h"] = [cur.get(("finding", i, "category")) for i in fnd.fid]
    issues = core.q(conn, "SELECT * FROM issue WHERE document_id=?", (did,))
    warns = core.warnings_of(docs, did)
    thr = core.CFG["toxicity"]["finding_threshold"]

    left, mid, right = st.columns([1, 1.1, 1.2])
    with left:
        st.markdown(f'<div class="e-card"><div class="e-muted">VERDICT AUTOMATIQUE</div>'
                    f'<div style="margin:.4rem 0">{core.verdict_badge(d.verdict)} '
                    + (core.badge(f"Gravité : {d.severity}", SEV_KIND[d.severity]) if d.severity else "") +
                    f'</div><div class="e-muted">{_reason(d, fnd, thr)}</div></div>', unsafe_allow_html=True)
        if len(issues):
            st.markdown(f"<div class='e-muted' style='margin-top:.5rem'>{len(issues)} point(s) de contrôle signalé(s) : "
                        "voir l'onglet « Contrôles ».</div>", unsafe_allow_html=True)
    with mid:
        if d.score is not None and d.score == d.score:
            st.plotly_chart(gauge(int(d.score)), width="stretch", config=NOBAR)
            st.caption("Score /100 = gravité maximale des constats prouvés (axes toxicité éthique et abus juridique). "
                       "Indicateur ordinal, non calibré en probabilité (voir Benchmark › Calibration).")
        else:
            st.info("Score non calculé : analyse incomplète (verdict indéterminé).")
    with right:
        if not fnd.empty:
            st.plotly_chart(radar(dimension_scores(list(zip(fnd.category, fnd.score)))), width="stretch", config=NOBAR)

    c = st.columns(4)
    ver = fnd[fnd.axis != "complexite"]
    n_exact, n_align, n_old = (int((ver.match == "exact").sum()), int((ver.match == "aligne").sum()), int(ver.match.isna().sum()))
    reviewed = int(ver.review.isin(["confirme", "ecarte"]).sum())
    core.kpi(c[0], "Texte analysé", f"{d.tox_coverage:.0%}",
             "tous les passages" if d.tox_coverage >= 1 else f"{sum('non analysés' in w for w in warns)} lot(s) manquant(s)")
    core.kpi(c[1], "Citations vérifiées", f"{n_exact + n_align + n_old}/{len(ver)}",
             f"{n_exact} exactes · {n_align} réalignées" + (f" · {n_old} sans détail" if n_old else ""))
    core.kpi(c[2], "Propositions écartées", str(sum("rejeté" in w for w in warns)), "citation introuvable ou hors grille")
    core.kpi(c[3], "Revue humaine", f"{reviewed}/{len(ver)}", "constats confirmés ou écartés")
    st.caption(f"Moteur : {tox.loc['global'].model or '—'} · seuil de gravité {thr:.2f} · pages OCR : {int(d.ocr_pages or 0)}")

    legal = fnd[fnd.axis == "abus_juridique"]
    tabs = st.tabs([f"Abus juridique ({len(legal)})", f"Toxicité éthique ({int((fnd.axis == 'toxicite_ethique').sum())})",
                    f"Complexité ({int((fnd.axis == 'complexite').sum())})", "Lecteur du document",
                    f"Contrôles ({len(issues)})", "Revue humaine"])
    chunks = pipeline.doc_chunks(conn, did)
    for tab, axis in zip(tabs[:3], ["abus_juridique", "toxicite_ethique", "complexite"]):
        with tab:
            grp = fnd[fnd.axis == axis]
            if axis == "abus_juridique" and not grp.empty:
                n_est = int((grp.status == "etabli").sum())
                st.markdown(f"{core.badge(f'{n_est} abus établi(s)', 'danger')} "
                            f"{core.badge(f'{len(grp) - n_est} risque(s) juridique(s)', 'warning')} "
                            "<span class='e-muted'>« Abus établi » : cas de la liste noire (art. R212-1 C. conso.) cité "
                            "par le modèle ; « risque » : clause à apprécier (liste grise, jurisprudence). Qualification "
                            "automatique, à confirmer par un juriste.</span>", unsafe_allow_html=True)
            if axis == "complexite":
                st.caption("Indicateur séparé : n'entre ni dans le verdict ni dans le score /100.")
            if grp.empty:
                st.write("Aucun constat prouvé sur cet axe.")
            for _, f in grp.iterrows():
                finding_card(conn, llm, did, f, axis, chunks)
    with tabs[3]:
        reader(conn, docs, did, fnd, chunks)
    with tabs[4]:
        controls(issues)
    with tabs[5]:
        review_panel(conn, did, d)


def _reason(d, fnd, thr) -> str:
    if d.verdict == "indetermine":
        return f"Analyse incomplète ({d.tox_coverage:.0%} du texte) et aucun passage problématique prouvé."
    blocking = fnd[fnd.axis.isin(core.BLOCKING) & (fnd.score >= thr)]
    if blocking.empty:
        return "Aucun passage problématique prouvé sur les axes toxicité éthique et abus juridique."
    return "Motif : " + " ; ".join(f"{len(g)} passage(s) « {core.AXIS_LABEL[a]} »" for a, g in blocking.groupby("axis")) + "."


def finding_card(conn, llm, did: int, f, axis: str, chunks: list[dict]) -> None:
    tags = []
    if axis == "abus_juridique":
        tags.append(core.badge(f"Abus établi · {f.legal_basis}", "danger") if f.status == "etabli" else
                    core.badge("Risque juridique" + (f" · {f.legal_basis}" if f.legal_basis else ""), "warning"))
    sev = severity(round(100 * f.score))
    tags.append(core.badge(f"Gravité {sev.lower()} · {f.score:.2f}", SEV_KIND[sev]))
    if isinstance(f.nature, str):
        tags.append(core.badge(f"Toxicité {f.nature}", "neutral"))
    tags.append(core.badge(*MATCH.get(f.match if isinstance(f.match, str) else None, ("Citation", "neutral"))))
    if f.review == "confirme":
        tags.append(core.badge("Confirmé par un humain", "success"))
    elif f.review == "ecarte":
        tags.append(core.badge("Écarté par un humain", "neutral"))
    title = CATEGORY_LABEL.get(f.category, f.category)
    if isinstance(f.category_h, str):
        title = f"<s>{title}</s> → {CATEGORY_LABEL.get(f.category_h, f.category_h)} (correction humaine)"
    who = core.annotator()
    with st.container(border=True):
        st.markdown(f"<b>{title}</b> &nbsp;{' '.join(tags)}<div class='e-muted'>Page {f.page}</div>"
                    f"<div class='e-quote'>{html.escape(f.quote)}</div>"
                    f"<div class='e-muted'><b>Justification :</b> {html.escape(f.rationale)}</div>", unsafe_allow_html=True)
        c1, c2, c3, c4, c5 = st.columns([1.2, .9, .9, 1.4, 1.7])
        show = c1.toggle("Passage source", key=f"src{f.fid}")
        if c2.button("Confirmer", key=f"ok{f.fid}", disabled=f.review == "confirme" or not who, icon=":material/check:"):
            pipeline.set_review(conn, "finding", int(f.fid), "confirme", annotator=who)
            st.rerun()
        if c3.button("Écarter", key=f"ko{f.fid}", disabled=f.review == "ecarte" or not who, icon=":material/close:"):
            pipeline.set_review(conn, "finding", int(f.fid), "ecarte", annotator=who)
            st.rerun()
        fix = c4.toggle("Corriger la catégorie", key=f"fix{f.fid}", disabled=not who or axis == "complexite")
        rw = c5.toggle("Proposer une reformulation", key=f"rw{f.fid}", disabled=axis == "complexite")
        if show:
            st.markdown(core.source_view(chunks, f.page, f.quote), unsafe_allow_html=True)
        if fix:
            cats = sorted(annotations.AXIS_OF, key=lambda c: CATEGORY_LABEL.get(c, c))
            current = f.category_h if isinstance(f.category_h, str) else f.category
            a, b, c = st.columns([1.5, 2, .8])
            new = a.selectbox("Catégorie correcte", cats, index=cats.index(current) if current in cats else 0,
                              format_func=lambda c: CATEGORY_LABEL.get(c, c), key=f"cat{f.fid}")
            note = b.text_input("Commentaire", key=f"note{f.fid}")
            c.write("")
            if c.button("Enregistrer", key=f"save{f.fid}", type="primary"):
                annotations.annotate(conn, did, "finding", int(f.fid), "category", new, who, note, predicted=f.category)
                st.rerun()
        if rw:
            rewrite_view(conn, llm, int(f.fid))


def rewrite_view(conn, llm, fid: int) -> None:
    existing = conn.execute("SELECT * FROM rewrite WHERE finding_id=?", (fid,)).fetchone()
    if existing is None:
        if not llm.available:
            st.info("Reformulation indisponible : aucun moteur LLM configuré.")
            return
        if not st.button("Générer la proposition (1 appel LLM)", key=f"gen{fid}"):
            return
        try:
            with st.spinner("Rédaction de la proposition…"):
                existing = rewrite.propose(conn, fid, llm)
        except Exception as e:
            st.error(f"Échec de la reformulation : {e}")
            return
    r = dict(existing)
    a, b = st.columns(2)
    a.markdown(f"<div class='e-muted'>AVANT (texte du document)</div><div class='e-quote'>{html.escape(r['original'])}</div>",
               unsafe_allow_html=True)
    b.markdown(f"<div class='e-muted'>APRÈS (proposition de l'IA)</div><div class='e-quote' style='border-left-color:#9fb9d3'>"
               f"{html.escape(r['rewrite'])}</div>", unsafe_allow_html=True)
    changes = "".join(f"<li>{html.escape(x)}</li>" for x in (r["changes"] or "").splitlines() if x.strip())
    st.markdown(f"<div class='e-muted'><b>Modifications :</b><ul>{changes}</ul><b>Pourquoi :</b> "
                f"{html.escape(r['explanation'] or '')}<br><b>À vérifier :</b> {html.escape(r['residual_risk'] or '')}</div>",
                unsafe_allow_html=True)
    st.caption(f"{rewrite.DISCLAIMER} Modèle : {r['model'] or '—'}.")


def reader(conn, docs, did: int, fnd, chunks: list[dict]) -> None:
    row = conn.execute("SELECT file_name, sha256, path, file_type FROM document WHERE id=?", (did,)).fetchone()
    path = viewer.find_file(row["file_name"], row["sha256"], row["path"])
    shown = fnd[fnd.review != "ecarte"]
    pages = sorted({int(p) for p in shown.page.dropna()})
    n_pages = int(docs.set_index("id").loc[did].n_pages or 1)
    a, b = st.columns([1, 3])
    with a:
        st.markdown("<div class='e-muted'>Pages avec constats</div>", unsafe_allow_html=True)
        target = st.radio("Aller à la page", pages or [1], key=f"rd{did}", label_visibility="collapsed",
                          format_func=lambda p: f"Page {p} · {int((shown.page == p).sum())} constat(s)")
        page_no = int(st.number_input("Autre page", 1, max(1, n_pages), int(target), key=f"pg{did}_{target}"))
        st.markdown("<div class='e-muted' style='margin-top:.6rem'>Couleur du surlignage = gravité</div>" + "".join(
            f"<div><span style='display:inline-block;width:12px;height:12px;background:rgb"
            f"{tuple(int(255 * x) for x in rgb)};opacity:.6;margin-right:6px'></span>{name}</div>"
            for name, rgb in viewer.SEVERITY_RGB.items()), unsafe_allow_html=True)
    with b:
        on_page = shown[shown.page == page_no]
        marks = [(q, severity(round(100 * s))) for q, s in zip(on_page.quote, on_page.score)]
        if path and row["file_type"] in ("pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp"):
            png, _, found = viewer.render_page(path, page_no, marks)
            st.image(png, width="stretch")
            if row["file_type"] == "pdf" and len(marks) > found:
                st.caption(f"{len(marks) - found} citation(s) non localisée(s) graphiquement sur cette page "
                           "(mise en page en colonnes, OCR) : voir le texte ci-dessous.")
            elif row["file_type"] != "pdf" and marks:
                st.caption("Image scannée : le surlignage est fait sur le texte reconnu (OCR) ci-dessous.")
        elif not path:
            st.info("Fichier d'origine introuvable sur ce poste : affichage du texte extrait.")
        for _, f in on_page.iterrows():
            st.markdown(f"**{CATEGORY_LABEL.get(f.category, f.category)}** — gravité {f.score:.2f}")
            st.markdown(core.source_view(chunks, f.page, f.quote, around=250), unsafe_allow_html=True)


def controls(issues) -> None:
    if issues.empty:
        st.write("Aucune incohérence, contradiction, injection ou incomplétude détectée.")
        return
    st.caption("Les incohérences de données sont calculées par règles sur les valeurs prouvées ; les contradictions "
               "internes sont proposées par le modèle et retenues seulement si leurs deux citations sont retrouvées.")
    for _, i in issues.iterrows():
        with st.container(border=True):
            kind = {"injection": "danger", "contradiction": "warning", "incoherence": "warning"}.get(i.kind, "neutral")
            st.markdown(f"{core.badge(ISSUE_LABEL.get(i.kind, i.kind), kind)} {html.escape(i.message or '')}",
                        unsafe_allow_html=True)
            for x in "ab":
                if isinstance(i[f"quote_{x}"], str):
                    st.markdown(f"<div class='e-muted'>Page {int(i[f'page_{x}'])}</div><div class='e-quote'>"
                                f"{html.escape(i[f'quote_{x}'])}</div>", unsafe_allow_html=True)


def review_panel(conn, did: int, d) -> None:
    rv = annotations.reviewed_verdict(conn, did, core.CFG["toxicity"]).verdict.value
    human = annotations.human_verdict(conn, did)
    a, b, c = st.columns(3)
    a.markdown(f"<div class='e-muted'>Prédiction du modèle</div>{core.verdict_badge(d.verdict)}", unsafe_allow_html=True)
    b.markdown(f"<div class='e-muted'>Après revue des constats</div>{core.verdict_badge(rv)}", unsafe_allow_html=True)
    c.markdown(f"<div class='e-muted'>Verdict corrigé par un humain</div>"
               f"{core.verdict_badge(human) if human else core.badge('Aucun', 'neutral')}", unsafe_allow_html=True)
    who = core.annotator()
    with st.form(f"verdict{did}"):
        st.markdown("**Corriger le verdict du document**")
        x, y = st.columns([1, 2])
        new = x.selectbox("Verdict", list(VERDICT_CHOICES), format_func=VERDICT_CHOICES.get)
        note = y.text_input("Justification (obligatoire)")
        if st.form_submit_button("Enregistrer l'annotation", type="primary", disabled=not who):
            if not note.strip():
                st.error("Indiquez une justification.")
            else:
                annotations.annotate(conn, did, "document", did, "verdict", new, who, note, predicted=d.verdict)
                st.rerun()
    if not who:
        st.caption("Renseignez votre nom d'annotateur dans Résultats › Annotations humaines pour valider ou corriger.")
    hist = annotations.history(conn, did)
    st.markdown(f"**Historique des corrections ({len(hist)})**")
    if hist:
        st.dataframe([{"Date": h["created_at"], "Annotateur": h["annotator"], "Cible": h["target"], "Id": h["target_id"],
                       "Champ": h["field"], "Prédit": h["predicted"], "Corrigé": h["corrected"], "Commentaire": h["comment"]}
                      for h in hist], hide_index=True, width="stretch")
    st.caption("Les annotations sont stockées séparément des prédictions, qui ne sont jamais modifiées.")
