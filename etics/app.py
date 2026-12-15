"""Interface ETICS : streamlit run etics/app.py"""
import html
import json
import re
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

st.set_page_config(page_title="ETICS — Analyse de documents", layout="wide")
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
CFG = load_config()
VERDICT_LABEL = {"toxique": "Toxique", "non_toxique": "Non toxique", "indetermine": "Indéterminé"}
BADGE = {"toxique": "danger", "non_toxique": "success", "indetermine": "warning"}


def source_view(chunks: list[dict], page, quote: str, around: int = 500) -> str:
    """Passage du document autour de la citation, citation surlignée (espaces et retours à la ligne tolérés)."""
    words = re.findall(r"\w+", quote)
    pattern = re.compile(r"\W+".join(re.escape(w) for w in words), re.I) if words else None
    for c in sorted(chunks, key=lambda c: c["page"] != page):
        m = pattern.search(c["text"]) if pattern else None
        if m:
            a, b = max(0, m.start() - around), min(len(c["text"]), m.end() + around)
            t = c["text"]
            body = (("… " if a else "") + html.escape(t[a:m.start()]) + "<mark>" + html.escape(t[m.start():m.end()])
                    + "</mark>" + html.escape(t[m.end():b]) + (" …" if b < len(t) else ""))
            return (f"<div class='etics-sub'>Page {c['page']} — texte extrait du document (passage n° {c['seq']})</div>"
                    f"<div class='quote' style='white-space:pre-wrap'>{body}</div>")
    return "<div class='etics-sub'>Passage non retrouvé dans l'index : retraiter le document.</div>"


def badge(text: str, kind: str = "neutral") -> str:
    return f'<span class="badge badge-{kind}">{text}</span>'


def card(label: str, value_html: str, note: str = "") -> str:
    return (f'<div class="card"><div class="label">{label}</div><div class="value">{value_html}</div>'
            f'<div class="etics-sub">{note}</div></div>')
CATEGORY_LABEL = {
    "limitation_responsabilite": "Limitation de responsabilité", "modification_unilaterale": "Modification unilatérale",
    "resiliation_unilaterale": "Résiliation unilatérale", "suppression_contenu": "Suppression de contenu",
    "loi_applicable": "Loi applicable", "juridiction": "Clause attributive de juridiction", "arbitrage": "Arbitrage",
    "acceptation_par_usage": "Acceptation par simple usage", "penalites_disproportionnees": "Pénalités disproportionnées",
    "renonciation_droits": "Renonciation à des droits", "autre_clause_abusive": "Autre clause abusive",
    "langage_toxique": "Langage toxique", "discrimination": "Discrimination",
    "exploitation_vulnerabilite": "Exploitation de la vulnérabilité", "donnees_personnelles": "Données personnelles",
    "desequilibre_consentement": "Déséquilibre du consentement", "communication_trompeuse": "Communication trompeuse",
    "lisibilite_faible": "Lisibilité faible",
}
AXIS_LABEL = {"toxicite_ethique": "Toxicité éthique", "abus_juridique": "Abus juridique", "complexite": "Complexité"}


@st.cache_resource(show_spinner="Chargement du modèle d’analyse…")
def resources():
    return db.connect(ROOT / CFG["db_path"]), LLM(ROOT / CFG["llm_cache_dir"]), Embedder(CFG["embedding_model"])


conn, llm, embed = resources()


def q(sql: str, params=()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


engine = ", ".join(f"{n} / {m}" for n, m, _ in llm.backends) or "non configuré"
st.markdown('<div class="etics-header"><h1>ETICS</h1><div class="etics-sub">Analyse de documents d\'organisations : '
            'données structurées et contrôle de toxicité, avec preuves vérifiées. Moteur : ' + engine + '</div></div>',
            unsafe_allow_html=True)
if not llm.available:
    st.error("Aucune clé API : copier .env.example en .env et renseigner GEMINI_API_KEY (ou GROQ_API_KEY).")

docs = q("SELECT d.id, d.file_name, d.doc_type, d.language, d.n_pages, d.ocr_pages, d.tox_coverage, d.warnings, "
         "t.verdict FROM document d LEFT JOIN toxicity t ON t.document_id=d.id AND t.axis='global' ORDER BY d.id")
names = dict(zip(docs.id, docs.file_name))
tabs = st.tabs(["Dépôt", "Documents", "Toxicité", "Matrice Doc × Q", "Données structurées",
                "Assistant", "Tableau de bord", "Benchmark"])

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
        n = docs.verdict.value_counts()
        cols = st.columns(4)
        cols[0].markdown(card("Documents", str(len(docs))), unsafe_allow_html=True)
        for col, v in zip(cols[1:], ["toxique", "non_toxique", "indetermine"]):
            col.markdown(card(VERDICT_LABEL[v], str(int(n.get(v, 0)))), unsafe_allow_html=True)
        view = docs.assign(verdict=docs.verdict.map(VERDICT_LABEL), couverture=(docs.tox_coverage * 100).round(0))
        view = view.drop(columns=["warnings", "tox_coverage"]).rename(columns={
            "id": "N°", "file_name": "Fichier", "doc_type": "Type", "language": "Langue", "n_pages": "Pages",
            "ocr_pages": "Pages OCR", "verdict": "Verdict", "couverture": "Couverture (%)"})
        st.dataframe(view, hide_index=True, width="stretch")
        for _, d in docs.iterrows():
            warns = json.loads(d.warnings or "[]")
            if warns:
                with st.expander(f"{d.file_name} : {len(warns)} avertissement(s)"):
                    st.write("\n".join(f"- {w}" for w in warns))

with tabs[2]:
    if not docs.empty:
        did = int(st.selectbox("Document", docs.id, format_func=names.get, key="tox_doc"))
        d = docs.set_index("id").loc[did]
        tox = q("SELECT axis, verdict, score, model FROM toxicity WHERE document_id=?", (did,)).set_index("axis")
        g = tox.loc["global"]
        fnd = q("SELECT rowid AS fid, axis, category, score, page, quote, rationale, status, legal_basis, match, review "
                "FROM finding WHERE document_id=? ORDER BY axis, status DESC, score DESC", (did,))
        warns = json.loads(d.warnings or "[]")
        rejected = sum("constat rejeté" in w for w in warns)
        skipped = [w for w in warns if "non analysés" in w]
        thr = CFG["toxicity"]["finding_threshold"]
        blocking = fnd[fnd.axis.isin(["abus_juridique", "toxicite_ethique"]) & (fnd.score >= thr)]

        st.subheader("Synthèse")
        if g.verdict == "toxique":
            parts = []
            for axis, grp in blocking.groupby("axis"):
                cats = ", ".join(sorted({CATEGORY_LABEL.get(c, c).lower() for c in grp.category}))
                parts.append(f"{len(grp)} passage(s) relevant de l'axe « {AXIS_LABEL[axis]} » ({cats})")
            reason = "Le document est jugé toxique : " + " ; ".join(parts) + "."
        elif g.verdict == "indetermine":
            reason = (f"Verdict indéterminé : seulement {d.tox_coverage:.0%} du texte a pu être analysé et aucun "
                      "passage problématique n'a été prouvé dans la partie analysée.")
        else:
            reason = ("Aucun passage problématique n'a été prouvé sur les axes toxicité éthique et abus juridique "
                      f"(analyse de {d.tox_coverage:.0%} du texte).")
        st.markdown(f"{badge(VERDICT_LABEL[g.verdict], BADGE[g.verdict])}&nbsp; {reason}", unsafe_allow_html=True)

        cols = st.columns(3)
        for col, axis in zip(cols, AXIS_LABEL):
            r = tox.loc[axis]
            if axis == "complexite":
                b = badge("Élevée", "warning") if r.verdict == "toxique" else badge("Faible", "neutral")
                note = "indicateur séparé, n'entre pas dans le verdict"
            else:
                b = badge(VERDICT_LABEL[r.verdict], BADGE[r.verdict])
                note = f"gravité max {r.score:.2f}" if pd.notna(r.score) else "aucun constat"
            col.markdown(card(AXIS_LABEL[axis], b, note), unsafe_allow_html=True)

        st.subheader("Fiabilité de l'analyse")
        ver = fnd[fnd.axis != "complexite"]
        n_exact, n_align = int((ver.match == "exact").sum()), int((ver.match == "aligne").sum())
        n_old = int(ver.match.isna().sum())
        n_ok, n_out = int((ver.review == "confirme").sum()), int((ver.review == "ecarte").sum())
        cols = st.columns(4)
        cols[0].markdown(card("Texte analysé", f"{d.tox_coverage:.0%}",
                              "tous les passages" if not skipped else f"{len(skipped)} lot(s) non analysé(s)"), unsafe_allow_html=True)
        cols[1].markdown(card("Citations vérifiées", f"{n_exact + n_align + n_old} / {len(ver)}",
                              f"{n_exact} exactes · {n_align} réalignées" + (f" · {n_old} sans détail" if n_old else "")),
                         unsafe_allow_html=True)
        cols[2].markdown(card("Propositions écartées", str(rejected),
                              "citation introuvable ou catégorie hors grille"), unsafe_allow_html=True)
        cols[3].markdown(card("Revue humaine", f"{n_ok + n_out} / {len(ver)}",
                              f"{n_ok} confirmé(s) · {n_out} écarté(s)"), unsafe_allow_html=True)
        st.caption(f"Moteur : {g.model or '—'} · seuil de gravité {thr} · pages OCR : {int(d.ocr_pages or 0)}. "
                   "Chaque constat ci-dessous cite un passage retrouvé dans le document ; vous pouvez le confirmer ou l'écarter.")
        if n_ok + n_out:
            rv = pipeline.reviewed_verdict(conn, did, CFG["toxicity"])
            st.markdown(f"Verdict après revue humaine : {badge(VERDICT_LABEL[rv.verdict.value], BADGE[rv.verdict.value])}",
                        unsafe_allow_html=True)

        legal = fnd[fnd.axis == "abus_juridique"]
        if not legal.empty:
            n_est = int((legal.status == "etabli").sum())
            st.markdown(f"Abus juridique : {badge(f'{n_est} abus établi(s)', 'danger')} "
                        f"{badge(f'{len(legal) - n_est} risque(s) d’abus', 'warning')} "
                        "<span class='etics-sub'>« Établi » = cas de la liste noire R212-1 cité par le modèle ; "
                        "qualification automatique à confirmer par un juriste.</span>", unsafe_allow_html=True)

        chunks = pipeline.doc_chunks(conn, did)
        MATCH = {"exact": ("Citation exacte", "success"), "aligne": ("Citation réalignée", "neutral"),
                 "calcule": ("Mesure calculée", "neutral"), None: ("Citation vérifiée", "success")}
        REVIEW = {"confirme": ("Confirmé", "success"), "ecarte": ("Écarté", "neutral")}
        for axis in ["abus_juridique", "toxicite_ethique", "complexite"]:
            grp = fnd[fnd.axis == axis]
            if grp.empty:
                continue
            with st.expander(f"{AXIS_LABEL[axis]} — {len(grp)} constat(s)", expanded=axis != "complexite"):
                for _, f in grp.iterrows():
                    tags = [badge(*MATCH.get(f.match if isinstance(f.match, str) else None, ("Citation", "neutral")))]
                    if axis == "abus_juridique":
                        tags.insert(0, badge(f"Abus établi · {f.legal_basis}", "danger") if f.status == "etabli"
                                    else badge("Risque d'abus" + (f" · {f.legal_basis}" if f.legal_basis else ""), "warning"))
                    if f.review in REVIEW:
                        tags.append(badge(*REVIEW[f.review]))
                    st.markdown(f"<b>{CATEGORY_LABEL.get(f.category, f.category)}</b> &nbsp;{' '.join(tags)}<br>"
                                f"<span class='etics-sub'>Page {f.page} · gravité {f.score:.2f}</span>"
                                f"<div class='quote'>{html.escape(f.quote)}</div>"
                                f"<div class='etics-sub'>{html.escape(f.rationale)}</div>", unsafe_allow_html=True)
                    c1, c2, c3, _ = st.columns([1.3, 0.7, 0.7, 4])
                    if c1.toggle("Voir le passage source", key=f"src{f.fid}"):
                        st.markdown(source_view(chunks, f.page, f.quote), unsafe_allow_html=True)
                    if c2.button("Confirmer", key=f"ok{f.fid}", disabled=f.review == "confirme"):
                        pipeline.set_review(conn, "finding", int(f.fid), "confirme")
                        st.rerun()
                    if c3.button("Écarter", key=f"ko{f.fid}", disabled=f.review == "ecarte"):
                        pipeline.set_review(conn, "finding", int(f.fid), "ecarte")
                        st.rerun()
                    st.divider()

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
    st.subheader("Fiche de contrôle par document")
    fdid = st.selectbox("Document", docs.id, format_func=names.get, key="field_doc") if not docs.empty else None
    if fdid is not None:
        fdid = int(fdid)
        prov = q("SELECT field, value, page, quote, match FROM field_provenance WHERE document_id=?", (fdid,))
        miss = q("SELECT field FROM missing_info WHERE document_id=?", (fdid,))
        rej = {}
        for w in json.loads(docs.set_index("id").loc[fdid].warnings or "[]"):
            if w.startswith("extraction rejetée : ") and " = " in w:
                fld = w.split(" : ", 1)[1].split(" = ", 1)[0]
                rej[fld] = w.rsplit("(", 1)[-1].rstrip(")")
        STATUS = {"exact": "Prouvée (citation exacte)", "aligne": "Prouvée (citation réalignée)",
                  "utilisateur": "Saisie utilisateur"}
        rows = []
        for fld in FIELD_MODELS:
            p = prov[prov.field == fld]
            if not p.empty:
                r = p.iloc[0]
                rows.append({"Champ": fld, "Valeur": r.value, "Statut": STATUS.get(r.match, "Prouvée"),
                             "Page": r.page, "Citation source": r.quote})
            elif fld in rej:
                rows.append({"Champ": fld, "Valeur": "—", "Statut": f"Rejetée : {rej[fld]}", "Page": None, "Citation source": ""})
            elif fld in set(miss.field):
                rows.append({"Champ": fld, "Valeur": "—", "Statut": "Absente du document", "Page": None, "Citation source": ""})
        sheet = pd.DataFrame(rows)
        n_ok = int(sheet.Statut.str.startswith(("Prouvée", "Saisie")).sum()) if not sheet.empty else 0
        c = st.columns(3)
        c[0].markdown(card("Valeurs prouvées", f"{n_ok} / {len(FIELD_MODELS)}", "chacune avec page et citation"), unsafe_allow_html=True)
        c[1].markdown(card("Propositions rejetées", str(len(rej)), "preuve absente ou incohérente"), unsafe_allow_html=True)
        c[2].markdown(card("Champs absents", str(int(sheet.Statut.eq("Absente du document").sum()) if not sheet.empty else 0),
                           "à compléter ci-dessous si connus"), unsafe_allow_html=True)
        st.dataframe(sheet, hide_index=True, width="stretch",
                     column_config={"Citation source": st.column_config.TextColumn(width="large")})
        st.caption("Règle : une valeur n'est enregistrée que si sa citation est retrouvée dans le document et contient "
                   "la notion demandée. Sinon elle est rejetée, jamais devinée.")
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
                body += "\n\n_Réponse sans source citée : à ne pas considérer comme fiable._"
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
        c1.altair_chart(alt.Chart(v).mark_arc(innerRadius=50).encode(theta="documents", color=alt.Color("verdict", scale=alt.Scale(domain=list(VERDICT_LABEL.values()), range=["#a3241c", "#1c6b34", "#8a5a00"])), tooltip=["verdict", "documents"]),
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

with tabs[7]:
    res_dir = ROOT / "results"
    st.caption("Résultats produits par les scripts `eval/` (splits officiels, seuils choisis sur validation, "
               "IC 95 % par bootstrap apparié). Aucune valeur n'est saisie à la main : tout est lu dans `results/`.")
    report = res_dir / "RESULTS.md"
    if not report.exists():
        st.info("Aucun résultat : lancer `python -m eval.unfair_tos`, `eval.civil_comments`, `eval.cuad` puis `eval.report`.")
    else:
        for fig in sorted((res_dir / "figures").glob("*.png")):
            st.image(str(fig), caption=fig.stem)
        st.markdown(report.read_text(encoding="utf-8"))
        for name in ("unfair_tos", "civil_comments", "cuad"):
            path = res_dir / f"{name}.json"
            if path.exists():
                st.download_button(f"Résultats bruts {name}.json", path.read_bytes(), path.name, key=f"dl_{name}")
