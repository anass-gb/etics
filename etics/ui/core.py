"""Socle de l'interface : ressources partagées, thème, composants visuels, accès aux données."""
import html
import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from etics import db
from etics.config import ROOT, load_config
from etics.extract import FIELD_MODELS, FIELDS_BY_TYPE
from etics.index import Embedder
from etics.llm import LLM
from etics.toxicity import CATEGORY_LABEL, score_100, severity

ASSETS = Path(__file__).parent / "assets"
CFG = load_config()
BLOCKING = CFG["toxicity"]["blocking_axes"]
VERDICT = {"toxique": ("Toxique", "vtox"), "non_toxique": ("Non toxique", "vok"),
           "indetermine": ("Indéterminé", "vind")}
VERDICT_COLOR = {"Toxique": "#b42318", "Non toxique": "#2e7d32", "Indéterminé": "#6b7280"}
AXIS_LABEL = {"toxicite_ethique": "Toxicité éthique", "abus_juridique": "Abus juridique", "complexite": "Complexité"}
TYPE_LABEL = {"contrat": "Contrat", "rapport": "Rapport", "message": "Message"}
FIELD_LABEL = {
    "company_name": "Organisation", "siren": "SIREN", "vat_number": "N° TVA", "country": "Pays", "region": "Région",
    "industry_sector": "Secteur", "company_size": "Taille", "number_of_employees": "Effectif",
    "report_title": "Titre", "report_year": "Année", "turnover": "Chiffre d'affaires", "net_income": "Résultat net",
    "ebitda": "EBITDA", "total_emissions_tco2e": "Émissions totales (tCO2e)", "scope_1_emissions": "Scope 1 (tCO2e)",
    "scope_2_emissions": "Scope 2 (tCO2e)", "scope_3_emissions": "Scope 3 (tCO2e)",
    "carbon_neutrality_target_year": "Année cible neutralité carbone", "has_sustainability_policy": "Politique RSE",
    "esg_goals": "Objectifs ESG", "climate_risk_management": "Gestion du risque climatique",
    "certifications": "Certifications",
}
PAGES: dict = {}
PALETTE = {"navy": "#24527a", "grey": "#8a9bad", "danger": "#b42318", "success": "#2e7d32", "warning": "#6b7280",
           "muted": "#d3dce6", "slate": "#5d7f9f"}


@st.cache_resource(show_spinner="Chargement des modèles d'analyse…")
def resources():
    return (db.connect(ROOT / CFG["db_path"]), LLM(ROOT / CFG["llm_cache_dir"]),
            Embedder(CFG["embedding_model"], cache_dir=str(ROOT / "data" / "models")))


def inject_css() -> None:
    st.markdown("""<style>
:root { --e-blue:#24527a; --e-dark:#1a3d5c; --e-line:#d3dce6; --e-light:#eef3f8; --e-text:#1f2933; --e-muted:#5f6b78; }
[data-testid="stDecoration"], footer, [data-testid="stAppDeployButton"], [data-testid="stSidebarCollapsedControl"] { display:none; }
html, body, [class*="css"] { font-family:Arial, system-ui, sans-serif; }
* { box-shadow:none !important; transition:none !important; animation:none !important; }
.e-site { position:fixed; top:0; left:0; right:0; height:80px; background:#fff; border-bottom:1px solid var(--e-line);
          z-index:999992; padding:12px 2.5rem; }
.e-site .n { font-size:2rem; font-weight:700; color:var(--e-dark); letter-spacing:.06em; line-height:1.2; }
.e-site .d { font-size:.85rem; color:var(--e-muted); }
[data-testid="stHeader"] { top:80px; height:2.8rem; background:var(--e-blue); }
[data-testid="stHeader"] [data-testid="stTopNavLink"] *, [data-testid="stHeader"] [data-testid="stTopNavSection"] *,
[data-testid="stHeader"] [data-testid="stToolbar"] *, [data-testid="stHeader"] [data-testid="stStatusWidget"] * { color:#fff !important; }
[data-testid="stTopNavLink"], [data-testid="stTopNavSection"] { border-radius:2px; }
[data-testid="stTopNavLink"]:hover, [data-testid="stTopNavSection"]:hover { background:var(--e-dark); }
[data-testid="stTopNavPopoverBody"] { border:1px solid var(--e-line); border-radius:2px; }
[data-testid="stTopNavPopoverBody"] * { color:var(--e-text) !important; }
.block-container { max-width:none; padding:8.3rem 2.5rem 2rem 2.5rem; }
h2, h3 { font-size:1.02rem !important; font-weight:700 !important; color:var(--e-dark) !important;
         border-bottom:1px solid var(--e-line); padding-bottom:.25rem !important; }
.e-head { border-bottom:2px solid var(--e-blue); padding-bottom:.4rem; margin-bottom:1rem; }
.e-head .t { font-size:1.35rem; font-weight:700; color:var(--e-dark); }
.e-head .s { color:var(--e-muted); font-size:.86rem; margin-top:.1rem; }
.e-card { background:#fff; border:1px solid var(--e-line); border-radius:2px; padding:10px 12px; height:100%; }
.e-kpi .l { color:var(--e-muted); font-size:.78rem; font-weight:700; }
.e-kpi .v { color:var(--e-text); font-size:1.25rem; font-weight:700; margin-top:.15rem; }
.e-kpi .n { color:var(--e-muted); font-size:.78rem; }
.e-muted { color:var(--e-muted); font-size:.83rem; }
.e-badge { display:inline-block; padding:0 6px; border-radius:2px; font-size:.75rem; font-weight:700;
           border:1px solid var(--e-line); background:#fff; color:var(--e-muted); white-space:nowrap; }
.e-success { color:#2f5d3a; border-color:#b9cdbd; }
.e-danger { color:#fff; border-color:#9b2f2f; background:#9b2f2f; }
.e-warning { color:#7a5a12; border-color:#e2d29e; }
.e-info, .e-violet { color:var(--e-blue); border-color:#b8cbe0; }
.e-neutral { color:var(--e-muted); }
.e-vtox { color:#fff; border-color:#b42318; background:#b42318; }
.e-vok { color:#fff; border-color:#2e7d32; background:#2e7d32; }
.e-vind { color:#fff; border-color:#6b7280; background:#6b7280; }
.e-quote { border-left:3px solid var(--e-blue); background:#f6f8fa; padding:8px 12px; color:var(--e-text);
           font-size:.88rem; margin:.35rem 0; }
.e-hero { margin-bottom:1rem; }
.e-hero .t { font-size:1.35rem; font-weight:700; color:var(--e-dark); }
.e-hero .s { color:var(--e-text); font-size:.92rem; margin-top:.3rem; }
.e-row { display:flex; gap:10px; align-items:center; padding:7px 2px; border-bottom:1px solid #edf1f5; }
.e-row:last-child { border-bottom:none; }
.e-row .f { flex:1; color:var(--e-text); font-size:.88rem; }
mark { background:#fff1b8; color:inherit; padding:0 2px; }
</style>""", unsafe_allow_html=True)


def site_header() -> None:
    st.markdown('<div class="e-site"><div class="n">ETICS</div><div class="d">Des données non structurées aux données '
                "structurées : extraction d'informations et détection de la toxicité dans les contrats et documents "
                "d'organisations · Projet de Master 2</div></div>", unsafe_allow_html=True)


def header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="e-head"><div><div class="t">{title}</div><div class="s">{subtitle}</div></div></div>',
                unsafe_allow_html=True)


def badge(text: str, kind: str = "neutral") -> str:
    return f'<span class="e-badge e-{kind}">{html.escape(str(text))}</span>'


def verdict_badge(v: str | None) -> str:
    label, kind = VERDICT.get(v or "", ("Non analysé", "neutral"))
    return badge(label, kind)


def kpi(col, label: str, value: str, note: str = "") -> None:
    col.markdown(f'<div class="e-card e-kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="n">{note}</div></div>', unsafe_allow_html=True)


def plotly_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    color, grid = "#1f2933", "#e8edf2"
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=36, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=color, size=12),
                      colorway=["#24527a", "#8a9bad", "#5d7f9f", "#b8cbe0", "#1a3d5c", "#c9a227"], legend=dict(orientation="h", y=-0.15),
                      transition_duration=0, hoverlabel=dict(bgcolor="#fff"),
                      modebar=dict(bgcolor="rgba(255,255,255,0)", color="#8a9bad", activecolor="#24527a"))
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid)
    return fig


def q(conn, sql: str, params=()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


def documents(conn) -> pd.DataFrame:
    """Un document par ligne, avec verdict, score /100 (constats prouvés, axes bloquants) et complétude."""
    docs = q(conn, "SELECT d.id, d.file_name, d.doc_type, d.language, d.n_pages, d.ocr_pages, d.tox_coverage, "
                   "d.warnings, d.created_at, t.verdict, o.company_name FROM document d "
                   "LEFT JOIN toxicity t ON t.document_id=d.id AND t.axis='global' "
                   "LEFT JOIN organization o ON o.id=d.organization_id ORDER BY d.id DESC")
    if docs.empty:
        return docs
    f = q(conn, "SELECT document_id, axis, score FROM finding")
    prov = q(conn, "SELECT document_id, count(DISTINCT field) AS n FROM field_provenance GROUP BY 1").set_index("document_id").n
    scores, sev, comp, appl = [], [], [], []
    for _, d in docs.iterrows():
        rows = f[f.document_id == d.id]
        s = score_100(list(zip(rows.axis, rows.score)), BLOCKING) if d.verdict and d.verdict != "indetermine" else None
        scores.append(s)
        sev.append(severity(s) if s is not None else None)
        n_appl = len(FIELDS_BY_TYPE.get(d.doc_type, FIELD_MODELS))
        appl.append(n_appl)
        comp.append(min(1.0, prov.get(d.id, 0) / n_appl) if n_appl else None)
    return docs.assign(score=scores, severity=sev, completeness=comp, applicable=appl)


def doc_label(docs: pd.DataFrame):
    names = dict(zip(docs.id, docs.file_name))
    return lambda i: names.get(i, str(i))


def pick_document(docs: pd.DataFrame, key: str, label: str = "Document") -> int | None:
    if docs.empty:
        st.info("Aucun document analysé. Commencez par la page « Analyse documentaire ».")
        return None
    ids = docs.id.tolist()
    default = st.session_state.get("current_doc")
    idx = ids.index(default) if default in ids else 0
    did = st.selectbox(label, ids, index=idx, format_func=doc_label(docs), key=key)
    st.session_state.current_doc = int(did)
    return int(did)


def warnings_of(docs: pd.DataFrame, did: int) -> list[str]:
    return json.loads(docs.set_index("id").loc[did].warnings or "[]")


def source_view(chunks: list[dict], page, quote: str, around: int = 450) -> str:
    """Passage du document autour de la citation, citation surlignée (espaces et retours à la ligne tolérés)."""
    words = re.findall(r"\w+", quote or "")
    pattern = re.compile(r"\W+".join(re.escape(w) for w in words), re.I) if words else None
    for c in sorted(chunks, key=lambda c: c["page"] != page):
        m = pattern.search(c["text"]) if pattern else None
        if m:
            t = c["text"]
            a, b = max(0, m.start() - around), min(len(t), m.end() + around)
            body = (("… " if a else "") + html.escape(t[a:m.start()]) + "<mark>" + html.escape(t[m.start():m.end()])
                    + "</mark>" + html.escape(t[m.end():b]) + (" …" if b < len(t) else ""))
            return (f"<div class='e-muted'>Page {c['page']} · passage n° {c['seq']} · texte extrait du document</div>"
                    f"<div class='e-quote' style='white-space:pre-wrap'>{body}</div>")
    return "<div class='e-muted'>Passage introuvable dans l'index : retraitez le document.</div>"


def not_applicable(doc_type: str, field: str) -> bool:
    return field not in FIELDS_BY_TYPE.get(doc_type, FIELD_MODELS)


def annotator() -> str:
    """Nom saisi dans la page Annotations humaines : toute annotation est attribuée à une personne identifiée."""
    return (st.session_state.get("annotator") or "").strip()


def annotator_input() -> None:
    # La valeur est recopiée dans une clé hors widget : Streamlit efface l'état d'un widget absent de la page affichée.
    st.text_input("Annotateur (revue humaine)", value=annotator(), key="_annotator_in", placeholder="Prénom Nom",
                  help="Obligatoire pour confirmer, écarter ou corriger une prédiction : chaque annotation est signée.",
                  on_change=lambda: st.session_state.update(annotator=st.session_state._annotator_in.strip()))


def color_verdicts(df: pd.DataFrame):
    """Tableau avec la colonne Verdict colorée (rouge, vert, gris)."""
    return df.style.map(lambda v: f"color:{VERDICT_COLOR[v]}; font-weight:700" if v in VERDICT_COLOR else "",
                        subset=["Verdict"])
