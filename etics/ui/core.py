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
from etics.toxicity import score_100, severity

ASSETS = Path(__file__).parent / "assets"
CFG = load_config()
BLOCKING = CFG["toxicity"]["blocking_axes"]
VERDICT = {"toxique": ("Toxique", "danger"), "non_toxique": ("Non toxique", "success"),
           "indetermine": ("Indéterminé", "warning")}
AXIS_LABEL = {"toxicite_ethique": "Toxicité éthique", "abus_juridique": "Abus juridique", "complexite": "Complexité"}
TYPE_LABEL = {"contrat": "Contrat", "rapport": "Rapport", "message": "Message"}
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
PALETTE = {"navy": "#1f3a5f", "grey": "#8a96a3", "danger": "#b23b3b", "success": "#4f7a5a", "warning": "#c58b2a",
           "muted": "#c4cad1", "slate": "#5b6b7c"}


@st.cache_resource(show_spinner="Chargement des modèles d'analyse…")
def resources():
    return (db.connect(ROOT / CFG["db_path"]), LLM(ROOT / CFG["llm_cache_dir"]),
            Embedder(CFG["embedding_model"], cache_dir=str(ROOT / "data" / "models")))


def inject_css() -> None:
    st.markdown("""<style>
[data-testid="stDecoration"], footer, [data-testid="stAppDeployButton"] { display:none; }
.block-container { padding-top:1.4rem; padding-bottom:2rem; max-width:1280px; }
h2, h3 { font-size:1rem !important; font-weight:600 !important; color:#1f2933; }
.e-head { border-bottom:1px solid #dde1e6; padding-bottom:.6rem; margin-bottom:1rem; }
.e-head .t { font-size:1.35rem; font-weight:600; color:#1f2933; }
.e-head .s { color:#5b6b7c; font-size:.86rem; margin-top:.1rem; }
.e-card { background:#fff; border:1px solid #dde1e6; border-radius:4px; padding:12px 14px; height:100%; }
.e-kpi .l { color:#5b6b7c; font-size:.75rem; font-weight:600; text-transform:uppercase; letter-spacing:.03em; }
.e-kpi .v { color:#1f2933; font-size:1.4rem; font-weight:600; margin-top:.2rem; }
.e-kpi .n { color:#5b6b7c; font-size:.78rem; }
.e-muted { color:#5b6b7c; font-size:.82rem; }
.e-badge { display:inline-block; padding:0 7px; border-radius:3px; font-size:.74rem; font-weight:600;
           border:1px solid #dde1e6; background:#f5f6f8; color:#3e4c59; white-space:nowrap; }
.e-success { color:#2f5d3a; border-color:#b9cdbd; background:#f1f6f2; }
.e-danger { color:#8f2d2d; border-color:#dfb8b8; background:#faf1f1; }
.e-warning { color:#7a5512; border-color:#e3cfa6; background:#fbf6ec; }
.e-info, .e-violet { color:#1f3a5f; border-color:#c3cedb; background:#f1f4f8; }
.e-neutral { color:#5b6b7c; }
.e-quote { border-left:3px solid #1f3a5f; background:#f5f6f8; padding:8px 12px; color:#1f2933; font-size:.88rem;
           margin:.35rem 0; }
.e-hero { border:1px solid #dde1e6; border-radius:4px; padding:16px 18px; margin-bottom:1rem; background:#fff; }
.e-hero .t { font-size:1.3rem; font-weight:600; color:#1f2933; }
.e-hero .s { color:#5b6b7c; font-size:.9rem; margin-top:.3rem; max-width:860px; }
.e-row { display:flex; gap:10px; align-items:center; padding:8px 2px; border-bottom:1px solid #eceff2; }
.e-row:last-child { border-bottom:none; }
.e-row .f { flex:1; color:#1f2933; font-size:.88rem; }
mark { background:#fff3bf; color:inherit; padding:0 2px; }
</style>""", unsafe_allow_html=True)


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
    color, grid = "#1f2933", "#eceff2"
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=36, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=color, size=12),
                      colorway=list(PALETTE.values()), legend=dict(orientation="h", y=-0.15),
                      transition_duration=0, hoverlabel=dict(bgcolor="#fff"))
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
