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
PALETTE = {"violet": "#7c3aed", "cyan": "#06b6d4", "night": "#1e3a8a", "success": "#10b981", "warning": "#f59e0b",
           "danger": "#ef4444", "muted": "#94a3b8"}


@st.cache_resource(show_spinner="Chargement des modèles d'analyse…")
def resources():
    return (db.connect(ROOT / CFG["db_path"]), LLM(ROOT / CFG["llm_cache_dir"]),
            Embedder(CFG["embedding_model"], cache_dir=str(ROOT / "data" / "models")))


def dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def inject_css() -> None:
    d = dark()
    v = {"surface": "#111827" if d else "#ffffff", "border": "#1f2a3d" if d else "#e2e8f0",
         "text": "#e5e7eb" if d else "#0f172a", "muted": "#94a3b8" if d else "#64748b",
         "soft": "#0f172a" if d else "#f8fafc", "shadow": "none" if d else "0 1px 2px rgba(15,23,42,.06)"}
    st.markdown(f"""<style>
:root {{ --e-surface:{v['surface']}; --e-border:{v['border']}; --e-text:{v['text']}; --e-muted:{v['muted']};
        --e-soft:{v['soft']}; --e-shadow:{v['shadow']}; }}
[data-testid="stDecoration"], footer, [data-testid="stAppDeployButton"] {{ display:none; }}
.block-container {{ padding-top:1.6rem; padding-bottom:2rem; max-width:1320px; }}
h1 {{ font-size:1.55rem !important; font-weight:650 !important; letter-spacing:-.01em; }}
h2, h3 {{ font-size:1.02rem !important; font-weight:600 !important; letter-spacing:-.005em; }}
.e-head {{ display:flex; justify-content:space-between; align-items:flex-end; margin-bottom:.8rem; }}
.e-head .t {{ font-size:1.45rem; font-weight:650; color:var(--e-text); letter-spacing:-.015em; }}
.e-head .s {{ color:var(--e-muted); font-size:.88rem; margin-top:.15rem; }}
.e-card {{ background:var(--e-surface); border:1px solid var(--e-border); border-radius:10px; padding:14px 16px;
          box-shadow:var(--e-shadow); height:100%; }}
.e-kpi .l {{ color:var(--e-muted); font-size:.74rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }}
.e-kpi .v {{ color:var(--e-text); font-size:1.55rem; font-weight:650; margin-top:.25rem; letter-spacing:-.02em; }}
.e-kpi .n {{ color:var(--e-muted); font-size:.78rem; margin-top:.1rem; }}
.e-muted {{ color:var(--e-muted); font-size:.82rem; }}
.e-badge {{ display:inline-block; padding:1px 9px; border-radius:999px; font-size:.74rem; font-weight:600;
           border:1px solid transparent; white-space:nowrap; }}
.e-success {{ background:rgba(16,185,129,.12); color:#059669; border-color:rgba(16,185,129,.35); }}
.e-danger {{ background:rgba(239,68,68,.12); color:#dc2626; border-color:rgba(239,68,68,.35); }}
.e-warning {{ background:rgba(245,158,11,.14); color:#b45309; border-color:rgba(245,158,11,.4); }}
.e-info {{ background:rgba(6,182,212,.12); color:#0891b2; border-color:rgba(6,182,212,.35); }}
.e-violet {{ background:rgba(124,58,237,.12); color:#7c3aed; border-color:rgba(124,58,237,.35); }}
.e-neutral {{ background:rgba(100,116,139,.12); color:var(--e-muted); border-color:rgba(100,116,139,.3); }}
.e-quote {{ border-left:3px solid #7c3aed; background:var(--e-soft); padding:8px 12px; border-radius:0 6px 6px 0;
           color:var(--e-text); font-size:.88rem; margin:.35rem 0; }}
.e-hero {{ background:linear-gradient(120deg,#0f172a 0%,#312e81 55%,#0e7490 100%); color:#fff; border-radius:12px;
          padding:22px 26px; margin-bottom:1rem; }}
.e-hero .t {{ font-size:1.5rem; font-weight:700; letter-spacing:-.02em; }}
.e-hero .s {{ color:#cbd5e1; font-size:.92rem; margin-top:.3rem; max-width:820px; }}
.e-row {{ display:flex; gap:10px; align-items:center; padding:9px 2px; border-bottom:1px solid var(--e-border); }}
.e-row:last-child {{ border-bottom:none; }}
.e-row .f {{ flex:1; color:var(--e-text); font-size:.88rem; font-weight:550; }}
mark {{ background:rgba(6,182,212,.28); color:inherit; padding:0 2px; border-radius:3px; }}
[data-testid="stSidebarNav"] a span {{ font-size:.9rem; }}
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
    color = "#e5e7eb" if dark() else "#0f172a"
    grid = "#1f2a3d" if dark() else "#e2e8f0"
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=36, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=color, size=12),
                      colorway=list(PALETTE.values()), legend=dict(orientation="h", y=-0.15))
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
