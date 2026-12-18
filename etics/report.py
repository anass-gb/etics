"""Rapport d'audit PDF d'un document (PyMuPDF Story : HTML → PDF, aucune dépendance supplémentaire).

Le contenu est entièrement tiré de la base (constats prouvés, données extraites, annotations) : le résumé et les
recommandations sont composés par règles, sans génération libre."""
import html
import io
import json
import sqlite3
from datetime import date

import pymupdf as fitz

from . import annotations
from .extract import FIELDS_BY_TYPE, FIELD_MODELS
from .toxicity import CATEGORY_LABEL, DIMENSIONS, dimension_scores, score_100, severity

RECOMMENDATION = {
    "limitation_responsabilite": "Limiter l'exonération aux cas prévus par la loi ; ne pas exclure la responsabilité pour faute.",
    "modification_unilaterale": "Encadrer la modification : motifs objectifs, information préalable, droit de résiliation sans frais.",
    "resiliation_unilaterale": "Prévoir un préavis raisonnable, des motifs objectifs et la réciprocité du droit de résiliation.",
    "suppression_contenu": "Motiver la suppression de contenus, informer l'utilisateur et prévoir un recours.",
    "loi_applicable": "Rappeler les dispositions protectrices de la loi du pays de résidence du consommateur.",
    "juridiction": "Ne pas priver le consommateur de la juridiction de son domicile.",
    "arbitrage": "Ne pas imposer l'arbitrage au consommateur ; mentionner la médiation de la consommation.",
    "acceptation_par_usage": "Recueillir un consentement exprès plutôt qu'une acceptation déduite de l'usage.",
    "penalites_disproportionnees": "Proportionner les pénalités au préjudice et les rendre réciproques.",
    "renonciation_droits": "Supprimer toute renonciation à des droits légaux du consommateur.",
    "autre_clause_abusive": "Rééquilibrer la clause et la faire relire par un juriste.",
    "langage_toxique": "Retirer ou modérer les propos injurieux, menaçants ou haineux.",
    "discrimination": "Supprimer toute distinction fondée sur un critère protégé.",
    "exploitation_vulnerabilite": "Protéger les publics vulnérables (information adaptée, absence de pression).",
    "donnees_personnelles": "Préciser finalités, base légale, durée de conservation et destinataires (RGPD art. 13).",
    "desequilibre_consentement": "Rendre le consentement libre, spécifique et révocable.",
    "communication_trompeuse": "Étayer les allégations par des données vérifiables.",
    "lisibilite_faible": "Raccourcir les phrases et définir les termes techniques (langage clair).",
}
LIMITS = [
    "Analyse automatique par un modèle de langage : les constats sont des indices à confirmer par un expert.",
    "Seuls les constats dont la citation a été retrouvée dans le document sont retenus ; un passage problématique "
    "non signalé par le modèle n'apparaît pas (faux négatifs possibles).",
    "« Abus établi » repose sur la base légale (art. R212-1 C. conso.) citée par le modèle : qualification à confirmer.",
    "Score /100 = gravité maximale des constats prouvés ; ce n'est pas une probabilité calibrée.",
]
CSS = """
* { font-family: sans-serif; }
body { font-size: 9.5pt; color: #1f2933; }
h1 { font-size: 16pt; color: #24527a; margin-bottom: 2pt; }
h2 { font-size: 11.5pt; color: #24527a; border-bottom: 1px solid #c5d3e1; margin-top: 12pt; }
table { border-collapse: collapse; width: 100%; }
td, th { border: 1px solid #d3dce6; padding: 3pt 4pt; vertical-align: top; text-align: left; }
th { background-color: #eef3f8; }
.muted { color: #5d7f9f; font-size: 8.5pt; }
.quote { background-color: #f4f6f8; font-style: italic; }
"""


def _esc(v) -> str:
    return html.escape("" if v is None else str(v))


def build(conn: sqlite3.Connection, did: int, cfg: dict) -> bytes:
    d = conn.execute("SELECT d.*, o.company_name FROM document d LEFT JOIN organization o ON o.id=d.organization_id "
                     "WHERE d.id=?", (did,)).fetchone()
    if d is None:
        raise ValueError("Document introuvable")
    verdict = conn.execute("SELECT verdict, model FROM toxicity WHERE document_id=? AND axis='global'", (did,)).fetchone()
    fnd = [dict(r) for r in conn.execute("SELECT * FROM finding WHERE document_id=? ORDER BY axis, score DESC", (did,))]
    cur = annotations.current(conn, did)
    blocking = cfg["blocking_axes"]
    score = score_100([(f["axis"], f["score"]) for f in fnd], blocking)
    reviewed = annotations.reviewed_verdict(conn, did, cfg).verdict.value
    human = annotations.human_verdict(conn, did)
    v = verdict["verdict"] if verdict else "non analysé"
    label = {"toxique": "TOXIQUE", "non_toxique": "NON TOXIQUE", "indetermine": "INDÉTERMINÉ"}.get(v, v)
    legal = [f for f in fnd if f["axis"] == "abus_juridique"]
    established = sum(f["status"] == "etabli" for f in legal)
    issues = [dict(r) for r in conn.execute("SELECT * FROM issue WHERE document_id=?", (did,))]

    parts = [f"<h1>Rapport d'audit ETICS</h1><p class='muted'>Généré le {date.today():%d/%m/%Y} · moteur "
             f"{_esc(verdict['model'] if verdict else '—')}</p>",
             "<h2>1. Identification du document</h2><table>",
             *(f"<tr><th>{k}</th><td>{_esc(val)}</td></tr>" for k, val in [
                 ("Fichier", d["file_name"]), ("Organisation", d["company_name"] or "non identifiée"),
                 ("Type / langue", f"{d['doc_type']} / {d['language']}"),
                 ("Pages (dont OCR)", f"{d['n_pages']} ({d['ocr_pages']})"),
                 ("Empreinte SHA-256", d["sha256"]), ("Analysé le", d["created_at"])]),
             "</table>"]
    summary = (f"Le document est jugé <b>{label}</b> (score {score}/100, gravité {severity(score).lower()}), "
               f"sur {d['tox_coverage'] or 0:.0%} du texte analysé. ")
    if legal:
        summary += f"{len(legal)} clause(s) relèvent de l'axe abus juridique, dont {established} abus établi(s). "
    eth = [f for f in fnd if f["axis"] == "toxicite_ethique"]
    if eth:
        summary += f"{len(eth)} passage(s) relèvent de la toxicité éthique. "
    if not legal and not eth:
        summary += "Aucun passage problématique n'a été prouvé sur les axes bloquants. "
    if issues:
        summary += f"{len(issues)} point(s) de contrôle (incohérences, contradictions, injection, incomplétude) sont signalés. "
    summary += f"Verdict après revue humaine : {reviewed}" + (f" ; verdict corrigé par un humain : {human}." if human else ".")
    parts += ["<h2>2. Résumé exécutif</h2>", f"<p>{summary}</p>"]

    dims = dimension_scores([(f["category"], f["score"]) for f in fnd])
    parts += ["<h2>3. Analyse multidimensionnelle</h2><table><tr><th>Dimension</th><th>Gravité max. (/100)</th>"
              "<th>Constats</th></tr>"]
    for name, val in dims.items():
        n = sum(f["category"] in DIMENSIONS[name] for f in fnd)
        parts.append(f"<tr><td>{name}</td><td>{round(100 * val)}</td><td>{n}</td></tr>")
    parts.append("</table><p class='muted'>La complexité est un indicateur séparé : elle n'entre pas dans le verdict.</p>")

    parts.append("<h2>4. Clauses et passages problématiques (preuves)</h2>")
    if not fnd:
        parts.append("<p>Aucun constat.</p>")
    for i, f in enumerate([f for f in fnd if f["axis"] != "complexite"], 1):
        rev = cur.get(("finding", f["id"], "review"))
        cat = cur.get(("finding", f["id"], "category"), f["category"])
        status = ("abus établi (" + _esc(f["legal_basis"]) + ")" if f["status"] == "etabli" else
                  "risque juridique" if f["axis"] == "abus_juridique" else _esc(f["axis"]))
        parts.append(f"<p><b>{i}. {_esc(CATEGORY_LABEL.get(cat, cat))}</b> — {status} — gravité {f['score']:.2f}"
                     f"{' — ' + _esc(f['nature']) if f.get('nature') else ''} — page {f['page']}"
                     f"{' — revue humaine : ' + rev if rev else ''}</p>"
                     f"<p class='quote'>« {_esc(f['quote'])} »</p><p class='muted'>{_esc(f['rationale'])}</p>")

    if issues:
        parts.append("<h2>5. Contrôles de cohérence</h2><table><tr><th>Type</th><th>Description</th><th>Preuve</th></tr>")
        for it in issues:
            proof = " / ".join(f"p.{it[f'page_{x}']} « {_esc(it[f'quote_{x}'])} »" for x in "ab" if it.get(f"quote_{x}"))
            parts.append(f"<tr><td>{_esc(it['kind'])}</td><td>{_esc(it['message'])}</td><td>{proof}</td></tr>")
        parts.append("</table>")

    prov = conn.execute("SELECT field, value, page, quote FROM field_provenance WHERE document_id=? ORDER BY rowid",
                        (did,)).fetchall()
    applicable = FIELDS_BY_TYPE.get(d["doc_type"], list(FIELD_MODELS))
    parts.append(f"<h2>6. Données structurées extraites</h2><p class='muted'>{len({p['field'] for p in prov})} champ(s) prouvé(s) "
                 f"sur {len(applicable)} applicable(s) à ce type de document.</p>")
    if prov:
        parts.append("<table><tr><th>Champ</th><th>Valeur</th><th>Page</th><th>Citation</th></tr>")
        parts += [f"<tr><td>{_esc(p['field'])}</td><td>{_esc(p['value'])}</td><td>{_esc(p['page'])}</td>"
                  f"<td>{_esc(p['quote'])}</td></tr>" for p in prov]
        parts.append("</table>")

    cats = list(dict.fromkeys(f["category"] for f in fnd))
    parts.append("<h2>7. Recommandations</h2><ul>")
    parts += [f"<li><b>{_esc(CATEGORY_LABEL.get(c, c))}</b> : {RECOMMENDATION.get(c, 'À examiner par un expert.')}</li>" for c in cats] or ["<li>Aucune.</li>"]
    parts.append("</ul><h2>8. Limites</h2><ul>" + "".join(f"<li>{x}</li>" for x in LIMITS))
    warns = json.loads(d["warnings"] or "[]")
    if warns:
        parts.append(f"<li>Avertissements du traitement : {len(warns)} (voir l'application).</li>")
    parts.append("</ul>")
    return _pdf("".join(parts))


def _pdf(body: str) -> bytes:
    story = fitz.Story(html=f"<html><body>{body}</body></html>", user_css=CSS)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    rect, where = fitz.paper_rect("a4"), fitz.paper_rect("a4") + (40, 50, -40, -50)
    more = True
    while more:
        dev = writer.begin_page(rect)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()
