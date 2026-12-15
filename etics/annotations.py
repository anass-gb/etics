"""Human-in-the-loop : annotations humaines stockées À PART des prédictions (jamais écrasées), avec historique.

Une annotation = (cible, champ, valeur prédite, valeur corrigée, annotateur, date). La valeur en vigueur est la plus
récente. Seule l'interface (action d'une personne nommée) écrit ici : aucune annotation n'est produite par l'IA."""
import json
import sqlite3

from . import db
from .schema import Axis, Evidence, Finding
from .toxicity import CATEGORIES, aggregate

TARGETS = {"finding": {"review", "category"}, "field_provenance": {"review", "value"}, "document": {"verdict"}}
REVIEWS = {"confirme", "ecarte", "a_revoir"}
VERDICTS = {"toxique", "non_toxique", "indetermine"}
AXIS_OF = {c: a.value for a, cats in CATEGORIES.items() for c in cats} | {"lisibilite_faible": "complexite"}


def annotate(conn: sqlite3.Connection, document_id: int, target: str, target_id: int, field: str, corrected: str,
             annotator: str, comment: str = "", predicted: str | None = None) -> int:
    annotator = (annotator or "").strip()
    if not annotator:
        raise ValueError("Nom de l'annotateur obligatoire")
    if target not in TARGETS or field not in TARGETS[target]:
        raise ValueError("Cible d'annotation invalide")
    if field == "review" and corrected not in REVIEWS:
        raise ValueError("Décision invalide")
    if field == "category" and corrected not in AXIS_OF:
        raise ValueError("Catégorie hors grille")
    if field == "verdict" and corrected not in VERDICTS:
        raise ValueError("Verdict invalide")
    return db.insert(conn, "annotation", {"document_id": document_id, "target": target, "target_id": target_id,
                                          "field": field, "predicted": predicted, "corrected": corrected,
                                          "annotator": annotator, "comment": comment.strip()})


def current(conn: sqlite3.Connection, document_id: int) -> dict[tuple[str, int, str], str]:
    """Valeur en vigueur par (cible, id, champ) : la dernière annotation."""
    rows = conn.execute("SELECT target, target_id, field, corrected FROM annotation WHERE document_id=? ORDER BY id",
                        (document_id,)).fetchall()
    return {(r[0], r[1], r[2]): r[3] for r in rows}


def history(conn: sqlite3.Connection, document_id: int | None = None) -> list[dict]:
    sql = ("SELECT a.id, a.created_at, d.file_name, a.target, a.target_id, a.field, a.predicted, a.corrected, "
           "a.annotator, a.comment FROM annotation a JOIN document d ON d.id=a.document_id")
    rows = conn.execute(sql + (" WHERE a.document_id=?" if document_id else "") + " ORDER BY a.id DESC",
                        (document_id,) if document_id else ()).fetchall()
    return [dict(r) for r in rows]


def reviewed_findings(conn: sqlite3.Connection, did: int) -> list[Finding]:
    """Constats après revue : écartés retirés, catégories corrigées appliquées (l'axe suit la catégorie)."""
    cur = current(conn, did)
    out = []
    for r in conn.execute("SELECT id, axis, category, score, page, quote FROM finding WHERE document_id=?", (did,)):
        if cur.get(("finding", r["id"], "review")) == "ecarte":
            continue
        cat = cur.get(("finding", r["id"], "category"), r["category"])
        out.append(Finding(axis=Axis(AXIS_OF.get(cat, r["axis"])), category=cat, score=r["score"],
                           evidence=Evidence(page=r["page"], quote=r["quote"])))
    return out


def reviewed_verdict(conn: sqlite3.Connection, did: int, cfg: dict):
    """Verdict recalculé avec la même règle que le verdict automatique, sur les constats après revue."""
    cov = conn.execute("SELECT tox_coverage FROM document WHERE id=?", (did,)).fetchone()[0] or 0.0
    return aggregate(reviewed_findings(conn, did), cov, cfg)


def human_verdict(conn: sqlite3.Connection, did: int) -> str | None:
    return current(conn, did).get(("document", did, "verdict"))


def export(conn: sqlite3.Connection) -> str:
    """JSONL : une annotation par ligne, prédiction et correction côte à côte (réutilisable comme gold)."""
    rows = conn.execute(
        "SELECT a.*, d.file_name, d.sha256, f.quote, f.page, f.axis AS predicted_axis FROM annotation a "
        "JOIN document d ON d.id=a.document_id LEFT JOIN finding f ON a.target='finding' AND f.id=a.target_id "
        "ORDER BY a.id").fetchall()
    return "\n".join(json.dumps({**dict(r), "source": "humain"}, ensure_ascii=False) for r in rows)
