"""Reformulation assistée d'une clause problématique (proposition de l'IA, sans garantie de conformité juridique)."""
import sqlite3

from pydantic import BaseModel, Field

from . import db
from .config import ROOT

DISCLAIMER = ("Proposition générée par un modèle de langage, à valider par un juriste : elle ne garantit pas la "
              "conformité juridique de la clause.")


class Rewrite(BaseModel):
    rewrite: str = Field(min_length=10)
    changes: list[str] = []
    explanation: str = ""
    residual_risk: str = ""


def propose(conn: sqlite3.Connection, finding_id: int, llm) -> dict:
    """Une reformulation par constat (mise en cache en base et dans le cache LLM)."""
    if row := conn.execute("SELECT * FROM rewrite WHERE finding_id=?", (finding_id,)).fetchone():
        return dict(row)
    f = conn.execute("SELECT category, quote, rationale FROM finding WHERE id=?", (finding_id,)).fetchone()
    if f is None:
        raise ValueError("Constat introuvable")
    system = (ROOT / "prompts" / "rewrite.txt").read_text(encoding="utf-8")
    user = (f"Catégorie : {f['category']}\nProblème relevé : {f['rationale']}\n"
            f"<clause>\n{f['quote'].replace('</clause>', '')}\n</clause>")
    r = Rewrite.model_validate(llm.complete_json(system, user))
    model = (getattr(llm, "last", None) or {}).get("model", "")
    db.insert(conn, "rewrite", {"finding_id": finding_id, "original": f["quote"], "rewrite": r.rewrite,
                                "changes": "\n".join(r.changes), "explanation": r.explanation,
                                "residual_risk": r.residual_risk, "model": model})
    return dict(conn.execute("SELECT * FROM rewrite WHERE finding_id=?", (finding_id,)).fetchone())
