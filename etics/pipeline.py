"""Orchestration (agent) : lecture → filtres → index → extraction groupée → toxicité → BD.

Une erreur d'une étape LLM n'arrête pas le traitement : elle est enregistrée et rend le verdict « indéterminé »."""
import json
import sqlite3
from pathlib import Path

import yaml

from . import db, examples, filters, index, ingest, security, validate
from .config import ROOT
from .extract import FIELD_MODELS, FIELDS_BY_TYPE, extract
from .llm import LLM
from .toxicity import aggregate, detect

PROMPTS = ROOT / "prompts"


class _NotApplicable(Exception):
    pass


MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def save_upload(name: str, data: bytes, folder: Path) -> Path:
    """Frontière de confiance : nom de fichier réduit à son nom de base, extension et taille contrôlées."""
    safe = Path(name).name.strip()
    if not safe or safe.startswith("."):
        raise ValueError("Nom de fichier invalide")
    if Path(safe).suffix.lower() not in ingest.SUPPORTED:
        raise ValueError(f"Format non pris en charge : {Path(safe).suffix}")
    if not data:
        raise ValueError("Fichier vide")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Fichier trop volumineux (> {MAX_UPLOAD_BYTES // 2**20} Mo)")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / safe
    path.write_bytes(data)
    return path


def load_questions() -> dict[str, str]:
    return yaml.safe_load((ROOT / "questions.yaml").read_text(encoding="utf-8"))


def doc_chunks(conn: sqlite3.Connection, document_id: int) -> list[dict]:
    rows = conn.execute("SELECT seq, page, text FROM chunk WHERE document_id=? ORDER BY seq", (document_id,))
    return [dict(r) for r in rows]


def process(path: str | Path, conn: sqlite3.Connection, llm: LLM, embed, cfg: dict, log=print, force: bool = False) -> int:
    """`force` retraite un document déjà en base (le cache LLM évite de repayer les appels réussis)."""
    doc = ingest.load(path)
    if row := conn.execute("SELECT id FROM document WHERE sha256=?", (doc.sha256,)).fetchone():
        if not force:
            log(f"{doc.name} : déjà traité (document {row['id']})")
            return row["id"]
        n_ann = conn.execute("SELECT count(*) FROM annotation WHERE document_id=?", (row["id"],)).fetchone()[0]
        if n_ann:
            raise ValueError(f"{doc.name} : retraitement refusé, {n_ann} annotation(s) humaine(s) seraient perdues "
                             "(exportez-les depuis la page Annotations, puis supprimez-les avant de retraiter)")
        oid = conn.execute("SELECT organization_id FROM document WHERE id=?", (row["id"],)).fetchone()[0]
        with conn:
            conn.execute("DELETE FROM document WHERE id=?", (row["id"],))
            conn.execute("DELETE FROM organization WHERE id=?", (oid,))
    doc = filters.clean(doc)
    text = doc.text
    lang, dtype = filters.language(text), filters.doc_type(text)
    warnings = list(doc.warnings)
    log(f"{doc.name} : {len(doc.pages)} pages ({sum(p.ocr for p in doc.pages)} OCR), langue={lang}, type={dtype}")
    did = db.insert(conn, "document", {
        "file_name": doc.name, "file_type": doc.file_type, "doc_type": dtype, "language": lang,
        "n_pages": len(doc.pages), "ocr_pages": sum(p.ocr for p in doc.pages), "sha256": doc.sha256,
        "path": str(Path(path).resolve()),
    })
    index.store(conn, did, index.chunk(doc), embed)
    chunks = doc_chunks(conn, did)
    log(f"{len(chunks)} passages indexés")
    issues = []
    if injections := security.detect_injection(chunks):
        warnings.append(f"tentative d'injection de prompt détectée ({len(injections)} passage(s)) : ignorée par l'analyse")
        issues += [{"kind": "injection", "message": "Instruction adressée au modèle d'IA dans le document (ignorée).",
                    "page_a": i["page"], "quote_a": i["quote"]} for i in injections]
    empty = [p.number for p in doc.pages if len(p.text.strip()) < 25]
    if empty:
        issues.append({"kind": "incomplet", "message": f"{len(empty)} page(s) sans texte exploitable, même après OCR : "
                       + ", ".join(map(str, empty[:20])) + ("…" if len(empty) > 20 else "")})

    def search(queries):
        hits = [h for q in queries for h in index.search(conn, q, embed, k=3, document_ids=[did])]
        seq = {r["id"]: r["seq"] for r in conn.execute("SELECT id, seq FROM chunk WHERE document_id=?", (did,))}
        return [{"seq": seq[h["id"]], "page": h["page"], "text": h["text"]} for h in sorted(hits, key=lambda h: -h["score"])]

    fields = FIELDS_BY_TYPE.get(dtype, list(FIELD_MODELS))
    try:
        if not fields:
            raise _NotApplicable
        ex = extract(chunks, load_questions(), llm, search, (PROMPTS / "extract.txt").read_text(encoding="utf-8"), fields)
        save_extraction(conn, did, doc.name, ex)
        issues += validate.consistency(ex["fields"])
        if ex["context_share"] < 1:
            warnings.append(f"extraction : {ex['context_share']:.0%} du texte transmis au LLM (passages les plus pertinents)")
        warnings += [f"extraction rejetée : {f} = {v!r} ({r})" for f, v, r in ex["rejected"]]
        log(f"extraction : {len(ex['fields'])} champs prouvés, {len(ex['missing'])} manquants, {len(ex['rejected'])} rejetés")
    except _NotApplicable:
        log(f"extraction : non applicable au type « {dtype} »")
    except Exception as e:
        warnings.append(f"extraction impossible : {e}")
        log(f"extraction impossible : {e}")

    contradictions = []
    # Approche M7 (exemples annotés récupérés) : désactivée par défaut, voir results/m7_engine.json.
    store = examples.from_unfair_tos(ROOT / "data" / "eval", embed) if cfg["toxicity"].get("rag_examples") else None
    findings, coverage, tox_warn = detect(chunks, llm, (PROMPTS / "toxicity.txt").read_text(encoding="utf-8"),
                                          dtype, lang, cfg["toxicity"], contradictions, examples=store)
    issues += contradictions
    if coverage < 1:
        issues.append({"kind": "incomplet", "message": f"Analyse de toxicité partielle : {coverage:.0%} du texte analysé."})
    for i in issues:
        db.insert(conn, "issue", {"document_id": did, **i})
    warnings += tox_warn
    model = ",".join(m for _, m, _ in llm.backends)
    result = aggregate(findings, coverage, cfg["toxicity"], model=model)
    save_toxicity(conn, did, result)
    with conn:
        conn.execute("UPDATE document SET warnings=?, tox_coverage=? WHERE id=?",
                     (json.dumps(warnings, ensure_ascii=False), coverage, did))
    log(f"toxicité : {result.verdict.value} (couverture {coverage:.0%}, {len(findings)} constats)")
    return did


def save_extraction(conn: sqlite3.Connection, did: int, file_name: str, ex: dict) -> None:
    f = ex["fields"]
    org = {k: f[k] for k in ORG_COLS if k in f}
    oid = db.insert(conn, "organization", org) if org.get("company_name") else None
    rep = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v) for k, v in f.items() if k not in ORG_COLS}
    rep.update({"document_id": did, "report_source": file_name})
    with conn:
        conn.execute("UPDATE document SET organization_id=? WHERE id=?", (oid, did))
    db.insert(conn, "report", rep, replace=True)
    for p in ex["provenance"]:
        db.insert(conn, "field_provenance", {"document_id": did, **p})
    for field, question in ex["missing"]:
        db.insert(conn, "missing_info", {"document_id": did, "field": field, "question": question})
    for qid, a in ex["answers"].items():
        db.insert(conn, "question_answer", {"document_id": did, "question_id": qid, "answer": a["answer"],
                                            "page": a["page"], "quote": a["quote"]}, replace=True)


def save_toxicity(conn: sqlite3.Connection, did: int, result) -> None:
    for a in result.axes:
        db.insert(conn, "toxicity", {"document_id": did, "axis": a.axis.value, "score": a.score,
                                     "verdict": a.verdict.value, "model": result.model}, replace=True)
        for f in a.findings:
            db.insert(conn, "finding", {"document_id": did, "axis": a.axis.value, "category": f.category,
                                        "score": f.score, "page": f.evidence.page, "quote": f.evidence.quote,
                                        "rationale": f.rationale, "status": f.status and f.status.value,
                                        "legal_basis": f.legal_basis, "match": f.match, "nature": f.nature})
    db.insert(conn, "toxicity", {"document_id": did, "axis": "global", "score": None,
                                 "verdict": result.verdict.value, "model": result.model}, replace=True)



def set_review(conn: sqlite3.Connection, table: str, rowid: int, decision: str, annotator: str = "utilisateur",
               comment: str = "") -> None:
    """Revue humaine d'un constat ou d'une valeur extraite, enregistrée comme annotation (la prédiction reste intacte)."""
    from . import annotations

    did = conn.execute(f"SELECT document_id FROM {table} WHERE rowid=?", (rowid,)).fetchone() \
        if table in {"finding", "field_provenance"} else None
    if did is None:
        raise ValueError("Revue invalide")
    annotations.annotate(conn, did[0], table, rowid, "review", decision, annotator, comment)


def reviewed_verdict(conn: sqlite3.Connection, did: int, cfg: dict):
    from . import annotations

    return annotations.reviewed_verdict(conn, did, cfg)


ORG_COLS = ["company_name", "siren", "vat_number", "country", "region", "industry_sector", "company_size",
            "number_of_employees"]


def save_manual_answer(conn: sqlite3.Connection, did: int, field: str, value, missing_rowid: int) -> None:
    """Réponse de l'utilisateur à une question de l'agent ; provenance marquée « saisie utilisateur »."""
    if field not in FIELD_MODELS:
        raise ValueError(f"Champ inconnu : {field}")
    stored = json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
    if field in ORG_COLS:
        oid = conn.execute("SELECT organization_id FROM document WHERE id=?", (did,)).fetchone()[0]
        if oid is None:
            oid = db.insert(conn, "organization", {field: stored})
            with conn:
                conn.execute("UPDATE document SET organization_id=? WHERE id=?", (oid, did))
        else:
            with conn:
                conn.execute(f"UPDATE organization SET {field}=? WHERE id=?", (stored, oid))
    else:
        if not conn.execute("SELECT 1 FROM report WHERE document_id=?", (did,)).fetchone():
            db.insert(conn, "report", {"document_id": did})
        with conn:
            conn.execute(f"UPDATE report SET {field}=? WHERE document_id=?", (stored, did))
    db.insert(conn, "field_provenance", {"document_id": did, "field": field, "value": str(value), "page": None,
                                         "quote": "saisie utilisateur", "match": "utilisateur", "review": "confirme"})
    with conn:
        conn.execute("DELETE FROM missing_info WHERE rowid=?", (missing_rowid,))


if __name__ == "__main__":
    import sys

    from .config import load_config
    from .index import Embedder

    cfg = load_config()
    llm = LLM(cfg["llm_cache_dir"])
    conn = db.connect(ROOT / cfg["db_path"])
    embed = Embedder(cfg["embedding_model"])
    force = "--force" in sys.argv
    for p in [a for a in sys.argv[1:] if a != "--force"]:
        process(p, conn, llm, embed, cfg, force=force)
    print(f"appels LLM effectués : {llm.calls}")
