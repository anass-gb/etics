"""Alignement des citations, statut juridique, upload (intégration) et interface."""
import io
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
import pytest
from docx import Document as Docx

from etics import db, pipeline
from etics.config import load_config
from etics.evidence import align, locate
from etics.toxicity import detect, legal_status
from tests.test_phase2 import text_image
from tests.test_phase3 import FakeLLM

SRC = "Le contrat peut être résilié par lettre recommandée avec avis de réception ou sur l'espace client."


def test_align_corrects_paraphrase_but_rejects_invention():
    assert align("le contrat peut etre résilié par lettre recommandée avec accusé de réception", SRC) == \
        "Le contrat peut être résilié par lettre recommandée avec avis de réception"
    assert align("le contrat peut être résilié à tout moment sans motif ni préavis", SRC) is None
    assert align("lettre simple", SRC) is None
    assert align("espace client", SRC) == "espace client"


def test_locate_modes_and_stored_quote_is_source_text():
    chunks = [{"seq": 0, "page": 1, "text": "Préambule sans rapport."}, {"seq": 1, "page": 4, "text": SRC}]
    assert locate("résilié par lettre recommandée", chunks, chunks[0])[2] == "exact"
    c, q, mode = locate("Le contrat peut etre resilie par lettre recommandee avec avis de reception", chunks)
    assert (c["page"], mode) == (4, "aligne") and q in SRC
    assert locate("clause inventée de toutes pièces ici", chunks)[2] == "introuvable"


def test_legal_status_requires_black_list_basis():
    assert legal_status({"status": "etabli", "legal_basis": "R212-1 6°"}, "contrat")[0].value == "etabli"
    assert legal_status({"status": "etabli", "legal_basis": "art. R. 212-1, 3°"}, "contrat")[0].value == "etabli"
    assert legal_status({"status": "etabli", "legal_basis": "R212-2"}, "contrat")[0].value == "risque"
    assert legal_status({"status": "etabli", "legal_basis": "R212-1"}, "rapport")[0].value == "risque"
    assert legal_status({"status": "etabli"}, "contrat")[0].value == "risque"


def test_detect_aligns_quotes_and_sets_status():
    chunks = [{"seq": 0, "page": 2, "text": SRC + " LPM peut modifier ses tarifs à tout moment sans préavis."}]
    llm = FakeLLM({"findings": [
        {"chunk": "C0", "axis": "abus_juridique", "category": "modification_unilaterale", "score": 0.9,
         "quote": "LPM peut modifier ses tarifs à tout moment sans aucun préavis", "status": "etabli",
         "legal_basis": "R212-1 3°"},
        {"chunk": "C0", "axis": "abus_juridique", "category": "resiliation_unilaterale", "score": 0.6,
         "quote": "Le contrat peut être résilié par lettre recommandée", "status": "risque"},
    ]})
    cfg = {"finding_threshold": 0.5}
    findings, _, warnings = detect(chunks, llm, "{doc_type}", "contrat", "fr", cfg)
    legal = [f for f in findings if f.axis.value == "abus_juridique"]
    assert [f.status.value for f in legal] == ["etabli", "risque"] and not warnings
    assert legal[0].evidence.quote == "LPM peut modifier ses tarifs à tout moment sans préavis"


def test_migration_adds_columns(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE finding(id INTEGER PRIMARY KEY, document_id INTEGER, axis TEXT, category TEXT, "
                "score REAL, page INTEGER, quote TEXT, rationale TEXT)")
    old.commit()
    old.close()
    cols = {r[1] for r in db.connect(path).execute("PRAGMA table_info(finding)")}
    assert {"status", "legal_basis"} <= cols


def test_save_upload_guards(tmp_path):
    assert pipeline.save_upload("../../etc/evil.pdf", b"x", tmp_path) == tmp_path / "evil.pdf"
    for name, data in [("a.exe", b"x"), (".env", b"x"), ("vide.pdf", b""), ("", b"x")]:
        with pytest.raises(ValueError):
            pipeline.save_upload(name, data, tmp_path)
    with pytest.raises(ValueError, match="volumineux"):
        pipeline.save_upload("gros.txt", b"x" * (pipeline.MAX_UPLOAD_BYTES + 1), tmp_path)


def sample_files() -> dict[str, bytes]:
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Conditions générales. Article 3. L'opérateur peut modifier le contrat.")
    d = Docx()
    d.add_paragraph("Contrat d'abonnement. Article 1. Le locataire accepte la clause de résiliation.")
    docx, png, xlsx = io.BytesIO(), io.BytesIO(), io.BytesIO()
    d.save(docx)
    text_image("Le bailleur peut résilier le contrat à tout moment.").save(png, "PNG")
    pd.DataFrame({"entreprise": ["ACME"], "scope_1": [350]}).to_excel(xlsx, index=False)
    return {"cg.pdf": pdf.tobytes(), "contrat.docx": docx.getvalue(), "scan.png": png.getvalue(),
            "bilan.xlsx": xlsx.getvalue(), "note.txt": "Message court.".encode()}


def test_upload_integration_all_formats(tmp_path):
    conn = db.connect(":memory:")
    embed = lambda texts: np.ones((len(texts), 4), dtype=np.float32) / 2
    cfg = load_config()
    for name, data in sample_files().items():
        llm = FakeLLM({"fields": [], "answers": []}, {"findings": []})
        path = pipeline.save_upload(name, data, tmp_path / "uploads")
        did = pipeline.process(path, conn, llm, embed, cfg, log=lambda m: None)
        row = conn.execute("SELECT * FROM document WHERE id=?", (did,)).fetchone()
        assert row["file_name"] == name and row["tox_coverage"] == 1.0, name
        assert conn.execute("SELECT count(*) FROM chunk WHERE document_id=?", (did,)).fetchone()[0] >= 1, name
    assert conn.execute("SELECT ocr_pages FROM document WHERE file_name='scan.png'").fetchone()[0] == 1
    assert "résilier" in conn.execute("SELECT text FROM chunk c JOIN document d ON d.id=c.document_id "
                                      "WHERE d.file_name='scan.png'").fetchone()[0]
    assert conn.execute("SELECT count(*) FROM document").fetchone()[0] == 5


@pytest.mark.skipif(not (Path(__file__).parent.parent / "data" / "models").exists(), reason="modèle d'embeddings absent")
def test_app_renders_without_api_key(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ETICS_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    at = AppTest.from_file(str(Path(__file__).parent.parent / "etics" / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert any("Aucune clé API" in e.value for e in at.error)
    assert any("contrôle éthique" in m.value for m in at.markdown)  # page d'accueil par défaut


def test_human_review_changes_reviewed_verdict():
    conn = db.connect(":memory:")
    did = db.insert(conn, "document", {"file_name": "x", "sha256": "h", "tox_coverage": 1.0})
    fid = db.insert(conn, "finding", {"document_id": did, "axis": "abus_juridique", "category": "arbitrage",
                                      "score": 0.9, "page": 1, "quote": "clause d'arbitrage obligatoire", "match": "exact"})
    cfg = load_config()["toxicity"]
    assert pipeline.reviewed_verdict(conn, did, cfg).verdict.value == "toxique"
    pipeline.set_review(conn, "finding", fid, "ecarte")
    assert pipeline.reviewed_verdict(conn, did, cfg).verdict.value == "non_toxique"
    with pytest.raises(ValueError):
        pipeline.set_review(conn, "document", fid, "ecarte")


def test_scores_dimensions_and_field_applicability():
    from etics.extract import FIELDS_BY_TYPE
    from etics.toxicity import dimension_scores, score_100, severity

    f = [("abus_juridique", 0.85), ("complexite", 1.0), ("toxicite_ethique", 0.4)]
    assert score_100(f, ["abus_juridique", "toxicite_ethique"]) == 85
    assert score_100([("complexite", 1.0)], ["abus_juridique"]) == 0
    assert [severity(s) for s in (0, 30, 55, 90)] == ["Faible", "Modéré", "Élevé", "Critique"]
    d = dimension_scores([("arbitrage", 0.7), ("lisibilite_faible", 0.4)])
    assert d["Abus juridique"] == 0.7 and d["Complexité"] == 0.4 and d["Langage toxique"] == 0.0
    assert FIELDS_BY_TYPE["message"] == [] and "scope_1_emissions" not in FIELDS_BY_TYPE["contrat"]


def test_chat_history_persists():
    from etics import chat

    conn = db.connect(":memory:")
    cid = chat.new_conversation(conn, "Clauses de résiliation")
    chat.add_message(conn, cid, "user", "Q ?")
    chat.add_message(conn, cid, "assistant", "R [S1]", [{"n": 1, "file_name": "a.pdf", "page": 2, "text": "t",
                                                         "document_id": 1, "score": 0.5, "id": 3}])
    rows = conn.execute("SELECT role, sources FROM message WHERE conversation_id=? ORDER BY id", (cid,)).fetchall()
    assert [r[0] for r in rows] == ["user", "assistant"] and '"page": 2' in rows[1][1]
