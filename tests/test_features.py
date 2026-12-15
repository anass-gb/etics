"""Priorité 3 : lecteur surligné, rapport d'audit PDF, reformulation, annotations humaines, comparaison."""
import json
import unicodedata

import pymupdf as fitz
import pytest

from etics import annotations, compare, db, pipeline, report, rewrite, viewer
from tests.test_phase3 import FakeLLM

CFG = {"finding_threshold": 0.5, "min_coverage": 0.8, "blocking_axes": ["abus_juridique", "toxicite_ethique"]}
QUOTE = "LPM peut modifier le contrat à tout moment sans préavis"


def _doc(conn):
    did = db.insert(conn, "document", {"file_name": "cga.pdf", "sha256": "h", "doc_type": "contrat", "language": "fr",
                                       "n_pages": 1, "ocr_pages": 0, "tox_coverage": 1.0, "warnings": "[]"})
    db.insert(conn, "toxicity", {"document_id": did, "axis": "global", "verdict": "toxique", "model": "fake"})
    fid = db.insert(conn, "finding", {"document_id": did, "axis": "abus_juridique", "category": "modification_unilaterale",
                                      "score": 0.9, "page": 1, "quote": QUOTE, "rationale": "Modification sans préavis.",
                                      "status": "risque", "match": "exact", "nature": "explicite"})
    return did, fid


def test_viewer_highlights_quote(tmp_path):
    pdf = tmp_path / "c.pdf"
    d = fitz.open()
    d.new_page().insert_text((50, 80), "Article 2. " + QUOTE + ".", fontsize=9)
    d.save(pdf)
    png, n, found = viewer.render_page(pdf, 1, [(QUOTE, "Critique"), ("phrase absente du document", "Faible")])
    assert png[:4] == b"\x89PNG" and n == 1 and found == 1
    import hashlib
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert viewer.find_file("c.pdf", sha, str(pdf)) == pdf and viewer.find_file("c.pdf", "autre", str(pdf)) is None


def test_annotations_are_separate_and_drive_reviewed_verdict():
    conn = db.connect(":memory:")
    did, fid = _doc(conn)
    with pytest.raises(ValueError):
        annotations.annotate(conn, did, "finding", fid, "review", "ecarte", annotator="  ")
    with pytest.raises(ValueError):
        annotations.annotate(conn, did, "finding", fid, "category", "inventee", annotator="A. Expert")
    annotations.annotate(conn, did, "finding", fid, "category", "lisibilite_faible", "A. Expert", predicted="modification_unilaterale")
    assert annotations.reviewed_verdict(conn, did, CFG).verdict.value == "non_toxique"   # recatégorisé en complexité
    assert conn.execute("SELECT category FROM finding WHERE id=?", (fid,)).fetchone()[0] == "modification_unilaterale"
    annotations.annotate(conn, did, "finding", fid, "category", "modification_unilaterale", "B. Juriste")
    pipeline.set_review(conn, "finding", fid, "ecarte", annotator="B. Juriste")
    assert annotations.reviewed_verdict(conn, did, CFG).verdict.value == "non_toxique"
    annotations.annotate(conn, did, "document", did, "verdict", "toxique", "B. Juriste", comment="clause réelle")
    assert annotations.human_verdict(conn, did) == "toxique"
    hist = annotations.history(conn, did)
    assert len(hist) == 4 and hist[0]["field"] == "verdict"
    lines = [json.loads(x) for x in annotations.export(conn).splitlines()]
    assert len(lines) == 4 and all(x["source"] == "humain" and x["annotator"] for x in lines)


def test_rewrite_is_validated_and_stored():
    conn = db.connect(":memory:")
    did, fid = _doc(conn)
    llm = FakeLLM({"rewrite": "LPM peut modifier le contrat après une information préalable d'un mois ; le client peut "
                              "alors résilier sans frais.", "changes": ["préavis d'un mois", "résiliation sans frais"],
                   "explanation": "Rééquilibre.", "residual_risk": "Durée à valider."})
    r = rewrite.propose(conn, fid, llm)
    assert r["original"] == QUOTE and "préavis d'un mois" in r["changes"]
    assert "<clause>" in llm.prompts[0]
    assert rewrite.propose(conn, fid, FakeLLM())["rewrite"] == r["rewrite"]          # réutilisée, aucun nouvel appel
    with pytest.raises(Exception):
        rewrite.propose(conn, db.insert(conn, "finding", {"document_id": did, "axis": "abus_juridique", "category":
                        "arbitrage", "score": .6, "page": 1, "quote": "q", "rationale": "r"}), FakeLLM({"rewrite": ""}))


def test_audit_report_pdf():
    conn = db.connect(":memory:")
    did, fid = _doc(conn)
    db.insert(conn, "issue", {"document_id": did, "kind": "contradiction", "message": "Deux préavis.",
                              "page_a": 1, "quote_a": "30 jours", "page_b": 2, "quote_b": "90 jours"})
    pdf = report.build(conn, did, CFG)
    text = unicodedata.normalize("NFKC", "".join(p.get_text() for p in fitz.open(stream=pdf, filetype="pdf")))
    for expected in ("Rapport d'audit ETICS", "TOXIQUE", "Modification unilatérale", "Recommandations", "Limites",
                     "Deux préavis", "90/100"):
        assert expected in text.replace("\n", " "), expected


def test_compare_versions_duplicates_and_cross_contradictions():
    a = [{"seq": 0, "page": 1, "text": "Article 1. Le préavis de résiliation est de trente jours calendaires.\n\n"
                                       "Article 2. Les données sont conservées pendant un an maximum."}]
    b = [{"seq": 0, "page": 1, "text": "Article 1. Le préavis de résiliation est de quatre-vingt-dix jours calendaires.\n\n"
                                       "Article 3. Tout litige relève exclusivement du tribunal de Paris."}]
    d = compare.diff_versions(a, b)
    assert d["modified"] and "quatre-vingt-dix" in d["modified"][0]["after"]
    assert any("tribunal" in x for x in d["added"]) and any("conservées" in x for x in d["removed"])
    t = "Le présent contrat est conclu pour une durée indéterminée entre les parties signataires " * 5
    assert compare.duplicates({1: t, 2: t + " fin", 3: "texte totalement différent sans rapport aucun avec le reste"}) \
        == [(1, 2, compare.duplicates({1: t, 2: t + " fin"})[0][2])]
    rows = [{"file_name": "a.pdf", "company_name": "ACME SAS", "siren": "1", "report_year": 2023, "scope_1_emissions": 10},
            {"file_name": "b.pdf", "company_name": "Acme SAS", "siren": "2", "report_year": 2024, "scope_1_emissions": 50}]
    assert [c["field"] for c in compare.cross_contradictions(rows, ["siren"])] == ["siren"]
    assert compare.cross_contradictions(rows, ["scope_1_emissions"], by_year=True) == []   # années différentes
