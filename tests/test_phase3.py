import json

import numpy as np

from etics import db, pipeline
from etics.config import load_config
from etics.evidence import number_in, quote_in
from etics.extract import extract
from etics.schema import Axis, Verdict
from etics.toxicity import detect, readability

CHUNKS = [
    {"seq": 0, "page": 1, "text": "ACME Télécom SAS, société au capital de 1 000 €. Chiffre d'affaires 2024 : 23,8 M€."},
    {"seq": 1, "page": 2, "text": "ACME peut modifier à tout moment et sans préavis les présentes conditions."},
]
CFG = {"finding_threshold": 0.5, "min_coverage": 0.8, "blocking_axes": ["toxicite_ethique", "abus_juridique"]}


class FakeLLM:
    """Mock du LLM (tests uniquement) : renvoie des réponses prédéfinies, ou échoue."""

    def __init__(self, *responses):
        self.responses, self.backends, self.prompts = list(responses), [("fake", "fake-model", None)], []

    def complete_json(self, system, user):
        self.prompts.append(user)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_evidence_helpers():
    assert quote_in("modifier à tout moment … les présentes", CHUNKS[1]["text"])
    assert quote_in("ACME peut  modifier\nà tout moment", CHUNKS[1]["text"])
    assert not quote_in("ACME peut résilier", CHUNKS[1]["text"])
    assert not quote_in("ok", "ok")
    assert number_in(23800000, "Chiffre d'affaires 2024 : 23,8 M€")
    assert not number_in(25000000, "23,8 M€")


def test_extract_keeps_only_proven_values():
    llm = FakeLLM({
        "fields": [
            {"field": "company_name", "value": "ACME Télécom SAS", "chunk": "C0", "quote": "ACME Télécom SAS, société"},
            {"field": "turnover", "value": 23800000, "chunk": "C0", "quote": "Chiffre d'affaires 2024 : 23,8 M€"},
            {"field": "net_income", "value": 5000000, "chunk": "C0", "quote": "Chiffre d'affaires 2024 : 23,8 M€"},
            {"field": "country", "value": "France", "chunk": "C0", "quote": "société de droit français"},
            {"field": "has_sustainability_policy", "value": "peut-être", "chunk": "C0", "quote": "ACME Télécom SAS"},
            {"field": "region", "value": "IDF"},
            {"field": "ebitda", "value": 1000, "chunk": "C0", "quote": "société au capital de 1 000 €"},
            {"field": "certifications", "value": "ISO 9001, ISO 14001", "chunk": "C0", "quote": "ACME Télécom SAS, société"},
            "valeur plate ignorée",
        ],
        "answers": [{"id": "Q2", "answer": "Oui", "chunk": "C0", "quote": "modifier à tout moment et sans préavis"},
                    {"id": "Q3", "answer": "Inventé", "chunk": "C1", "quote": "résiliation libre"}],
    })
    ex = extract(CHUNKS, {"Q2": "modif ?", "Q3": "résiliation ?"}, llm, lambda q: [], "sys")
    assert ex["fields"] == {"company_name": "ACME Télécom SAS", "turnover": 23800000.0,
                            "certifications": ["ISO 9001", "ISO 14001"]}
    reasons = {f: r for f, _, r in ex["rejected"]}
    assert reasons == {"net_income": "valeur absente de la citation", "country": "citation introuvable dans le document",
                       "has_sustainability_policy": "type invalide",
                       "region": "citation introuvable dans le document",
                       "ebitda": "la citation ne mentionne pas la notion demandée", "Q3": "citation introuvable dans le document"}
    assert ex["answers"]["Q2"]["page"] == 2
    assert any(f == "siren" for f, _ in ex["missing"])
    assert "[C1 p.2]" in llm.prompts[0]


def test_detect_validates_findings_and_reports_failures():
    llm = FakeLLM({"findings": [
        {"chunk": "C1", "axis": "abus_juridique", "category": "modification_unilaterale", "score": 0.8,
         "quote": "modifier à tout moment et sans préavis", "rationale": "r"},
        {"chunk": "C1", "axis": "abus_juridique", "category": "inventee", "score": 0.9, "quote": "ACME peut", "rationale": ""},
        {"chunk": "C0", "axis": "toxicite_ethique", "category": "discrimination", "score": 0.9, "quote": "texte absent du doc"},
    ]})
    findings, coverage, warnings = detect(CHUNKS, llm, "type={doc_type}", "contrat", "fr", CFG)
    assert [(f.axis, f.evidence.page) for f in findings] == [(Axis.LEGAL_ABUSE, 2)]
    assert coverage == 1.0 and len(warnings) == 2

    findings, coverage, warnings = detect(CHUNKS, FakeLLM(RuntimeError("quota")), "s", "contrat", "fr", CFG)
    assert coverage == 0 and "non analysés" in warnings[0]


def test_readability_orders_texts():
    easy = "Le chat dort. Il fait beau. Nous allons au parc. " * 5
    hard = ("Nonobstant toute disposition contraire, la responsabilité contractuelle de l'opérateur, "
            "lorsqu'elle est engagée consécutivement à une défaillance caractérisée, est subordonnée à la "
            "démonstration préalable d'un préjudice direct, personnel et certain. ") * 3
    assert readability(easy, "fr") > readability(hard, "fr")


def test_pipeline_end_to_end(tmp_path):
    path = tmp_path / "cg.txt"
    path.write_text("Conditions générales. Article 1. " + CHUNKS[1]["text"] + " Le contrat lie l'abonné.")
    llm = FakeLLM(
        {"fields": [], "answers": [{"id": "Q2", "answer": "Oui", "chunk": "C0", "quote": "modifier à tout moment"}]},
        {"findings": [{"chunk": "C0", "axis": "abus_juridique", "category": "modification_unilaterale",
                       "score": 0.8, "quote": "modifier à tout moment et sans préavis", "rationale": "r"}]},
    )
    embed = lambda texts: np.ones((len(texts), 4), dtype=np.float32) / 2
    conn = db.connect(":memory:")
    cfg = load_config()
    did = pipeline.process(path, conn, llm, embed, cfg, log=lambda m: None)
    assert pipeline.process(path, conn, llm, embed, cfg, log=lambda m: None) == did
    assert not llm.responses
    row = conn.execute("SELECT * FROM document WHERE id=?", (did,)).fetchone()
    assert row["doc_type"] == "contrat" and row["tox_coverage"] == 1.0
    verdict = conn.execute("SELECT verdict FROM toxicity WHERE document_id=? AND axis='global'", (did,)).fetchone()[0]
    assert verdict == Verdict.TOXIC.value
    assert conn.execute("SELECT answer FROM question_answer WHERE question_id='Q2'").fetchone()[0] == "Oui"
    assert conn.execute("SELECT count(*) FROM missing_info").fetchone()[0] > 0
    assert json.loads(row["warnings"]) == []
    llm.responses = [{"fields": [{"field": "company_name", "value": "ACME", "chunk": "C0", "quote": "ACME peut modifier"}], "answers": []}, {"findings": []}]
    pipeline.process(path, conn, llm, embed, cfg, log=lambda m: None, force=True)
    assert not llm.responses
    assert conn.execute("SELECT count(*) FROM document").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM question_answer").fetchone()[0] == 0


def test_manual_answer_fills_field_and_closes_question():
    conn = db.connect(":memory:")
    did = db.insert(conn, "document", {"file_name": "x", "sha256": "h"})
    rid = db.insert(conn, "missing_info", {"document_id": did, "field": "country", "question": "Pays ?"})
    rid2 = db.insert(conn, "missing_info", {"document_id": did, "field": "certifications", "question": "?"})
    pipeline.save_manual_answer(conn, did, "country", "France", rid)
    pipeline.save_manual_answer(conn, did, "certifications", ["ISO 14001"], rid2)
    assert conn.execute("SELECT o.country FROM organization o JOIN document d ON d.organization_id=o.id").fetchone()[0] == "France"
    assert conn.execute("SELECT certifications FROM report").fetchone()[0] == '["ISO 14001"]'
    assert conn.execute("SELECT count(*) FROM missing_info").fetchone()[0] == 0
