import io

import pymupdf as fitz
import numpy as np
import pandas as pd
import pytest
from docx import Document as Docx
from PIL import Image, ImageDraw, ImageFont

from etics import db, filters, index, ingest

FR_SENTENCE = "Le bailleur peut résilier le contrat à tout moment sans préavis."


def text_image(text: str) -> Image.Image:
    img = Image.new("RGB", (1800, 200), "white")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 40)
    except OSError:
        font = ImageFont.load_default(size=40)
    ImageDraw.Draw(img).text((20, 70), text, fill="black", font=font)
    return img


def test_pdf_text_and_scanned_page_ocr(tmp_path):
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "Rapport annuel 2024. Emissions totales : 1200 tCO2e.")
    buf = io.BytesIO()
    text_image(FR_SENTENCE).save(buf, "PNG")
    pdf.new_page().insert_image(fitz.Rect(20, 100, 580, 170), stream=buf.getvalue())
    path = tmp_path / "a.pdf"
    pdf.save(path)
    doc = ingest.load(path)
    assert [p.ocr for p in doc.pages] == [False, True]
    assert "1200" in doc.pages[0].text
    assert "résilier" in doc.pages[1].text and "préavis" in doc.pages[1].text


def test_image_ocr_english(tmp_path):
    path = tmp_path / "scan.png"
    text_image("The provider may terminate this agreement at any time.").save(path)
    assert "terminate" in ingest.load(path).text


def test_docx_xlsx_csv_txt(tmp_path):
    d = Docx()
    d.add_paragraph(FR_SENTENCE)
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Scope 1", "350"
    d.save(tmp_path / "c.docx")
    assert "Scope 1 | 350" in ingest.load(tmp_path / "c.docx").text

    pd.DataFrame({"entreprise": ["X"], "co2": [42]}).to_excel(tmp_path / "t.xlsx", index=False)
    assert "X,42" in ingest.load(tmp_path / "t.xlsx").text
    (tmp_path / "t.csv").write_text("a;b\n1;2\n")
    assert "1,2" in ingest.load(tmp_path / "t.csv").text

    (tmp_path / "l.txt").write_bytes("Clause résiliée".encode("latin-1"))
    doc = ingest.load(tmp_path / "l.txt")
    assert "résiliée" in doc.text and doc.warnings


def test_unsupported_and_empty(tmp_path):
    (tmp_path / "x.exe").write_bytes(b"0")
    with pytest.raises(ValueError):
        ingest.load(tmp_path / "x.exe")
    (tmp_path / "e.txt").write_text("")
    assert "document vide" in ingest.load(tmp_path / "e.txt").warnings[0]


def test_filters():
    pages = [ingest.Page(i, f"ACME — Confidentiel\nContenu {i} de la poli-\ntique numéro {i}.\n") for i in range(1, 5)]
    doc = filters.clean(ingest.Document("d", "pdf", "h", pages))
    assert "ACME" not in doc.text and "politique" in doc.text
    assert filters.language(FR_SENTENCE + " Il est dans la maison des parents.") == "fr"
    assert filters.language("The tenant shall pay the rent and the fees for this lease.") == "en"
    assert filters.doc_type("Conditions générales. Article 1. Résiliation du contrat. Le locataire...") == "contrat"
    assert filters.doc_type("Bonjour, à demain") == "message"


def test_chunk_covers_all_text():
    long = " ".join(f"mot{i}" for i in range(1500))
    doc = ingest.Document("d", "txt", "h", [ingest.Page(1, long), ingest.Page(2, "court")])
    chunks = index.chunk(doc)
    joined = "".join(t for p, t in chunks if p == 1)
    assert all(f"mot{i}" in joined for i in range(1500))
    assert chunks[-1] == (2, "court")
    assert all(len(t) <= index.CHUNK_CHARS for _, t in chunks)


def test_store_and_search_with_fake_embedder():
    vocab = ["bailleur", "émissions", "recette"]

    def embed(texts):
        v = np.array([[t.lower().count(w) for w in vocab] for t in texts], dtype=np.float32) + 1e-3
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    conn = db.connect(":memory:")
    did = db.insert(conn, "document", {"file_name": "x.pdf", "sha256": "h"})
    index.store(conn, did, [(1, "Le bailleur résilie"), (2, "Nos émissions baissent")], embed)
    hit = index.search(conn, "émissions", embed, k=1)[0]
    assert hit["page"] == 2 and hit["file_name"] == "x.pdf"
