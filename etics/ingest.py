"""Lecture multi-format, texte par page, OCR Tesseract (fra+eng) pour images et pages scannées.

Rien n'est ignoré en silence : toute partie non lue est consignée dans `Document.warnings`.
"""
import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz
import pandas as pd
import pytesseract
from docx import Document as Docx
from PIL import Image

OCR_LANG = "fra+eng"
PSEUDO_PAGE_CHARS = 3000
MIN_TEXT_CHARS = 25
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx", ".xls"} | IMAGE_EXT


@dataclass
class Page:
    number: int
    text: str
    ocr: bool = False


@dataclass
class Document:
    name: str
    file_type: str
    sha256: str
    pages: list[Page]
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.pages)


def ocr_image(img: Image.Image) -> str:
    return pytesseract.image_to_string(img, lang=OCR_LANG)


def _pseudo_pages(text: str) -> list[Page]:
    """Formats sans pagination (TXT, DOCX) : découpage en blocs ~3000 caractères sur des fins de paragraphe."""
    pages, buf = [], ""
    for para in text.split("\n"):
        if len(buf) + len(para) > PSEUDO_PAGE_CHARS and buf:
            pages.append(Page(len(pages) + 1, buf))
            buf = ""
        buf += para + "\n"
    if buf.strip():
        pages.append(Page(len(pages) + 1, buf))
    return pages


def _pdf(data: bytes, warnings: list[str]) -> list[Page]:
    pages = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        for i, page in enumerate(pdf, 1):
            text = page.get_text()
            if len(text.strip()) >= MIN_TEXT_CHARS:
                pages.append(Page(i, text))
                continue
            pix = page.get_pixmap(dpi=300)
            ocr = ocr_image(Image.open(io.BytesIO(pix.tobytes("png"))))
            if not ocr.strip():
                warnings.append(f"page {i} : aucun texte, même après OCR")
            pages.append(Page(i, ocr or text, ocr=True))
    return pages


def _docx(data: bytes, warnings: list[str]) -> list[Page]:
    doc = Docx(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        parts += [" | ".join(c.text for c in row.cells) for row in t.rows]
    images = [r for r in doc.part.rels.values() if "image" in r.reltype]
    for n, rel in enumerate(images, 1):
        try:
            parts.append(f"[Image {n} — OCR]\n" + ocr_image(Image.open(io.BytesIO(rel.target_part.blob))))
        except Exception as e:
            warnings.append(f"image {n} du DOCX non lue : {e}")
    return _pseudo_pages("\n".join(parts))


def _table(path: Path, data: bytes) -> list[Page]:
    if path.suffix.lower() == ".csv":
        sheets = {"csv": pd.read_csv(io.BytesIO(data), sep=None, engine="python")}
    else:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    return [Page(i, f"[Feuille {name}]\n{df.to_csv(index=False)}") for i, (name, df) in enumerate(sheets.items(), 1)]


def load(path: str | Path) -> Document:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Format non pris en charge : {ext}")
    data = path.read_bytes()
    warnings: list[str] = []
    if ext == ".pdf":
        pages = _pdf(data, warnings)
    elif ext == ".docx":
        pages = _docx(data, warnings)
    elif ext in {".csv", ".xlsx", ".xls"}:
        pages = _table(path, data)
    elif ext in IMAGE_EXT:
        pages = [Page(1, ocr_image(Image.open(io.BytesIO(data))), ocr=True)]
    else:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text, _ = data.decode("latin-1"), warnings.append("encodage latin-1 supposé")
        pages = _pseudo_pages(text)
    if not any(p.text.strip() for p in pages):
        warnings.append("document vide : aucun texte extrait")
    return Document(path.name, ext.lstrip("."), hashlib.sha256(data).hexdigest(), pages, warnings)
