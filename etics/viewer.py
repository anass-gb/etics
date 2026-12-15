"""Lecteur de document : rendu d'une page PDF/image avec les passages prouvés surlignés (couleur = gravité)."""
import hashlib
from pathlib import Path

import pymupdf as fitz

from .config import ROOT

SEARCH_DIRS = [ROOT / "data" / "uploads", ROOT / "data" / "corpus"]
SEVERITY_RGB = {"Critique": (0.85, 0.25, 0.25), "Élevé": (0.95, 0.55, 0.2), "Modéré": (1.0, 0.85, 0.3),
                "Faible": (0.6, 0.8, 0.6)}


def find_file(file_name: str, sha256: str, stored: str | None = None) -> Path | None:
    """Fichier d'origine : chemin enregistré, sinon recherche par nom dans les dossiers du projet (empreinte vérifiée)."""
    candidates = ([Path(stored)] if stored else []) + [d / file_name for d in SEARCH_DIRS]
    for p in candidates:
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == sha256:
            return p
    return None


def _rects(page, quote: str) -> list:
    """Zones de la citation ; repli sur le début et la fin si la mise en page coupe la phrase."""
    hits = page.search_for(quote)
    if hits:
        return hits
    words = quote.split()
    if len(words) < 6:
        return []
    return page.search_for(" ".join(words[:6])) + page.search_for(" ".join(words[-6:]))


def render_page(path: Path, page_no: int, marks: list[tuple[str, str]], dpi: int = 110) -> tuple[bytes, int, int]:
    """PNG de la page `page_no` (1-based) avec surlignage ; renvoie (png, nombre de pages, citations localisées)."""
    doc = fitz.open(path)
    try:
        n = doc.page_count
        page = doc[max(0, min(page_no, n) - 1)]
        found = 0
        if doc.is_pdf:
            for quote, severity in marks:
                rects = _rects(page, quote)
                found += bool(rects)
                for r in rects:
                    annot = page.add_highlight_annot(r)
                    annot.set_colors(stroke=SEVERITY_RGB.get(severity, (1, 0.85, 0.3)))
                    annot.set_opacity(0.45)
                    annot.update()
        return page.get_pixmap(dpi=dpi, annots=True).tobytes("png"), n, found
    finally:
        doc.close()
