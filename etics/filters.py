"""Filtres du schéma p.2 : F1 nettoyage, F2 langue, F3 type de document."""
import re
from collections import Counter

from .ingest import Document, Page

FR = {"le", "la", "les", "des", "est", "et", "du", "une", "dans", "pour", "que", "qui", "sur", "par", "au", "aux", "ne", "pas"}
EN = {"the", "and", "of", "to", "is", "in", "that", "for", "on", "with", "by", "this", "are", "be", "or", "not", "you", "shall"}
ES = {"el", "los", "las", "del", "y", "es", "una", "en", "para", "que", "por", "con", "su", "al", "como", "se", "lo", "este"}
DE = {"der", "die", "das", "und", "ist", "nicht", "ein", "eine", "zu", "mit", "von", "den", "dem", "für", "auf", "im", "sie", "wird"}
IT = {"il", "di", "che", "è", "per", "una", "con", "non", "sono", "della", "gli", "dei", "nel", "alla", "questo", "le", "da", "si"}
STOPWORDS = {"fr": FR, "en": EN, "es": ES, "de": DE, "it": IT}

DOC_TYPES = {
    "contrat": ["contrat", "conditions générales", "clause", "résiliation", "souscripteur", "locataire", "bailleur",
                "assuré", "terms", "agreement", "termination", "liability", "the user", "abonné", "article"],
    "rapport": ["rapport", "émissions", "rse", "chiffre d'affaires", "exercice", "scope", "esg", "durabilité",
                "report", "emissions", "sustainability", "annual", "gouvernance", "collaborateurs"],
}


def clean(doc: Document) -> Document:
    """F1 : retire en-têtes/pieds répétés (≥ 3 pages), recolle les césures, normalise les espaces."""
    repeated = set()
    if len(doc.pages) >= 3:
        counts = Counter(l.strip() for p in doc.pages for l in set(p.text.splitlines()) if l.strip())
        repeated = {l for l, c in counts.items() if c >= 0.6 * len(doc.pages) and len(l) < 120}
    pages = []
    for p in doc.pages:
        lines = [l for l in p.text.splitlines() if l.strip() not in repeated]
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", "\n".join(lines))
        text = re.sub(r"[ \t\xa0]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        pages.append(Page(p.number, text, p.ocr))
    return Document(doc.name, doc.file_type, doc.sha256, pages, doc.warnings)


def language(text: str) -> str:
    """F2 : comptage de mots-outils (FR, EN, ES, DE, IT) ; « inconnue » si trop peu d'indices."""
    words = re.findall(r"[a-zà-ÿß]+", text.lower()[:20000])
    counts = {lang: sum(w in sw for w in words) for lang, sw in STOPWORDS.items()}
    best = max(counts, key=lambda k: (counts[k], k == "fr"))
    return best if counts[best] >= 5 else "inconnue"


def doc_type(text: str) -> str:
    """F3 : contrat / rapport / message, par mots-clés ; le type oriente les axes analysés."""
    low = text.lower()[:50000]
    scores = {t: sum(low.count(k) for k in kws) for t, kws in DOC_TYPES.items()}
    best = max(scores, key=scores.get)
    if scores[best] < 3:
        return "message"
    return best
