"""Vérification des citations : une preuve n'est retenue que si elle figure réellement dans le texte source."""
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher

MIN_QUOTE = 8


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "«": '"', "»": '"', "\xa0": " "}))
    s = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", s)
    return re.sub(r"\s+", " ", s).strip()


def quote_in(quote: str, text: str) -> bool:
    """Tolère les ellipses : chaque fragment significatif doit apparaître dans le texte."""
    parts = [p for p in re.split(r"\.\.\.|…|\[\.\.\.\]", norm(quote)) if len(p.strip(" \"'")) >= MIN_QUOTE]
    nt = norm(text)
    return bool(parts) and all(p.strip(" \"'") in nt for p in parts)


def number_in(value, quote: str) -> bool:
    """Les chiffres significatifs de la valeur doivent apparaître dans la citation (« 23,8 M€ » ↔ 23800000)."""
    try:
        digits = format(Decimal(str(value)).normalize(), "f").replace(".", "").replace("-", "").strip("0")
    except InvalidOperation:
        return False
    return not digits or digits in re.sub(r"\D", "", quote)


TOKEN = re.compile(r"\w+", re.UNICODE)
ALIGN_MIN_TOKENS = 5
ALIGN_MIN_RATIO = 0.85


def _fold(token: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", token.lower()) if not unicodedata.combining(c))


def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(_fold(m.group()), m.start(), m.end()) for m in TOKEN.finditer(text)]


def align(quote: str, text: str) -> str | None:
    """Renvoie l'extrait EXACT du texte source correspondant à la citation du LLM, ou None.

    1) correspondance exacte (normalisée) ; 2) sinon, fenêtre de tokens la plus proche avec un ratio
    de similarité ≥ 0,85 sur au moins 5 tokens. La preuve stockée est toujours le texte source,
    jamais la formulation du LLM : une citation reformulée est corrigée, une citation inventée est rejetée."""
    q = [t for t, _, _ in _tokens(quote)]
    src = _tokens(text)
    if not q or not src:
        return None
    n = len(q)
    best, best_ratio = None, 0.0
    sizes = {n} if n < ALIGN_MIN_TOKENS else set(range(max(1, int(n * 0.8)), int(n * 1.2) + 2))
    qset = set(q)
    for start in range(len(src)):
        if src[start][0] not in qset:
            continue
        for size in sizes:
            window = src[start:start + size]
            if len(window) < size:
                continue
            words = [t for t, _, _ in window]
            if n < ALIGN_MIN_TOKENS:
                ratio = 1.0 if words == q else 0.0
            else:
                ratio = SequenceMatcher(None, q, words, autojunk=False).ratio()
            if ratio > best_ratio:
                best, best_ratio = (window[0][1], window[-1][2]), ratio
        if best_ratio == 1.0:
            break
    if best is None or best_ratio < (1.0 if n < ALIGN_MIN_TOKENS else ALIGN_MIN_RATIO):
        return None
    return text[best[0]:best[1]]


def locate(quote: str, chunks: list[dict], hint: dict | None = None) -> tuple[dict | None, str, str]:
    """Cherche la citation dans le passage indiqué puis dans les autres.
    Renvoie (passage, citation retenue, mode) avec mode ∈ {"exact", "aligne", "introuvable"}."""
    ordered = ([hint] if hint else []) + [c for c in chunks if c is not hint]
    for c in ordered:
        if quote_in(quote, c["text"]):
            return c, quote, "exact"
    for c in ordered:
        if (span := align(quote, c["text"])) is not None:
            return c, span, "aligne"
    return None, quote, "introuvable"
