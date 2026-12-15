"""Vérification des citations : une preuve n'est retenue que si elle figure réellement dans le texte source."""
import re
import unicodedata
from decimal import Decimal, InvalidOperation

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
