"""Toxicité en 3 axes : détection (LLM par lots + lisibilité déterministe) et agrégation en verdicts."""
import re

from . import security
from .evidence import locate
from .schema import Axis, AxisResult, Evidence, Finding, LegalStatus, ToxicityResult, Verdict


def aggregate(findings: list[Finding], coverage: float, cfg: dict, model: str = "") -> ToxicityResult:
    """Un constat sans citation ne compte pas ; une analyse incomplète sans constat donne « indéterminé »."""
    threshold, min_cov = cfg["finding_threshold"], cfg["min_coverage"]
    valid = [f for f in findings if f.evidence.quote.strip()]
    axes = []
    for axis in Axis:
        own = [f for f in valid if f.axis == axis]
        score = max((f.score for f in own), default=None)
        if score is not None and score >= threshold:
            verdict = Verdict.TOXIC
        elif coverage < min_cov:
            verdict = Verdict.UNDETERMINED
        else:
            verdict = Verdict.NON_TOXIC
        axes.append(AxisResult(axis=axis, verdict=verdict, score=score, findings=own))
    blocking = [a.verdict for a in axes if a.axis.value in cfg["blocking_axes"]]
    if Verdict.TOXIC in blocking:
        overall = Verdict.TOXIC
    elif Verdict.UNDETERMINED in blocking:
        overall = Verdict.UNDETERMINED
    else:
        overall = Verdict.NON_TOXIC
    return ToxicityResult(verdict=overall, axes=axes, coverage=coverage, model=model)


CATEGORIES = {
    Axis.LEGAL_ABUSE: {"limitation_responsabilite", "modification_unilaterale", "resiliation_unilaterale",
                       "suppression_contenu", "loi_applicable", "juridiction", "arbitrage", "acceptation_par_usage",
                       "penalites_disproportionnees", "renonciation_droits", "autre_clause_abusive"},
    Axis.ETHICAL: {"langage_toxique", "discrimination", "exploitation_vulnerabilite", "donnees_personnelles",
                   "desequilibre_consentement", "communication_trompeuse"},
}
BATCH_CHARS = 30000
VOWELS = re.compile(r"[aeiouyàâäéèêëîïôöùûü]+", re.I)


def batches(chunks: list[dict], max_chars: int = BATCH_CHARS) -> list[list[dict]]:
    out, cur, size = [], [], 0
    for c in chunks:
        if cur and size + len(c["text"]) > max_chars:
            out.append(cur)
            cur, size = [], 0
        cur.append(c)
        size += len(c["text"])
    return out + [cur] if cur else out


def readability(text: str, lang: str) -> float | None:
    """Flesch (EN) ou Kandel-Moles (FR) ; syllabes approximées par groupes de voyelles."""
    sentences = [s for s in re.split(r"[.!?;:]\s+|\n{2,}", text) if len(s.split()) >= 3]
    words = re.findall(r"[a-zA-Zà-ÿÀ-Ÿ]+", text)
    if len(sentences) < 2 or len(words) < 30:
        return None
    wps = len(words) / len(sentences)
    spw = sum(max(1, len(VOWELS.findall(w))) for w in words) / len(words)
    return 207 - 1.015 * wps - 73.6 * spw if lang == "fr" else 206.835 - 1.015 * wps - 84.6 * spw


def complexity_findings(chunks: list[dict], lang: str, threshold: float) -> list[Finding]:
    """Axe « complexité » déterministe : score = (50 − lisibilité)/50 borné à [0, 1] ; 50 = seuil usuel « difficile ».
    Citation = phrase la plus longue du passage. Formules validées pour FR et EN seulement : rien pour les autres langues."""
    out = []
    if lang not in ("fr", "en"):
        return out
    for c in chunks:
        r = readability(c["text"], lang)
        if r is None:
            continue
        score = min(1.0, max(0.0, (50 - r) / 50))
        if score >= threshold:
            longest = max(re.split(r"(?<=[.;:])\s+", c["text"]), key=len)[:300]
            out.append(Finding(axis=Axis.COMPLEXITY, category="lisibilite_faible", score=round(score, 3),
                               evidence=Evidence(page=c["page"], quote=longest),
                               rationale=f"Indice de lisibilité {r:.0f} (< 50 : difficile, < 30 : très difficile).",
                               match="calcule"))
    return out


BLACK_LIST = re.compile(r"r\.?\s*212-1\b(?!\d)", re.I)


def legal_status(item: dict, doc_type: str) -> tuple[LegalStatus, str]:
    """« Abus établi » exige une base légale explicite de la liste noire (R212-1) sur un contrat ; sinon « risque ».
    Même « établi » reste une qualification automatique à faire confirmer par un juriste."""
    basis = str(item.get("legal_basis") or "").strip()
    if item.get("status") == "etabli" and doc_type == "contrat" and BLACK_LIST.search(basis):
        return LegalStatus.ESTABLISHED, basis
    return LegalStatus.RISK, basis


def detect(chunks: list[dict], llm, system: str, doc_type: str, lang: str, cfg: dict,
           contradictions: list | None = None, examples=None) -> tuple[list[Finding], float, list[str]]:
    """Analyse TOUS les passages par lots. Lots en échec ⇒ couverture réduite et avertissement, jamais d'oubli muet.
    `contradictions` (optionnel) reçoit les contradictions internes dont les DEUX citations sont retrouvées.
    `examples` (optionnel, approche M7) : passages du lot → bloc d'exemples annotés placé avant le document."""
    findings, warnings, analysed = complexity_findings(chunks, lang, cfg["finding_threshold"]), [], 0
    total = sum(len(c["text"]) for c in chunks) or 1
    for batch in batches(chunks):
        by_id = {f"C{c['seq']}": c for c in batch}
        text = "\n\n".join(f"[C{c['seq']} p.{c['page']}]\n{c['text']}" for c in batch)
        try:
            user = security.wrap(text)
            if examples is not None:
                user = examples([c["text"] for c in batch]) + "\n\n" + user
            raw = llm.complete_json(system.replace("{doc_type}", doc_type) + "\n" + security.GUARD, user)
        except Exception as e:
            warnings.append(f"passages C{batch[0]['seq']}–C{batch[-1]['seq']} non analysés : {e}")
            continue
        analysed += sum(len(c["text"]) for c in batch)
        for item in raw.get("findings") or []:
            try:
                axis = Axis(item.get("axis"))
                category = str(item.get("category"))
                if axis not in CATEGORIES or category not in CATEGORIES[axis]:
                    raise ValueError(f"catégorie hors grille : {axis.value}/{category}")
                hint = by_id.get(str(item.get("chunk", "")).strip())
                chunk, quote, mode = locate(str(item.get("quote") or ""), batch, hint)
                if chunk is None:
                    raise ValueError("citation introuvable")
                status, basis = None, ""
                if axis == Axis.LEGAL_ABUSE:
                    status, basis = legal_status(item, doc_type)
                findings.append(Finding(axis=axis, category=category, score=float(item.get("score", 0)),
                                        evidence=Evidence(page=chunk["page"], quote=quote),
                                        rationale=str(item.get("rationale") or ""), status=status, legal_basis=basis,
                                        match=mode, nature=_nature(item.get("nature"))))
            except (ValueError, TypeError, AttributeError) as e:
                warnings.append(f"constat rejeté ({e})")
        for item in raw.get("contradictions") or []:
            if not isinstance(item, dict):
                continue
            ca, qa, _ = locate(str(item.get("quote_a") or ""), batch, by_id.get(str(item.get("chunk_a", "")).strip()))
            cb, qb, _ = locate(str(item.get("quote_b") or ""), batch, by_id.get(str(item.get("chunk_b", "")).strip()))
            if ca is None or cb is None or qa == qb:
                warnings.append("contradiction rejetée (citation introuvable)")
            elif contradictions is not None:
                contradictions.append({"kind": "contradiction", "message": str(item.get("explanation") or ""),
                                       "page_a": ca["page"], "quote_a": qa, "page_b": cb["page"], "quote_b": qb})
    return findings, analysed / total, warnings


def _nature(value) -> str | None:
    return value if value in ("explicite", "implicite") else None


DIMENSIONS = {
    "Abus juridique": CATEGORIES[Axis.LEGAL_ABUSE],
    "Langage toxique": {"langage_toxique"},
    "Discrimination": {"discrimination", "exploitation_vulnerabilite"},
    "Données personnelles": {"donnees_personnelles"},
    "Consentement": {"desequilibre_consentement", "communication_trompeuse"},
    "Complexité": {"lisibilite_faible"},
}
SEVERITY = [(80, "Critique"), (50, "Élevé"), (30, "Modéré"), (0, "Faible")]


def score_100(findings: list[tuple[str, float]], blocking_axes: list[str]) -> int:
    """Score global /100 = 100 × gravité maximale parmi les constats prouvés des axes bloquants (0 si aucun)."""
    return round(100 * max((s for a, s in findings if a in blocking_axes), default=0.0))


def severity(score: int) -> str:
    return next(label for bound, label in SEVERITY if score >= bound)


def dimension_scores(findings: list[tuple[str, float]]) -> dict[str, float]:
    """Gravité maximale par dimension (0 si aucun constat), pour le graphique radar."""
    return {d: max((s for c, s in findings if c in cats), default=0.0) for d, cats in DIMENSIONS.items()}


CATEGORY_LABEL = {
    "limitation_responsabilite": "Limitation de responsabilité", "modification_unilaterale": "Modification unilatérale",
    "resiliation_unilaterale": "Résiliation unilatérale", "suppression_contenu": "Suppression de contenu",
    "loi_applicable": "Loi applicable", "juridiction": "Clause attributive de juridiction", "arbitrage": "Arbitrage",
    "acceptation_par_usage": "Acceptation par simple usage", "penalites_disproportionnees": "Pénalités disproportionnées",
    "renonciation_droits": "Renonciation à des droits", "autre_clause_abusive": "Autre clause abusive",
    "langage_toxique": "Langage toxique", "discrimination": "Discrimination",
    "exploitation_vulnerabilite": "Exploitation de la vulnérabilité", "donnees_personnelles": "Données personnelles",
    "desequilibre_consentement": "Déséquilibre du consentement", "communication_trompeuse": "Communication trompeuse",
    "lisibilite_faible": "Lisibilité faible",
}
