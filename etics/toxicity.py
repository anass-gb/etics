"""Agrégation des constats en verdicts par axe et global.

Phase 1 : uniquement la règle de décision. La détection (LLM, métriques) arrive en phase 3.
"""
from .schema import Axis, AxisResult, Finding, ToxicityResult, Verdict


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
