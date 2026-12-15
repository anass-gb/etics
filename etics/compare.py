"""Comparaison documentaire : versions d'un contrat, doublons, contradictions entre documents."""
import difflib
import re

from .evidence import norm


def paragraphs(chunks: list[dict]) -> list[str]:
    text = "\n".join(c["text"] for c in sorted(chunks, key=lambda c: c["seq"]))
    return [p.strip() for p in re.split(r"\n\s*\n|(?<=[.;:])\n", text) if len(p.strip()) > 20]


def diff_versions(chunks_a: list[dict], chunks_b: list[dict]) -> dict:
    """Différences paragraphe par paragraphe : ajoutés, supprimés, modifiés (avec taux de similarité)."""
    a, b = paragraphs(chunks_a), paragraphs(chunks_b)
    sm = difflib.SequenceMatcher(None, [norm(p) for p in a], [norm(p) for p in b], autojunk=False)
    added, removed, modified = [], [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "insert":
            added += b[j1:j2]
        elif op == "delete":
            removed += a[i1:i2]
        elif op == "replace":
            olds, news = a[i1:i2], b[j1:j2]
            for k in range(max(len(olds), len(news))):
                if k < len(olds) and k < len(news):
                    ratio = difflib.SequenceMatcher(None, olds[k], news[k]).ratio()
                    if ratio >= 0.5:
                        modified.append({"before": olds[k], "after": news[k], "similarity": round(ratio, 2)})
                        continue
                if k < len(olds):
                    removed.append(olds[k])
                if k < len(news):
                    added.append(news[k])
    return {"similarity": round(sm.ratio(), 3), "added": added, "removed": removed, "modified": modified,
            "n_paragraphs": (len(a), len(b))}


def shingles(text: str, k: int = 5) -> set:
    w = norm(text).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def duplicates(texts: dict[int, str], threshold: float = 0.8) -> list[tuple[int, int, float]]:
    """Paires de documents quasi identiques (Jaccard sur 5-grammes de mots ≥ seuil)."""
    sh = {i: shingles(t) for i, t in texts.items()}
    ids = sorted(sh)
    out = []
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            j = jaccard(sh[ids[x]], sh[ids[y]])
            if j >= threshold:
                out.append((ids[x], ids[y], round(j, 3)))
    return out


def cross_contradictions(rows: list[dict], fields: list[str], by_year: bool = False) -> list[dict]:
    """Même organisation (nom normalisé) — et même année si `by_year`, pour les chiffres annuels — mais valeurs
    différentes d'un même champ dans deux documents."""
    by_org: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("company_name") and (not by_year or r.get("report_year")):
            key = norm(str(r["company_name"])) + (f"|{r['report_year']}" if by_year else "")
            by_org.setdefault(key, []).append(r)
    out = []
    for org, docs in by_org.items():
        for f in fields:
            vals = {}
            for d in docs:
                if d.get(f) not in (None, ""):
                    vals.setdefault(str(d[f]), []).append(d["file_name"])
            if len(vals) > 1:
                out.append({"organisation": docs[0]["company_name"], "year": docs[0].get("report_year") if by_year else None,
                            "field": f, "values": vals})
    return out
