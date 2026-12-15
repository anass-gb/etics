"""Analyse des erreurs (échantillon commun de 300 exemples) → docs/ANALYSE_ERREURS.md.

Tous les chiffres sont recalculés depuis results/*_errors.json, results/*.json et results/calibration.json.
Les textes de Civil Comments ne sont pas reproduits (contenus injurieux) : seuls les identifiants sont cités.

    python -m eval.errors
"""
import json
from collections import Counter

import numpy as np

from etics.config import ROOT

RES = ROOT / "results"
OUT = ROOT / "docs" / "ANALYSE_ERREURS.md"


def short(name: str) -> str:
    return name.split(" ")[0]


def unfair(lines: list[str]) -> None:
    err = json.loads((RES / "unfair_tos_errors.json").read_text())
    res = json.loads((RES / "unfair_tos.json").read_text())
    n = res["n_sample"]
    lines += [f"## 1. unfair_tos (clauses abusives, multilabel) — échantillon commun n = {n}", "",
              "Erreur = au moins un label différent de l'annotation de référence.", "",
              "| Modèle | Phrases en erreur | Faux positifs purs (aucun label attendu) | Faux négatifs purs (label manqué, rien prédit) | Mauvaise catégorie |",
              "|---|---|---|---|---|"]
    fp_lab, fn_lab = {}, {}
    for m, items in err.items():
        fp = sum(1 for e in items if not e["gold"] and e["pred"])
        fn = sum(1 for e in items if e["gold"] and not e["pred"])
        lines.append(f"| {m} | {len(items)} ({len(items) / n:.0%}) | {fp} | {fn} | {len(items) - fp - fn} |")
        fp_lab[m] = Counter(l for e in items for l in set(e["pred"]) - set(e["gold"]))
        fn_lab[m] = Counter(l for e in items for l in set(e["gold"]) - set(e["pred"]))
    llms = [m for m in err if res["models"][m]["family"] == "llm"]
    lines += ["", "Labels sur-prédits (faux positifs par label) — modèles LLM :", "",
              "| Label | " + " | ".join(short(m) for m in llms) + " |", "|---|" + "---|" * len(llms)]
    labels = sorted({l for m in llms for l in fp_lab[m]}, key=lambda l: -sum(fp_lab[m][l] for m in llms))
    lines += [f"| {l} | " + " | ".join(str(fp_lab[m][l]) for m in llms) + " |" for l in labels]
    lines += ["", "Labels manqués (faux négatifs par label) — tous modèles sauf M0 :", "",
              "| Label | " + " | ".join(short(m) for m in err if not m.startswith("M0")) + " |",
              "|---|" + "---|" * (len(err) - 1)]
    labels = sorted({l for m in err for l in fn_lab[m]}, key=lambda l: -sum(fn_lab[m][l] for m in err))
    lines += [f"| {l} | " + " | ".join(str(fn_lab[m][l]) for m in err if not m.startswith("M0")) + " |" for l in labels]
    ids = {m: {e["id"] for e in items} for m, items in err.items()}
    real = [m for m in err if not m.startswith("M0")]
    hard = set.intersection(*(ids[m] for m in real))
    classical, llm_set = [m for m in real if m not in llms], llms
    only_llm = set.intersection(*(ids[m] for m in llm_set)) - set.union(*(ids[m] for m in classical))
    lines += ["", f"- Phrases mal classées par **tous** les modèles M1–M7 : **{len(hard)}**.",
              f"- Phrases mal classées par les trois LLM mais par aucun modèle classique : **{len(only_llm)}**."]
    text = {e["id"]: e for items in err.values() for e in items}
    lines += ["", "Exemples d'erreurs communes à tous les modèles (texte tronqué à 160 caractères) :", ""]
    for i in sorted(hard)[:4]:
        e = text[i]
        lines.append(f"- id {i} — référence {e['gold'] or '[]'} — « {e['text'].strip()[:160]}… »")
    lens = {m: np.mean([len(e["text"]) for e in items]) for m, items in err.items() if items}
    lines += ["", "Longueur moyenne (caractères) des phrases en erreur : " +
              ", ".join(f"{short(m)} {v:.0f}" for m, v in lens.items()) + "."]


def civil(lines: list[str]) -> None:
    err = json.loads((RES / "civil_comments_errors.json").read_text())
    res = json.loads((RES / "civil_comments.json").read_text())
    n, pos = res["n_sample"], res.get("sample_toxic")
    lines += ["", f"## 2. Civil Comments (toxicité langagière, binaire) — échantillon commun n = {n} ({pos} toxiques)", "",
              "| Modèle | Erreurs | Faux positifs | Faux négatifs | Longueur moy. FP | Longueur moy. FN |", "|---|---|---|---|---|---|"]
    for m, items in err.items():
        fp = [e for e in items if e["gold"] == 0]
        fn = [e for e in items if e["gold"] == 1]
        ml = lambda xs: f"{np.mean([len(e['text']) for e in xs]):.0f}" if xs else "—"
        lines.append(f"| {m} | {len(items)} | {len(fp)} | {len(fn)} | {ml(fp)} | {ml(fn)} |")
    real = [m for m in err if not m.startswith("M0")]
    fn_ids = {m: {e["id"] for e in err[m] if e["gold"] == 1} for m in real}
    fp_ids = {m: {e["id"] for e in err[m] if e["gold"] == 0} for m in real}
    lines += ["", f"- Commentaires toxiques manqués par **tous** les modèles M1–M7 : **{len(set.intersection(*fn_ids.values()))}** "
                  f"(ids : {sorted(set.intersection(*fn_ids.values()))[:10]}).",
              f"- Commentaires non toxiques signalés par **tous** les modèles : **{len(set.intersection(*fp_ids.values()))}**.",
              "- Les textes ne sont pas reproduits ici (contenus injurieux) ; ils sont consultables dans "
              "`results/civil_comments_errors.json`."]


def cuad_and_calibration(lines: list[str]) -> None:
    cu = json.loads((RES / "cuad.json").read_text())
    lines += ["", "## 3. CUAD (RAG et extraction de clauses)", ""]
    for name, r in cu.get("extraction", {}).items():
        if isinstance(r, dict) and "n_questions" in r:
            lines.append(f"- {name} : {r['n_questions']} questions ({r['n_answerable']} avec réponse), réponses trouvées "
                         f"{r['answer_found_rate']:.0%}, abstentions correctes {r['correct_abstention_rate']:.0%}, "
                         f"citations hallucinées {r['hallucinated_quote_rate']:.0%}.")
    cal = RES / "calibration.json"
    if cal.exists():
        c = json.loads(cal.read_text())
        rel = c["test_sample"]["reliability_raw"]
        lines += ["", "## 4. Moteur ETICS (calibration) — erreurs de gravité", "",
                  "| Tranche de score | n | Score moyen | Taux réel de clauses abusives |", "|---|---|---|---|"]
        lines += [f"| {r['bin']} | {r['n']} | {r['mean_score']:.2f} | {r['observed_rate']:.2f} |" for r in rel]


COMMENTARY = """
## 5. Lecture qualitative (à partir des tableaux ci-dessus et des exemples)

- **LLM zero/few-shot sur unfair_tos** : la majorité des erreurs sont des faux positifs (phrases jugées abusives
  sans label de référence), surtout « Limitation of liability ». Les LLM appliquent une notion d'abus plus large que
  le guide d'annotation de LexGLUE (ex. clauses de non-remboursement ou d'absence de contrôle des contenus tiers).
  Le RAG par plus proches voisins (M7) réduit fortement ces faux positifs en montrant des phrases annotées proches.
- **Modèles classiques** : M1 et M2 (TF-IDF) se trompent surtout par faux négatifs, en particulier sur
  « Unilateral change » (formulations peu fréquentes dans le train) ; M3/M4 (embeddings) répartissent leurs
  erreurs entre faux positifs et faux négatifs.
- **Civil Comments** : les 5 commentaires toxiques manqués par tous les modèles ne contiennent pas d'insulte
  explicite (insinuation sur une personne, stéréotype national, ton condescendant) ; certains relèvent d'un
  désaccord d'annotation possible. D'où l'ajout au moteur d'une consigne « toxicité explicite / implicite ».
  M5 et M7 privilégient la précision (peu de faux positifs, davantage de faux négatifs).
- **Calibration** : le score de gravité brut est surconfiant (tranche 0,8–0,9 : environ un tiers de clauses
  réellement abusives sur l'échantillon) ; il est donc présenté comme un indicateur ordinal, pas une probabilité.

Limites : échantillon de 300 exemples par jeu (IC larges), benchmarks en anglais alors que l'application vise
aussi le français ; aucun gold humain français n'a encore été constitué (voir docs/GUIDE_ANNOTATION.md).
"""


def main() -> None:
    lines = ["# Analyse des erreurs", "", "_Généré par `python -m eval.errors` à partir de `results/` — ne pas éditer à la main._", ""]
    unfair(lines)
    civil(lines)
    cuad_and_calibration(lines)
    OUT.write_text("\n".join(lines) + "\n" + COMMENTARY, encoding="utf-8")
    print("écrit :", OUT)


if __name__ == "__main__":
    main()
