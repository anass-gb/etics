"""Tableaux (Markdown) et figures (PNG) générés UNIQUEMENT à partir de results/*.json.

Usage : python -m eval.report
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .common import RESULTS  # noqa: E402

FIG = RESULTS / "figures"


def load(name: str) -> dict | None:
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(b: dict | None) -> str:
    return f"{b['value']:.3f} [{b['ci95'][0]:.3f}–{b['ci95'][1]:.3f}]" if b else "—"


def bar_ci(title: str, rows: list[tuple[str, dict]], path) -> None:
    rows = [(n, b) for n, b in rows if b]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.2))
    v = np.array([b["value"] for _, b in rows])
    lo = v - np.array([b["ci95"][0] for _, b in rows])
    hi = np.array([b["ci95"][1] for _, b in rows]) - v
    colors = ["#c96" if n.startswith(("M5", "M6", "M7")) else "#69c" for n, _ in rows]
    ax.barh([n for n, _ in rows], v, xerr=[lo, hi], color=colors, capsize=3)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def confusions(title: str, cms: list[tuple[str, list]], path, labels=("négatif", "positif")) -> None:
    cms = [(n, np.array(c)) for n, c in cms if c]
    if not cms:
        return
    fig, axes = plt.subplots(1, len(cms), figsize=(2.6 * len(cms), 2.8))
    for ax, (n, c) in zip(np.atleast_1d(axes), cms):
        ax.imshow(c, cmap="Blues")
        for (i, j), x in np.ndenumerate(c):
            ax.text(j, i, int(x), ha="center", va="center", fontsize=9, color="black")
        ax.set_xticks([0, 1], labels, fontsize=7)
        ax.set_yticks([0, 1], labels, fontsize=7)
        ax.set_xlabel("prédit", fontsize=7)
        ax.set_ylabel("réel", fontsize=7)
        ax.set_title(n.split(" ", 1)[0], fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    md = ["# Résultats expérimentaux (générés par `python -m eval.report` à partir de `results/*.json`)\n"]
    u = load("unfair_tos")
    if u:
        md += [f"## unfair_tos (LexGLUE) — test officiel n={u['n_test']} ; échantillon commun n={u['n_sample']} "
               f"({u['sample_unfair']} phrases abusives) ; date {u['date']}\n",
               "| Modèle | Test complet macro-F1 | Test complet micro-F1 | F1 binaire (abusif) | "
               "Échantillon macro-F1 [IC95] | Échantillon F1 binaire [IC95] | Δ macro-F1 vs M1 [IC95] | Couverture | Latence |",
               "|---|---|---|---|---|---|---|---|---|"]
        for n, r in u["models"].items():
            ft, s = r.get("full_test"), r.get("sample")
            lat = (f"{r['latency_ms_per_item']:.2f} ms/ex." if "latency_ms_per_item" in r else
                   f"{r['latency_s_per_call_mean']:.1f} s/appel ({r.get('batch')} ex.)" if r.get("latency_s_per_call_mean") else "—")
            d = s["macro_f1_boot"].get("diff_vs_ref") if s else None
            md.append(f"| {n} | {ft['macro_f1']:.3f} | {ft['micro_f1']:.3f} | {ft['binary']['f1']:.3f} | " if ft else f"| {n} | — | — | — | ")
            md[-1] += (f"{fmt(s['macro_f1_boot']) if s else '—'} | {fmt(s['binary_f1_boot']) if s else '—'} | "
                       f"{fmt(d) if d else '—'} | {r.get('coverage', 1.0):.0%} | {lat} |")
        md.append("")
        bar_ci("unfair_tos — macro-F1 (8 catégories), échantillon commun, IC 95 % bootstrap",
               [(n, r.get("sample", {}).get("macro_f1_boot")) for n, r in u["models"].items()], FIG / "unfair_macro_f1.png")
        confusions("unfair_tos — détection binaire (échantillon commun)",
                   [(n, r["sample"]["binary"]["confusion"]) for n, r in u["models"].items() if "sample" in r],
                   FIG / "unfair_confusion.png", ("loyale", "abusive"))
        md += _llm_table(u)
    c = load("civil_comments")
    if c:
        md += [f"## Civil Comments — train {c['n_train']}, validation {c['n_validation']}, test {c['n_test']} "
               f"(sous-échantillons des splits officiels) ; échantillon commun n={c['n_sample']} ({c['sample_toxic']} toxiques)\n",
               "| Modèle | Test F1 | Précision | Rappel | ROC-AUC | AP | Échantillon F1 [IC95] | Δ F1 vs M1 [IC95] | Couverture |",
               "|---|---|---|---|---|---|---|---|---|"]
        for n, r in c["models"].items():
            ft, s = r.get("full_test"), r.get("sample")
            row = f"| {n} | "
            row += (f"{ft['f1']:.3f} | {ft['precision']:.3f} | {ft['recall']:.3f} | {ft.get('roc_auc', float('nan')):.3f} | "
                    f"{ft.get('average_precision', float('nan')):.3f} | ") if ft else "— | — | — | — | — | "
            d = s["f1_boot"].get("diff_vs_ref") if s else None
            row += f"{fmt(s['f1_boot']) if s else '—'} | {fmt(d) if d else '—'} | {r.get('coverage', 1.0):.0%} |"
            md.append(row)
        md.append("")
        bar_ci("Civil Comments — F1 (classe toxique), échantillon commun, IC 95 % bootstrap",
               [(n, r.get("sample", {}).get("f1_boot")) for n, r in c["models"].items()], FIG / "civil_f1.png")
        confusions("Civil Comments — matrices de confusion (échantillon commun)",
                   [(n, r["sample"]["confusion"]) for n, r in c["models"].items() if "sample" in r],
                   FIG / "civil_confusion.png", ("non toxique", "toxique"))
        md += _llm_table(c)
    q = load("cuad")
    if q:
        md += [f"## CUAD — split officiel test ({q['n_contracts_test']} contrats)\n", "### Recherche de passages (RAG)\n",
               "| Récupérateur | " + " | ".join(f"Recall@{k}" for k in (1, 3, 5, 10)) + " | MRR@10 | n questions |",
               "|---|---|---|---|---|---|---|"]
        for n, r in q["retrieval"].items():
            md.append(f"| {n} | " + " | ".join(f"{r[f'recall@{k}']:.3f}" for k in (1, 3, 5, 10)) +
                      f" | {r['mrr@10']:.3f} | {r['n_questions']} |")
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for n, r in q["retrieval"].items():
            ax.plot([1, 3, 5, 10], [r[f"recall@{k}"] for k in (1, 3, 5, 10)], marker="o", label=n)
        ax.set_xlabel("k")
        ax.set_ylabel("Recall@k")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7)
        ax.set_title("CUAD — rappel de la recherche de passages", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / "cuad_recall.png", dpi=110)
        plt.close(fig)
        ex = q["extraction"]
        if "skipped" not in ex:
            md += ["\n### Extraction de clauses par LLM (échantillon borné : "
                   f"{q['sample']['contracts']} contrats × {q['sample']['questions_per_contract']} questions)\n",
                   "| Mode | n | Réponses trouvées (F1 jetons ≥ 0,5) | F1 jetons moyen | Abstentions correctes | "
                   "Citations hallucinées | Citations réalignées | Appels live/cache | Latence moy. | Jetons entrée/sortie |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for n, r in ex.items():
                if "n_questions" not in r:
                    continue
                f = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
                md.append(f"| {n} | {r['n_questions']} | {f(r['answer_found_rate'])} | {f(r['mean_token_f1_answerable'])} | "
                          f"{f(r['correct_abstention_rate'])} | {f(r['hallucinated_quote_rate'])} | {f(r['aligned_quote_rate'])} | "
                          f"{r['calls_live']}/{r['calls_cached']} | {f(r['latency_s_per_call_mean'])} s | "
                          f"{r['prompt_tokens']}/{r['completion_tokens']} |")
        md.append("")
    (RESULTS / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("écrit :", RESULTS / "RESULTS.md", sorted(p.name for p in FIG.glob("*.png")))


def _llm_table(res: dict) -> list[str]:
    rows = [(n, r) for n, r in res["models"].items() if r.get("family") == "llm" and "skipped" not in r]
    if not rows:
        return []
    out = ["Consommation API et sorties invalides (LLM) :\n",
           "| Modèle | Appels live | Appels en cache | Lots en échec | Jetons entrée | Jetons sortie | Sorties invalides | "
           "Labels hors schéma | Ids manquants |", "|---|---|---|---|---|---|---|---|---|"]
    for n, r in rows:
        out.append(f"| {n} | {r['calls_live']} | {r['calls_cached']} | {r['failed_batches']} | {r['prompt_tokens']} | "
                   f"{r['completion_tokens']} | {r['invalid_outputs']} | {r.get('out_of_schema', 0)} | {r['missing_ids']} |")
    return out + [""]


if __name__ == "__main__":
    main()
