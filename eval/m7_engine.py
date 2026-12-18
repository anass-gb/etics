"""Moteur de toxicité ETICS avec et sans exemples annotés récupérés (approche M7) — unfair_tos, phrase par phrase.

Règle de décision fixée AVANT exécution (pas d'optimisation sur le test déjà consulté) :
- échantillons : 300 phrases du split VALIDATION (même tirage que eval.calibration) et l'échantillon commun du TEST ;
- exemples tirés du split TRAIN uniquement, k = 4 voisins par phrase, au plus 60 exemples par lot (valeurs a priori,
  non réglées) ;
- seuil de constat = configuration (0,5), inchangé ;
- M7 devient le réglage par défaut de l'application seulement si, sur la VALIDATION, Δ F1 (M7 − base) > 0 avec un IC95
  bootstrap apparié qui exclut 0. Le test est mesuré une seule fois, après la décision, pour information.

    python -m eval.m7_engine                       # modèle configuré (.env)
    python -m eval.m7_engine --model gemini-2.5-flash-lite --tag flash_lite
"""
import argparse
import json
import os

import numpy as np

from etics.config import ROOT, load_config
from etics.examples import ExampleStore, UNFAIR_TYPES
from etics.llm import LLM
from eval import common
from eval.calibration import f1, score_sentences
from eval.unfair_tos import load


def main(n_val: int, model: str | None, tag: str) -> None:
    if model:
        os.environ["GEMINI_MODEL"] = model
    cfg = load_config()
    tox = cfg["toxicity"]
    llm = LLM(ROOT / cfg["llm_cache_dir"])
    system = (ROOT / "prompts" / "toxicity.txt").read_text(encoding="utf-8")
    rng = np.random.default_rng(common.SEED)
    Xv, Yv = load("validation")
    iv = np.sort(rng.choice(len(Xv), size=min(n_val, len(Xv)), replace=False))  # identique à eval.calibration
    Xt, Yt = load("test")
    it = np.array(json.loads((ROOT / "results" / "unfair_tos.json").read_text())["sample_ids"])
    Xtr, Ytr = load("train")
    E = {s: common.embed_cached(f"unfair_{s}", X) for s, X in [("train", Xtr), ("validation", Xv), ("test", Xt)]}
    lookup = {**{t: E["validation"][i] for i, t in enumerate(Xv)}, **{t: E["test"][i] for i, t in enumerate(Xt)}}
    store = ExampleStore(Xtr, [[UNFAIR_TYPES[j] for j in np.flatnonzero(y)] for y in Ytr], E["train"],
                         lambda texts: np.stack([lookup[t] for t in texts]), k=4, max_examples=60)
    thr = tox["finding_threshold"]
    out = {"task": "moteur ETICS sans/avec exemples récupérés (M7) — unfair_tos, phrase abusive = au moins un label",
           "model": ",".join(m for _, m, _ in llm.backends), "threshold": thr, "k": 4, "max_examples": 60,
           "decision_rule": "M7 par défaut si Δ F1 validation > 0 et IC95 apparié excluant 0 ; test mesuré après décision"}
    for split, X, Y, idx in [("validation", Xv, Yv, iv), ("test", Xt, Yt, it)]:
        texts, y = [X[i] for i in idx], Y[idx].max(1)
        s0, st0 = score_sentences(texts, llm, system, tox)
        s1, st1 = score_sentences(texts, llm, system, tox, examples=store)
        ok = ~np.isnan(s0) & ~np.isnan(s1)  # mêmes phrases pour les deux variantes (appariement)
        p0, p1 = (s0[ok] >= thr).astype(int), (s1[ok] >= thr).astype(int)
        out[split] = {"n_requested": int(len(idx)), "n_scored_both": int(ok.sum()), "n_positive": int(y[ok].sum()),
                      "baseline": {**st0, "f1": common.bootstrap(f1, y[ok], p0)},
                      "m7": {**st1, "f1": common.bootstrap(f1, y[ok], p1, ref=p0)}}
        d = out[split]["m7"]["f1"]["diff_vs_ref"]
        print(f"{split}: F1 base {out[split]['baseline']['f1']['value']:.3f} → M7 {out[split]['m7']['f1']['value']:.3f} "
              f"(Δ {d['value']:+.3f} IC95 [{d['ci95'][0]:+.3f} ; {d['ci95'][1]:+.3f}])")
        if split == "validation":
            out["decision"] = "M7 adopté" if d["value"] > 0 and d["ci95"][0] > 0 else "M7 non adopté par défaut"
            print("décision (validation seule) :", out["decision"])
    print("écrit :", common.save("m7_engine" + (f"_{tag}" if tag else ""), out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--model")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(a.n_val, a.model, a.tag)
