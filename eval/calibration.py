"""Calibration du score de toxicité de l'application (moteur réel `etics.toxicity.detect`) sur LexGLUE unfair_tos.

Protocole sans fuite :
- ajustement (seuil de décision + régression isotone score → probabilité) sur un échantillon du split VALIDATION ;
- mesure, avec seuil et calibrateur figés, sur l'échantillon commun du TEST déjà utilisé pour M0–M7
  (`results/unfair_tos.json` → sample_ids), donc comparable aux autres modèles.
Score d'une phrase = gravité maximale des constats prouvés (axes bloquants) dont la citation est dans la phrase ; 0 sinon.
Une phrase d'un lot en échec n'a pas de score : elle est exclue et comptée (jamais imputée).

    python -m eval.calibration --n-val 300
"""
import argparse
import json

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, f1_score

from etics.config import ROOT, load_config
from etics.llm import LLM
from etics.toxicity import detect
from eval import common
from eval.unfair_tos import load

GROUP = 25
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]


def score_sentences(texts: list[str], llm, system: str, cfg: dict, examples=None) -> tuple[np.ndarray, dict]:
    scores = np.full(len(texts), np.nan)
    stats = {"calls_live": 0, "calls_cached": 0, "failed_groups": 0, "findings": 0, "prompt_tokens": 0,
             "completion_tokens": 0, "latency_s": []}
    for k in range(0, len(texts), GROUP):
        # une phrase = un passage ; le numéro de « page » identifie la phrase dans le lot
        chunks = [{"seq": i, "page": i + 1, "text": t} for i, t in enumerate(texts[k:k + GROUP])]
        findings, cov, _ = detect(chunks, llm, system, "contrat", "en", cfg, examples=examples)
        if cov < 1:
            stats["failed_groups"] += 1
            continue
        meta = llm.last
        stats["calls_cached" if meta.get("cached") else "calls_live"] += 1
        stats["prompt_tokens"] += meta.get("prompt_tokens") or 0
        stats["completion_tokens"] += meta.get("completion_tokens") or 0
        if meta.get("latency") is not None:
            stats["latency_s"].append(meta["latency"])
        s = np.zeros(len(chunks))
        for f in findings:
            if f.axis.value in cfg["blocking_axes"]:
                stats["findings"] += 1
                s[f.evidence.page - 1] = max(s[f.evidence.page - 1], f.score)
        scores[k:k + len(chunks)] = s
    lat = stats.pop("latency_s")
    stats["latency_s_per_call_mean"] = float(np.mean(lat)) if lat else None
    return scores, stats


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [{"bin": f"{edges[b]:.1f}–{edges[b + 1]:.1f}", "n": int((idx == b).sum()), "mean_score": float(p[idx == b].mean()),
             "observed_rate": float(y[idx == b].mean())} for b in range(bins) if (idx == b).any()]


def f1(y, p):
    return f1_score(y, p, zero_division=0)


def main(n_val: int) -> None:
    cfg = load_config()
    tox = cfg["toxicity"]
    llm = LLM(ROOT / cfg["llm_cache_dir"])
    system = (ROOT / "prompts" / "toxicity.txt").read_text(encoding="utf-8")
    rng = np.random.default_rng(common.SEED)

    Xv, Yv = load("validation")
    iv = np.sort(rng.choice(len(Xv), size=min(n_val, len(Xv)), replace=False))
    Xt, Yt = load("test")
    it = np.array(json.loads((ROOT / "results" / "unfair_tos.json").read_text())["sample_ids"])

    sv, stat_v = score_sentences([Xv[i] for i in iv], llm, system, tox)
    st_, stat_t = score_sentences([Xt[i] for i in it], llm, system, tox)
    yv, yt = Yv[iv].max(1), Yt[it].max(1)
    mv, mt = ~np.isnan(sv), ~np.isnan(st_)
    yv, sv, yt, st_ = yv[mv], sv[mv], yt[mt], st_[mt]

    sweep = [{"threshold": t, "f1": f1(yv, (sv >= t).astype(int))} for t in THRESHOLDS]
    best = max(sweep, key=lambda r: (r["f1"], -abs(r["threshold"] - tox["finding_threshold"])))["threshold"]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sv, yv)
    cal_t = iso.predict(st_)

    configured = (st_ >= tox["finding_threshold"]).astype(int)
    tuned = (st_ >= best).astype(int)
    res = {
        "task": "calibration du score de toxicité (moteur ETICS) — unfair_tos, phrase abusive = au moins un label",
        "model": ",".join(m for _, m, _ in llm.backends),
        "group_size": GROUP,
        "validation": {"n_requested": int(len(iv)), "n_scored": int(mv.sum()), "n_positive": int(yv.sum()), **stat_v,
                       "threshold_sweep": sweep, "best_threshold": best,
                       "brier_raw": float(brier_score_loss(yv, sv)), "ece_raw": ece(yv, sv),
                       "reliability_raw": reliability(yv, sv)},
        "test_sample": {"n_requested": int(len(it)), "n_scored": int(mt.sum()), "n_positive": int(yt.sum()), **stat_t,
                        "configured_threshold": tox["finding_threshold"],
                        "f1_configured": common.bootstrap(f1, yt, configured),
                        "f1_validation_threshold": common.bootstrap(f1, yt, tuned, ref=configured),
                        "brier_raw": float(brier_score_loss(yt, st_)), "brier_isotonic": float(brier_score_loss(yt, cal_t)),
                        "ece_raw": ece(yt, st_), "ece_isotonic": ece(yt, cal_t),
                        "reliability_raw": reliability(yt, st_), "reliability_isotonic": reliability(yt, cal_t)},
        "isotonic_map": {"x": [float(x) for x in iso.X_thresholds_], "y": [float(y) for y in iso.y_thresholds_]},
    }
    print(f"validation : seuil optimal {best} ; test : F1@{tox['finding_threshold']} = {res['test_sample']['f1_configured']['value']:.3f}"
          f", F1@{best} = {res['test_sample']['f1_validation_threshold']['value']:.3f} ; Brier brut {res['test_sample']['brier_raw']:.3f}"
          f" → isotone {res['test_sample']['brier_isotonic']:.3f}")
    print("écrit :", common.save("calibration", res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-val", type=int, default=300)
    main(ap.parse_args().n_val)
