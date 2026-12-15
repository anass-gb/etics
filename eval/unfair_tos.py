"""Évaluation LexGLUE unfair_tos (clauses abusives de CGU, EN, multilabel 8 catégories + détection binaire).

M0–M4 entraînés sur train, C et seuils choisis sur validation, évalués sur le test complet ET sur l'échantillon commun.
M5–M7 (LLM) évalués sur l'échantillon commun (n tiré du test, seed 42) : tous les modèles sont comparés sur les
mêmes exemples. M7 = few-shot dont les exemples sont les plus proches voisins récupérés dans le TRAIN (RAG, sans fuite).

Usage : python -m eval.unfair_tos --n-llm 300
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from etics.config import ROOT, load_config
from etics.llm import LLM

from . import common
from .data import UNFAIR_LABELS

EN = ["Limitation of liability", "Unilateral termination", "Unilateral change", "Content removal",
      "Contract by using", "Choice of law", "Jurisdiction", "Arbitration"]
SYSTEM = (
    "You are a legal analyst. For each numbered sentence from an online Terms of Service, list which of these "
    "potentially unfair clause types it contains (zero, one or several): " + "; ".join(EN) + ". "
    "Most sentences contain none. Answer only with JSON: "
    '{"results": [{"id": <id>, "labels": [<exact type names>]}]} with one entry per sentence.'
)
BATCH = 25


def load(split: str) -> tuple[list[str], np.ndarray]:
    df = pd.read_parquet(ROOT / "data" / "eval" / f"unfair_tos_{split}.parquet")
    Y = np.zeros((len(df), 8), dtype=int)
    for i, labels in enumerate(df["labels"]):
        Y[i, list(labels)] = 1
    return df["text"].tolist(), Y


def demo_block(texts: list[str], Y: np.ndarray) -> str:
    return "\n".join(f'- "{t}" -> {[EN[j] for j in np.flatnonzero(y)]}' for t, y in zip(texts, Y))


def parse(raw: dict, chunk: list[dict], stats: dict) -> dict:
    out, ids = {}, {it["id"] for it in chunk}
    for r in raw.get("results") or []:
        if not isinstance(r, dict) or r.get("id") not in ids or not isinstance(r.get("labels"), list):
            stats["invalid_outputs"] += 1
            continue
        y = np.zeros(8, dtype=int)
        for lab in r["labels"]:
            if lab in EN:
                y[EN.index(lab)] = 1
            else:
                stats["out_of_schema"] += 1
        out[r["id"]] = y
    return out


def main(n_llm: int) -> None:
    X_tr, Y_tr = load("train")
    X_va, Y_va = load("validation")
    X_te, Y_te = load("test")
    rng = np.random.default_rng(common.SEED)
    sample = np.sort(rng.choice(len(X_te), size=min(n_llm, len(X_te)), replace=False))

    E = {s: common.embed_cached(f"unfair_{s}", X) for s, X in [("train", X_tr), ("validation", X_va), ("test", X_te)]}
    feats = {"tfidf": (X_tr, X_va, X_te), "emb": (E["train"], E["validation"], E["test"]), "dummy": (E["train"], E["validation"], E["test"])}
    preds_sample, results = {}, {"task": "unfair_tos", "labels": UNFAIR_LABELS, "n_test": len(X_te),
                                 "n_sample": int(len(sample)), "sample_unfair": int(Y_te[sample].any(1).sum()),
                                 "models": {}}
    for name, (feat, clf) in common.CLASSICAL.items():
        tr, va, te = feats[feat]
        (predict, C, th), t_fit = common.timed(common.fit_classical, feat, clf, tr, Y_tr, va, Y_va)
        (P, S), t_pred = common.timed(predict, te)
        P = P.astype(int)
        score_bin = S.max(1) if S is not None else None
        r = {"family": "classique", "C": C, "thresholds_from": "validation", "fit_s": t_fit,
             "latency_ms_per_item": 1000 * t_pred / len(te),
             "full_test": {**common.multilabel_metrics(Y_te, P, UNFAIR_LABELS),
                           "binary": common.binary_metrics(Y_te.any(1), P.any(1), score_bin)}}
        preds_sample[name] = P[sample]
        results["models"][name] = r
        print(f"{name}: test macro-F1 {r['full_test']['macro_f1']:.3f}")

    cfg = load_config()
    llm = LLM(ROOT / cfg["llm_cache_dir"])
    items = [{"id": int(i), "text": X_te[i]} for i in sample]
    fs_idx = []
    for j in range(8):
        fs_idx += list(rng.choice(np.flatnonzero(Y_tr[:, j]), 2, replace=False))
    fs_idx += list(rng.choice(np.flatnonzero(~Y_tr.any(1)), 8, replace=False))
    fixed_demos = demo_block([X_tr[i] for i in fs_idx], Y_tr[fs_idx])

    def user_zero(chunk):
        return "\n".join(f"{it['id']}. {it['text']}" for it in chunk)

    def user_few(chunk):
        return "Labelled examples:\n" + fixed_demos + "\n\nSentences:\n" + user_zero(chunk)

    def user_rag(chunk):
        q = E["test"][[it["id"] for it in chunk]]
        nn = np.argsort(-(q @ E["train"].T), axis=1)[:, :4]
        idx = list(dict.fromkeys(nn.ravel().tolist()))
        return "Most similar labelled examples (from training data):\n" + demo_block([X_tr[i] for i in idx], Y_tr[idx]) \
            + "\n\nSentences:\n" + user_zero(chunk)

    for name, make in [("M5 LLM zero-shot", user_zero), ("M6 LLM few-shot", user_few), ("M7 LLM + RAG (kNN train)", user_rag)]:
        if not llm.available:
            results["models"][name] = {"family": "llm", "skipped": "aucune clé API"}
            continue
        got, stats = common.llm_batches(llm, SYSTEM, items, make, parse, BATCH)
        results["models"][name] = {"family": "llm", "model": ",".join(m for _, m, _ in llm.backends), "batch": BATCH, **stats}
        preds_sample[name] = np.array([got.get(int(i), np.zeros(8, dtype=int)) for i in sample])
        results["models"][name]["coverage"] = len(got) / len(sample)
        print(f"{name}: {stats['n_items_predicted']}/{len(sample)} prédits, appels live {stats['calls_live']}")

    covered = [m for m, r in results["models"].items() if r.get("family") == "classique" or r.get("coverage") == 1.0]
    Ys = Y_te[sample]
    ref = preds_sample.get("M1 TF-IDF + LogReg")
    for name in covered:
        P = preds_sample[name]
        results["models"][name]["sample"] = {
            **common.multilabel_metrics(Ys, P, UNFAIR_LABELS),
            "binary": common.binary_metrics(Ys.any(1), P.any(1)),
            "macro_f1_boot": common.bootstrap(lambda y, p: f1_score(y, p, average="macro", zero_division=0), Ys, P, ref=ref),
            "micro_f1_boot": common.bootstrap(lambda y, p: f1_score(y, p, average="micro", zero_division=0), Ys, P, ref=ref),
            "binary_f1_boot": common.bootstrap(lambda y, p: f1_score(y.any(1), p.any(1), zero_division=0), Ys, P,
                                               ref=ref),
        }
    results["sample_ids"] = sample.tolist()
    errors = {name: [int(i) for i, y, p in zip(sample, Ys, preds_sample[name]) if (y != p).any()] for name in covered}
    (common.RESULTS / "unfair_tos_errors.json").parent.mkdir(exist_ok=True)
    (common.RESULTS / "unfair_tos_errors.json").write_text(json.dumps(
        {name: [{"id": i, "text": X_te[i], "gold": [EN[j] for j in np.flatnonzero(Y_te[i])],
                 "pred": [EN[j] for j in np.flatnonzero(preds_sample[name][list(sample).index(i)])]} for i in ids]
         for name, ids in errors.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("écrit :", common.save("unfair_tos", results))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-llm", type=int, default=300)
    main(ap.parse_args().n_llm)
