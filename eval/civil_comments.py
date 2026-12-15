"""Évaluation Civil Comments (toxicité langagière, EN, binaire : toxicity ≥ 0,5).

Échantillons bornés (disque / CPU : embeddings ≈ 20 textes/s sur ce poste) : train = 10 000 tirés des 30 000
préparés par eval.data, validation et test = 5 000 chacun tirés des splits officiels (seed 42). Seuils et C choisis sur validation. LLM : n exemples tirés du sous-échantillon de test,
communs à tous les modèles. M7 = few-shot avec plus proches voisins du TRAIN.

Usage : python -m eval.civil_comments --n-llm 300
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from etics.config import ROOT, load_config
from etics.llm import LLM

from . import common

N_EVAL = 5000
N_TRAIN = 10000
MAX_CHARS = 1000
BATCH = 25
SYSTEM = (
    "You moderate online comments. For each numbered comment, say whether it is toxic: rude, disrespectful, "
    "insulting, threatening, obscene or hateful enough to make someone leave a discussion. Criticism, disagreement "
    "or strong opinions without insults are not toxic. Answer only with JSON: "
    '{"results": [{"id": <id>, "toxic": true|false}]} with one entry per comment.'
)


def load(split: str, n: int | None) -> tuple[list[str], np.ndarray]:
    df = pd.read_parquet(ROOT / "data" / "eval" / f"civil_{split}.parquet")
    if n and len(df) > n:
        df = df.sample(n=n, random_state=common.SEED)
    return df["text"].tolist(), (df["toxicity"].to_numpy() >= 0.5).astype(int).reshape(-1, 1)


def clip(t: str) -> str:
    return " ".join(t.split())[:MAX_CHARS]


def parse(raw: dict, chunk: list[dict], stats: dict) -> dict:
    out, ids = {}, {it["id"] for it in chunk}
    for r in raw.get("results") or []:
        if not isinstance(r, dict) or r.get("id") not in ids or not isinstance(r.get("toxic"), bool):
            stats["invalid_outputs"] += 1
            continue
        out[r["id"]] = np.array([int(r["toxic"])])
    return out


def main(n_llm: int) -> None:
    X_tr, y_tr = load("train", N_TRAIN)
    X_va, y_va = load("validation", N_EVAL)
    X_te, y_te = load("test", N_EVAL)
    rng = np.random.default_rng(common.SEED)
    sample = np.sort(rng.choice(len(X_te), size=min(n_llm, len(X_te)), replace=False))
    E = {s: common.embed_cached(f"civil_{s}", [clip(t) for t in X]) for s, X in [("train", X_tr), ("validation", X_va), ("test", X_te)]}
    feats = {"tfidf": (X_tr, X_va, X_te), "emb": (E["train"], E["validation"], E["test"]),
             "dummy": (E["train"], E["validation"], E["test"])}
    results = {"task": "civil_comments", "n_train": len(X_tr), "n_validation": len(X_va), "n_test": len(X_te),
               "n_sample": int(len(sample)), "sample_toxic": int(y_te[sample].sum()), "models": {}}
    preds = {}
    for name, (feat, clf) in common.CLASSICAL.items():
        tr, va, te = feats[feat]
        (predict, C, th), t_fit = common.timed(common.fit_classical, feat, clf, tr, y_tr, va, y_va)
        (P, S), t_pred = common.timed(predict, te)
        P = P.astype(int)
        results["models"][name] = {"family": "classique", "C": C, "thresholds_from": "validation", "fit_s": t_fit,
                                   "latency_ms_per_item": 1000 * t_pred / len(te),
                                   "full_test": common.binary_metrics(y_te[:, 0], P[:, 0], None if S is None else S[:, 0])}
        preds[name] = P[sample]
        print(f"{name}: F1 {results['models'][name]['full_test']['f1']:.3f}")

    llm = LLM(ROOT / load_config()["llm_cache_dir"])
    items = [{"id": int(i), "text": clip(X_te[i])} for i in sample]
    demo_idx = list(rng.choice(np.flatnonzero(y_tr[:, 0] == 1), 5, replace=False)) + \
        list(rng.choice(np.flatnonzero(y_tr[:, 0] == 0), 5, replace=False))
    demos = "\n".join(f'- "{clip(X_tr[i])}" -> toxic={bool(y_tr[i, 0])}' for i in demo_idx)

    def user_zero(chunk):
        return "\n".join(f"{it['id']}. {it['text']}" for it in chunk)

    def user_few(chunk):
        return "Labelled examples:\n" + demos + "\n\nComments:\n" + user_zero(chunk)

    def user_rag(chunk):
        nn = np.argsort(-(E["test"][[it["id"] for it in chunk]] @ E["train"].T), axis=1)[:, :3]
        idx = list(dict.fromkeys(nn.ravel().tolist()))
        ex = "\n".join(f'- "{clip(X_tr[i])}" -> toxic={bool(y_tr[i, 0])}' for i in idx)
        return "Most similar labelled examples (from training data):\n" + ex + "\n\nComments:\n" + user_zero(chunk)

    for name, make in [("M5 LLM zero-shot", user_zero), ("M6 LLM few-shot", user_few), ("M7 LLM + RAG (kNN train)", user_rag)]:
        if not llm.available:
            results["models"][name] = {"family": "llm", "skipped": "aucune clé API"}
            continue
        got, stats = common.llm_batches(llm, SYSTEM, items, make, parse, BATCH)
        results["models"][name] = {"family": "llm", "model": ",".join(m for _, m, _ in llm.backends), "batch": BATCH,
                                   "coverage": len(got) / len(sample), **stats}
        preds[name] = np.array([got.get(int(i), np.array([0])) for i in sample])
        print(f"{name}: {stats['n_items_predicted']}/{len(sample)} prédits, appels live {stats['calls_live']}")

    ys = y_te[sample]
    ref = preds["M1 TF-IDF + LogReg"]
    for name, r in results["models"].items():
        if r.get("family") == "classique" or r.get("coverage") == 1.0:
            r["sample"] = {**common.binary_metrics(ys[:, 0], preds[name][:, 0]),
                           "f1_boot": common.bootstrap(lambda y, p: f1_score(y, p, zero_division=0), ys[:, 0],
                                                         preds[name][:, 0], ref=ref[:, 0])}
    (common.RESULTS / "civil_comments_errors.json").write_text(json.dumps(
        {name: [{"id": int(i), "text": clip(X_te[i]), "gold": int(y_te[i, 0]), "pred": int(p[0])}
                for i, p in zip(sample, preds[name]) if p[0] != y_te[i, 0]] for name in preds},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("écrit :", common.save("civil_comments", results))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-llm", type=int, default=300)
    main(ap.parse_args().n_llm)
