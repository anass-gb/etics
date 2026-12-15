"""Outils d'évaluation partagés : modèles M0–M4, métriques, seuils sur validation, bootstrap, LLM par lots."""
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from etics.config import ROOT, load_config

RESULTS = ROOT / "results"
SEED = 42
N_BOOT = 1000
EMB_CACHE = ROOT / "data" / "eval" / "emb"
CLASSICAL = {
    "M0 Dummy (stratifié)": ("dummy", None),
    "M1 TF-IDF + LogReg": ("tfidf", "lr"),
    "M2 TF-IDF + LinearSVM": ("tfidf", "svm"),
    "M3 Embeddings + LogReg": ("emb", "lr"),
    "M4 Embeddings + LinearSVM": ("emb", "svm"),
}
C_GRID = [0.1, 1.0, 10.0]


def embed_cached(name: str, texts: list[str]) -> np.ndarray:
    """Embeddings multilingues du projet, mis en cache disque (clé = nom du jeu + taille)."""
    EMB_CACHE.mkdir(parents=True, exist_ok=True)
    path = EMB_CACHE / f"{name}_{len(texts)}.npy"
    if path.exists():
        return np.load(path)
    from etics.index import Embedder

    vecs = Embedder(load_config()["embedding_model"], cache_dir=str(ROOT / "data" / "models"))(texts)
    np.save(path, vecs)
    return vecs


def _estimator(kind: str, C: float):
    if kind == "lr":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED)
    return LinearSVC(C=C, class_weight="balanced", random_state=SEED)


def _scores(model, X) -> np.ndarray:
    return model.predict_proba(X) if hasattr(model, "predict_proba") else model.decision_function(X)


def _score_matrix(model, X, single: bool) -> np.ndarray:
    """Matrice (n, labels) de scores ; en binaire, probabilité/marge de la classe positive."""
    s = _scores(model, X)
    if single:
        s = s[:, 1] if s.ndim == 2 else s
        return s.reshape(-1, 1)
    return s


def best_thresholds(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Seuil par label maximisant le F1 sur la VALIDATION (candidats = quantiles des scores)."""
    out = []
    for j in range(y.shape[1]):
        cands = np.unique(np.quantile(s[:, j], np.linspace(0.5, 0.999, 120)))
        f1s = [f1_score(y[:, j], s[:, j] >= t, zero_division=0) for t in cands]
        out.append(cands[int(np.argmax(f1s))])
    return np.array(out)


def fit_classical(feat: str, clf: str | None, X_tr, y_tr, X_va, y_va):
    """Hyperparamètre C et seuils choisis sur validation uniquement. Renvoie (prédicteur, C, seuils)."""
    if feat == "dummy":
        m = DummyClassifier(strategy="stratified", random_state=SEED).fit(X_tr, y_tr)
        return (lambda X: (np.asarray(m.predict(X)).reshape(len(X), -1), None)), None, None
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True) if feat == "tfidf" else None
    A_tr = vec.fit_transform(X_tr) if vec else X_tr
    A_va = vec.transform(X_va) if vec else X_va
    best, single = None, y_tr.shape[1] == 1
    for C in C_GRID:
        m = (_estimator(clf, C) if single else OneVsRestClassifier(_estimator(clf, C))).fit(A_tr, y_tr.ravel() if single else y_tr)
        s_va = _score_matrix(m, A_va, single)
        th = best_thresholds(y_va, s_va)
        f1 = f1_score(y_va, (s_va >= th).astype(int), average="macro", zero_division=0)
        if best is None or f1 > best[0]:
            best = (f1, C, m, th)
    _, C, m, th = best

    def predict(X):
        s = _score_matrix(m, vec.transform(X) if vec else X, single)
        return s >= th, s

    return predict, C, th.tolist()


def binary_metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    out = {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0), "accuracy": accuracy_score(y, pred),
           "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist()}
    if score is not None and len(set(y)) == 2:
        out["roc_auc"] = roc_auc_score(y, score)
        out["average_precision"] = average_precision_score(y, score)
        fpr, tpr, _ = roc_curve(y, score)
        keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 100)).astype(int))
        out["roc_curve"] = {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()}
    return out


def multilabel_metrics(Y: np.ndarray, P: np.ndarray, labels: list[str]) -> dict:
    return {
        "micro_f1": f1_score(Y, P, average="micro", zero_division=0),
        "macro_f1": f1_score(Y, P, average="macro", zero_division=0),
        "per_label": {l: {"precision": precision_score(Y[:, j], P[:, j], zero_division=0),
                          "recall": recall_score(Y[:, j], P[:, j], zero_division=0),
                          "f1": f1_score(Y[:, j], P[:, j], zero_division=0), "support": int(Y[:, j].sum()),
                          "confusion": confusion_matrix(Y[:, j], P[:, j], labels=[0, 1]).tolist()}
                      for j, l in enumerate(labels)},
    }


def bootstrap(metric, y, p, n: int = N_BOOT, seed: int = SEED, ref=None) -> dict:
    """IC 95 % percentile. Mêmes rééchantillonnages pour tous les modèles (seed fixe) ⇒ comparaisons appariées.
    Si `ref` (prédictions d'un autre modèle) est fourni, renvoie aussi l'IC de la différence metric(p) − metric(ref)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    vals = np.array([metric(y[i], p[i]) for i in idx])
    out = {"value": float(metric(y, p)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
    if ref is not None:
        diff = vals - np.array([metric(y[i], ref[i]) for i in idx])
        out["diff_vs_ref"] = {"value": float(metric(y, p) - metric(y, ref)),
                              "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
    return out


def llm_batches(llm, system: str, items: list[dict], make_user, parse, batch: int) -> tuple[dict, dict]:
    """Interroge le LLM par lots. Renvoie (prédictions par id, statistiques : appels, latence, jetons, erreurs).
    Un lot en échec (quota…) laisse ses exemples sans prédiction : ils sont comptés, jamais inventés."""
    preds, stats = {}, {"calls_live": 0, "calls_cached": 0, "latency_s": [], "prompt_tokens": 0,
                        "completion_tokens": 0, "failed_batches": 0, "errors": [], "invalid_outputs": 0,
                        "missing_ids": 0, "out_of_schema": 0}
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        try:
            raw = llm.complete_json(system, make_user(chunk))
        except Exception as e:
            stats["failed_batches"] += 1
            stats["errors"].append(str(e)[:200])
            continue
        meta = llm.last
        stats["calls_cached" if meta.get("cached") else "calls_live"] += 1
        if meta.get("latency") is not None:
            stats["latency_s"].append(meta["latency"])
        stats["prompt_tokens"] += meta.get("prompt_tokens") or 0
        stats["completion_tokens"] += meta.get("completion_tokens") or 0
        got = parse(raw, chunk, stats)
        stats["missing_ids"] += sum(it["id"] not in got for it in chunk)
        preds.update(got)
    lat = stats.pop("latency_s")
    stats["latency_s_per_call_mean"] = float(np.mean(lat)) if lat else None
    stats["n_items_predicted"] = len(preds)
    return preds, stats


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def save(name: str, payload: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    payload = {"date": date.today().isoformat(), "seed": SEED, "n_bootstrap": N_BOOT, **payload}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return path
