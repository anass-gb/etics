"""Évaluation CUAD (split officiel test, contrats EN) : composant RAG et extraction de clauses.

1) Recherche de passages (sans LLM, toutes les questions avec réponse) : M0 aléatoire, TF-IDF (≈ M1/M2),
   embeddings multilingues du projet (≈ M3/M4). Recall@k et MRR@10.
2) Extraction de clauses par LLM sur un échantillon borné : M5 = contrat entier (tronqué) en contexte,
   M7 = LLM + RAG (passages récupérés). Mesures : réponses correctes, abstentions correctes,
   citations hallucinées (introuvables dans le contrat), latence, jetons.

Usage : python -m eval.cuad --contracts 8 --questions 4
"""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from etics import index
from etics.config import ROOT, load_config
from etics.evidence import locate, norm
from etics.ingest import Document, Page
from etics.llm import LLM

from . import common

KS = (1, 3, 5, 10)
FULL_CONTEXT_CHARS = 60000
SYSTEM = (
    "You review commercial contracts. For each question id, copy VERBATIM the shortest contract excerpt that answers "
    "it, or null if the contract does not contain such a clause. Never paraphrase. Answer only with JSON: "
    '{"answers": [{"id": "<id>", "quote": "<verbatim excerpt>" | null}]}'
)


def category(question: str) -> str:
    m = re.search(r'related to "([^"]+)"', question)
    return m.group(1) if m else question[:60]


def chunks_of(context: str) -> list[dict]:
    return [{"seq": i, "page": 1, "text": t}
            for i, (_, t) in enumerate(index.chunk(Document("c", "txt", "", [Page(1, context)])))]


def relevant(chunk_text: str, answers: list[str]) -> bool:
    c = norm(chunk_text)
    return any(norm(a)[:80] in c or c in norm(a) for a in answers if a.strip())


def token_f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    common_ = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not p or not g or not common_:
        return 0.0
    prec, rec = common_ / len(p), common_ / len(g)
    return 2 * prec * rec / (prec + rec)


def retrieval_eval(df: pd.DataFrame) -> dict:
    rng = np.random.default_rng(common.SEED)
    contracts = df.drop_duplicates("contract")[["contract", "context"]]
    all_chunks = {r.contract: chunks_of(r.context) for r in contracts.itertuples()}
    flat = [(c, ch["text"]) for c, chs in all_chunks.items() for ch in chs]
    E = common.embed_cached("cuad_chunks", [t for _, t in flat])
    offsets, pos = {}, 0
    for c, chs in all_chunks.items():
        offsets[c] = (pos, pos + len(chs))
        pos += len(chs)
    qs = df[df.answers.map(len) > 0]
    Q = common.embed_cached("cuad_questions", qs.question.tolist())
    ranks = {"M0 aléatoire": [], "TF-IDF (≈M1/M2)": [], "Embeddings multilingues (≈M3/M4)": []}
    for qi, r in enumerate(qs.itertuples()):
        a, b = offsets[r.contract]
        texts = [t for _, t in flat[a:b]]
        rel = np.array([relevant(t, list(r.answers)) for t in texts])
        if not rel.any():
            continue
        tf = TfidfVectorizer(sublinear_tf=True).fit(texts + [r.question])
        orders = {
            "M0 aléatoire": rng.permutation(len(texts)),
            "TF-IDF (≈M1/M2)": np.argsort(-(tf.transform(texts) @ tf.transform([r.question]).T).toarray()[:, 0]),
            "Embeddings multilingues (≈M3/M4)": np.argsort(-(E[a:b] @ Q[qi])),
        }
        for name, order in orders.items():
            hits = np.flatnonzero(rel[order])
            ranks[name].append(int(hits[0]) + 1)
    out = {}
    for name, rk in ranks.items():
        rk = np.array(rk)
        out[name] = {**{f"recall@{k}": float((rk <= k).mean()) for k in KS},
                     "mrr@10": float(np.where(rk <= 10, 1 / rk, 0).mean()), "n_questions": int(len(rk))}
    return out


def extraction_eval(df: pd.DataFrame, n_contracts: int, n_questions: int) -> dict:
    llm = LLM(ROOT / load_config()["llm_cache_dir"])
    if not llm.available:
        return {"skipped": "aucune clé API"}
    rng = np.random.default_rng(common.SEED)
    picked = rng.choice(df.contract.unique(), n_contracts, replace=False)
    embed = index.Embedder(load_config()["embedding_model"], cache_dir=str(ROOT / "data" / "models"))
    results = {}
    for mode in ("M5 LLM contrat entier", "M7 LLM + RAG"):
        rows, live, cached, lat, ptok, ctok, failed = [], 0, 0, [], 0, 0, 0
        for c in picked:
            sub = df[df.contract == c]
            pos, neg = sub[sub.answers.map(len) > 0], sub[sub.answers.map(len) == 0]
            k = n_questions // 2
            qs = pd.concat([pos.sample(min(k, len(pos)), random_state=common.SEED),
                            neg.sample(min(n_questions - min(k, len(pos)), len(neg)), random_state=common.SEED)])
            context = sub.context.iloc[0]
            chunks = chunks_of(context)
            if mode.startswith("M5"):
                ctx = context[:FULL_CONTEXT_CHARS]
            else:
                vecs = embed([ch["text"] for ch in chunks])
                keep = sorted({int(i) for q in qs.question for i in np.argsort(-(vecs @ embed([q])[0]))[:4]})
                ctx = "\n\n".join(f"[passage {i}]\n{chunks[i]['text']}" for i in keep)
            user = "Contract:\n" + ctx + "\n\nQuestions:\n" + "\n".join(
                f"{q.id}: {category(q.question)}" for q in qs.itertuples())
            try:
                raw = llm.complete_json(SYSTEM, user)
            except Exception as e:
                failed += 1
                print(f"{mode} / {c[:40]} : échec ({str(e)[:80]})")
                continue
            m = llm.last
            live += not m.get("cached")
            cached += bool(m.get("cached"))
            lat += [m["latency"]] if m.get("latency") else []
            ptok += m.get("prompt_tokens") or 0
            ctok += m.get("completion_tokens") or 0
            got = {a.get("id"): a.get("quote") for a in raw.get("answers") or [] if isinstance(a, dict)}
            for q in qs.itertuples():
                pred = got.get(q.id)
                pred = pred if isinstance(pred, str) and pred.strip() else None
                gold = list(q.answers)
                _, _, where = locate(pred, chunks) if pred else (None, None, None)
                rows.append({"contract": c, "id": q.id, "category": category(q.question), "answerable": bool(gold),
                             "pred": pred, "verified": where, "f1": max((token_f1(pred, g) for g in gold), default=0.0) if pred else 0.0})
        r = pd.DataFrame(rows)
        if r.empty:
            results[mode] = {"failed_calls": failed}
            continue
        ans, una = r[r.answerable], r[~r.answerable]
        withpred = r[r.pred.notna()]
        results[mode] = {
            "n_questions": int(len(r)), "n_answerable": int(len(ans)), "n_unanswerable": int(len(una)),
            "answer_found_rate": float((ans.f1 >= 0.5).mean()) if len(ans) else None,
            "mean_token_f1_answerable": float(ans.f1.mean()) if len(ans) else None,
            "correct_abstention_rate": float(una.pred.isna().mean()) if len(una) else None,
            "hallucinated_quote_rate": float((withpred.verified == "introuvable").mean()) if len(withpred) else None,
            "aligned_quote_rate": float((withpred.verified == "aligne").mean()) if len(withpred) else None,
            "calls_live": live, "calls_cached": cached, "failed_calls": failed,
            "latency_s_per_call_mean": float(np.mean(lat)) if lat else None,
            "prompt_tokens": ptok, "completion_tokens": ctok, "rows": r.to_dict("records"),
        }
        print(mode, {k: v for k, v in results[mode].items() if k != "rows"})
    return results


def main(n_contracts: int, n_questions: int) -> None:
    df = pd.read_parquet(ROOT / "data" / "eval" / "cuad_test.parquet")
    df["answers"] = df.answers.map(list)
    out = {"task": "cuad", "n_contracts_test": int(df.contract.nunique()),
           "retrieval": retrieval_eval(df), "extraction": extraction_eval(df, n_contracts, n_questions),
           "sample": {"contracts": n_contracts, "questions_per_contract": n_questions}}
    print(out["retrieval"])
    print("écrit :", common.save("cuad", out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", type=int, default=8)
    ap.add_argument("--questions", type=int, default=4)
    a = ap.parse_args()
    main(a.contracts, a.questions)
