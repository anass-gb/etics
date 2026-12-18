"""Exploration des documents : clustering K-Means des embeddings (k choisi par silhouette), projection PCA 2D,
graphe organisations – documents – catégories de constats."""
import sqlite3

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

SEED = 42


def doc_vectors(conn: sqlite3.Connection) -> tuple[list[int], np.ndarray]:
    """Un vecteur par document : moyenne normalisée des embeddings de ses passages (déjà stockés en base)."""
    rows = conn.execute("SELECT document_id, embedding FROM chunk ORDER BY document_id").fetchall()
    by_doc: dict[int, list[np.ndarray]] = {}
    for r in rows:
        by_doc.setdefault(r["document_id"], []).append(np.frombuffer(r["embedding"], dtype=np.float32))
    ids = sorted(by_doc)
    if not ids:
        return [], np.zeros((0, 0), dtype=np.float32)
    mat = np.stack([np.mean(by_doc[i], axis=0) for i in ids])
    return ids, mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)


def cluster(vectors: np.ndarray, k_max: int = 8) -> dict:
    """K-Means pour k = 2..min(k_max, n-1) ; k retenu = silhouette maximale (cosinus). Seed fixé."""
    n = len(vectors)
    if n < 3:
        raise ValueError("au moins 3 documents sont nécessaires pour un clustering")
    sweep = []
    for k in range(2, min(k_max, n - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(vectors)
        sweep.append({"k": k, "silhouette": float(silhouette_score(vectors, labels, metric="cosine")), "labels": labels})
    best = max(sweep, key=lambda s: s["silhouette"])
    pca = PCA(n_components=2, random_state=SEED).fit(vectors)
    return {"k": best["k"], "silhouette": best["silhouette"], "labels": best["labels"].tolist(),
            "sweep": [{"k": s["k"], "silhouette": s["silhouette"]} for s in sweep],
            "coords": pca.transform(vectors).tolist(), "explained_variance": pca.explained_variance_ratio_.tolist()}


def graph(conn: sqlite3.Connection) -> tuple[list[dict], list[dict]]:
    """Nœuds (organisation, document, catégorie) et arêtes pondérées ; les constats de complexité sont exclus."""
    docs = conn.execute("SELECT d.id, d.file_name, o.id AS oid, o.company_name FROM document d "
                        "LEFT JOIN organization o ON o.id=d.organization_id").fetchall()
    cats = conn.execute("SELECT document_id, category, count(*) AS n FROM finding WHERE axis!='complexite' "
                        "GROUP BY 1, 2").fetchall()
    nodes, edges = {}, []
    for d in docs:
        nodes[f"d{d['id']}"] = {"id": f"d{d['id']}", "kind": "document", "label": d["file_name"]}
        if d["oid"] is not None:
            nodes[f"o{d['oid']}"] = {"id": f"o{d['oid']}", "kind": "organisation", "label": d["company_name"] or f"Organisation {d['oid']}"}
            edges.append({"source": f"o{d['oid']}", "target": f"d{d['id']}", "weight": 1})
    for c in cats:
        nodes[f"c{c['category']}"] = {"id": f"c{c['category']}", "kind": "categorie", "label": c["category"]}
        edges.append({"source": f"d{c['document_id']}", "target": f"c{c['category']}", "weight": c["n"]})
    return list(nodes.values()), edges
