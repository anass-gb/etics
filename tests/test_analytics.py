import numpy as np
import pytest

from etics import analytics, db


def test_cluster_finds_separated_groups_and_projects_2d():
    rng = np.random.default_rng(0)
    centers = np.eye(3, 16) * 5
    x = np.vstack([c + rng.normal(0, .1, (5, 16)) for c in centers])
    res = analytics.cluster(x / np.linalg.norm(x, axis=1, keepdims=True))
    assert res["k"] == 3 and res["silhouette"] > .8
    assert len(res["coords"]) == 15 and len(res["coords"][0]) == 2
    assert len(set(res["labels"][:5])) == 1 and res["labels"][0] != res["labels"][5]
    with pytest.raises(ValueError):
        analytics.cluster(x[:2])


def test_doc_vectors_and_graph_from_database():
    conn = db.connect(":memory:")
    org = db.insert(conn, "organization", {"company_name": "ACME"})
    d1 = db.insert(conn, "document", {"file_name": "a.pdf", "sha256": "1", "organization_id": org})
    d2 = db.insert(conn, "document", {"file_name": "b.pdf", "sha256": "2"})
    for did, v in [(d1, [1, 0]), (d1, [0, 1]), (d2, [1, 0])]:
        conn.execute("INSERT INTO chunk(document_id, seq, page, text, embedding) VALUES(?,?,?,?,?)",
                     (did, 0, 1, "t", np.array(v, dtype=np.float32).tobytes()))
    for axis, cat in [("abus_juridique", "arbitrage"), ("abus_juridique", "arbitrage"), ("complexite", "lisibilite")]:
        db.insert(conn, "finding", {"document_id": d1, "axis": axis, "category": cat, "score": .9, "page": 1, "quote": "q"})
    ids, vecs = analytics.doc_vectors(conn)
    assert ids == [d1, d2] and np.allclose(np.linalg.norm(vecs, axis=1), 1)
    nodes, edges = analytics.graph(conn)
    kinds = sorted(n["kind"] for n in nodes)
    assert kinds == ["categorie", "document", "document", "organisation"]  # complexité exclue
    assert {"source": f"d{d1}", "target": "carbitrage", "weight": 2} in edges
