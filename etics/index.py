"""Découpage en passages (chunks) et recherche sémantique multilingue. Stockage dans SQLite."""
import sqlite3

import numpy as np

from .ingest import Document

CHUNK_CHARS = 1200
OVERLAP = 200


def chunk(doc: Document) -> list[tuple[int, str]]:
    """Chaque page est entièrement couverte : (page, texte) avec chevauchement, sans perte de fin de page."""
    out = []
    for p in doc.pages:
        text = p.text.strip()
        start = 0
        while start < len(text):
            end = min(len(text), start + CHUNK_CHARS)
            if end < len(text):
                cut = text.rfind(" ", start + CHUNK_CHARS // 2, end)
                end = cut if cut > 0 else end
            out.append((p.number, text[start:end]))
            if end >= len(text):
                break
            start = max(end - OVERLAP, start + 1)
    return out


class Embedder:
    def __init__(self, model: str, cache_dir: str = "data/models"):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model, cache_dir=cache_dir)

    def __call__(self, texts: list[str]) -> np.ndarray:
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def store(conn: sqlite3.Connection, document_id: int, chunks: list[tuple[int, str]], embed) -> None:
    vecs = embed([t for _, t in chunks]) if chunks else []
    with conn:
        conn.execute("DELETE FROM chunk WHERE document_id=?", (document_id,))
        conn.executemany(
            "INSERT INTO chunk(document_id, seq, page, text, embedding) VALUES(?,?,?,?,?)",
            [(document_id, i, p, t, v.tobytes()) for i, ((p, t), v) in enumerate(zip(chunks, vecs))],
        )


def search(conn: sqlite3.Connection, query: str, embed, k: int = 6, document_ids: list[int] | None = None) -> list[dict]:
    # shortcut: recherche exhaustive en mémoire, suffisante jusqu'à ~50k passages ; au-delà passer à Qdrant.
    sql = "SELECT c.id, c.document_id, d.file_name, c.page, c.text, c.embedding FROM chunk c JOIN document d ON d.id=c.document_id"
    params: list = []
    if document_ids:
        sql += f" WHERE c.document_id IN ({','.join('?' * len(document_ids))})"
        params = list(document_ids)
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return []
    mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    scores = mat @ embed([query])[0]
    top = np.argsort(-scores)[:k]
    return [{**{k2: rows[i][k2] for k2 in ("id", "document_id", "file_name", "page", "text")}, "score": float(scores[i])} for i in top]
