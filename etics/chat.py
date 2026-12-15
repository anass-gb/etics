"""Chatbot RAG : réponse fondée uniquement sur les passages retrouvés, avec citations [S<n>] vérifiées."""
import re

from . import index

SYSTEM = (
    "Tu réponds en français à des questions sur des documents d'organisations, UNIQUEMENT à partir des sources fournies "
    "[S1], [S2]... Cite chaque affirmation avec [S<n>]. Si les sources ne permettent pas de répondre, dis-le "
    "explicitement (« Information non trouvée dans les documents »). N'invente rien."
)


def answer(question: str, conn, llm, embed, document_ids: list[int] | None = None, k: int = 6) -> dict:
    hits = index.search(conn, question, embed, k=k, document_ids=document_ids)
    if not hits:
        return {"answer": "Aucun document indexé.", "sources": [], "unsourced": True}
    ctx = "\n\n".join(f"[S{i}] ({h['file_name']}, p.{h['page']})\n{h['text']}" for i, h in enumerate(hits, 1))
    text = llm.complete(SYSTEM, f"Sources :\n{ctx}\n\nQuestion : {question}")
    cited = sorted({int(n) for n in re.findall(r"\[S(\d+)\]", text) if 1 <= int(n) <= len(hits)})
    return {"answer": text, "sources": [{"n": n, **hits[n - 1]} for n in cited], "unsourced": not cited}
