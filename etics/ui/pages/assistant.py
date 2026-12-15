"""Assistant RAG : conversations persistées, sources avec pages, suggestions de questions."""
import html
import json

import streamlit as st

from etics import chat
from etics.ui import core

SUGGESTIONS = [
    "Quelles clauses limitent la responsabilité de l'organisation ?",
    "Comment le contrat peut-il être résilié ?",
    "Quelles données personnelles sont collectées ou partagées ?",
    "Quelles émissions de gaz à effet de serre sont déclarées ?",
]


def page() -> None:
    conn, llm, embed = core.resources()
    core.header("Assistant RAG", "Questions en langage naturel, réponses fondées uniquement sur vos documents")
    docs = core.documents(conn)
    if docs.empty:
        st.info("Aucun document indexé : analysez des documents avant d'interroger l'assistant.")
        return
    convs = core.q(conn, "SELECT id, title, created_at FROM conversation ORDER BY id DESC")
    side, main = st.columns([1, 3])
    with side:
        if st.button("Nouvelle conversation", icon=":material/add:", width="stretch", type="primary"):
            st.session_state.conv = None
        st.caption("Historique")
        for _, c in convs.head(15).iterrows():
            active = st.session_state.get("conv") == c.id
            if st.button(c.title, key=f"conv{c.id}", width="stretch", type="secondary",
                         icon=":material/chat_bubble:" if active else ":material/chat_bubble_outline:"):
                st.session_state.conv = int(c.id)
                st.rerun()
        scope = st.multiselect("Limiter aux documents", docs.id.tolist(), format_func=core.doc_label(docs),
                               placeholder="Tous les documents")
    with main:
        cid = st.session_state.get("conv")
        msgs = core.q(conn, "SELECT role, content, sources FROM message WHERE conversation_id=? ORDER BY id", (cid,)) \
            if cid else None
        prompt = None
        if msgs is None or msgs.empty:
            st.markdown("<div class='e-muted'>Suggestions</div>", unsafe_allow_html=True)
            cols = st.columns(2)
            for i, s in enumerate(SUGGESTIONS):
                if cols[i % 2].button(s, key=f"sug{i}", width="stretch"):
                    prompt = s
        else:
            for _, m in msgs.iterrows():
                with st.chat_message(m.role, avatar=":material/person:" if m.role == "user" else ":material/auto_awesome:"):
                    st.markdown(m.content)
                    sources(json.loads(m.sources or "[]"))
        typed = st.chat_input("Posez une question sur vos documents…", disabled=not llm.available)
        prompt = typed or prompt
        if prompt:
            if not cid:
                cid = chat.new_conversation(conn, prompt)
                st.session_state.conv = cid
            chat.add_message(conn, cid, "user", prompt)
            with st.spinner("Recherche des passages et rédaction de la réponse…"):
                try:
                    res = chat.answer(prompt, conn, llm, embed, [int(i) for i in scope] or None)
                    body = res["answer"] + ("\n\n_Réponse sans source citée : ne pas la considérer comme fiable._"
                                            if res["unsourced"] else "")
                    chat.add_message(conn, cid, "assistant", body, res["sources"])
                except Exception as e:
                    chat.add_message(conn, cid, "assistant", f"Erreur du moteur : {e}")
            st.rerun()


def sources(items: list[dict]) -> None:
    if not items:
        return
    with st.expander(f"Sources ({len(items)})"):
        for s in items:
            st.markdown(f"{core.badge(f'S{s['n']}', 'violet')} <b>{html.escape(s['file_name'])}</b> "
                        f"<span class='e-muted'>· page {s['page']}</span>"
                        f"<div class='e-quote'>{html.escape(s['text'][:400])}…</div>", unsafe_allow_html=True)
