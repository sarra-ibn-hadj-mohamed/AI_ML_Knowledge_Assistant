"""Interface unique : RAG classique et deux modes Agentic RAG."""
import streamlit as st
from agentic.agent import run_agent, DOC_MODE, MULTI_MODE
from agentic.classic import run_classic
from agentic.config import MODEL_NAME, NUM_CTX, MAX_TOOL_CALLS

st.set_page_config(page_title="AI & ML Knowledge Assistant", page_icon="🤖", layout="wide")
st.title("AI & ML Knowledge Assistant")
st.caption("RAG classique · Agentic RAG multi-sources")

MODES = {"RAG classique (PDF)": "classic",
         "Agentic RAG (PDF seulement)": DOC_MODE,
         "Agentic RAG (PDF + SQL + Web)": MULTI_MODE}
if "conversations" not in st.session_state:
    st.session_state.conversations = {mode: [] for mode in MODES.values()}

with st.sidebar:
    label = st.radio("Mode de recherche", list(MODES),
                     index=2)
    mode = MODES[label]
    st.write("**LLM :**", MODEL_NAME)
    st.write("**Contexte :**", NUM_CTX)
    st.write("**Limite recherches :**", MAX_TOOL_CALLS)
    st.write("**Embeddings :** nomic-embed-text")
    st.write("**Vector Store :** ChromaDB · Top-k = 3")
    if mode == MULTI_MODE:
        st.info("Le Web envoie des requêtes à un service externe. Ne saisissez pas de données sensibles.")
    if st.button("Effacer cette conversation"):
        st.session_state.conversations[mode] = []
        st.rerun()

messages = st.session_state.conversations[mode]


def render(result):
    st.markdown(result["answer"])
    status = result["status"]
    if status != "success":
        st.warning(f"Statut : {status}")
    if result["sources"]:
        title = "Sources des passages récupérés" if mode == "classic" else "Sources citées"
        st.markdown(f"**{title}**")
        for source in result["sources"]:
            ref = f"[{source['id']}] " if "id" in source else ""
            if source["kind"] == "document":
                st.write(f"{ref}{source['source']} — page {source['page']}")
            elif source["kind"] == "sql":
                st.write(f"{ref}{source['source']}")
                st.code(source["sql"], language="sql")
            else:
                st.write(f"{ref}{source.get('title', '')}")
                st.write(source["source"])
    m = result["metrics"]
    cols = st.columns(4)
    cols[0].metric("Temps (s)", m["duration_s"])
    cols[1].metric("Appels LLM", m["llm_calls"])
    cols[2].metric("Tokens", m["total_tokens"] if m["usage_complete"] else "N/D")
    cols[3].metric("Appels outils", m["tool_calls"])
    st.caption(f"Temps de génération LLM : {m.get('llm_duration_s', 0):.2f} s")
    with st.expander("Traçabilité : actions, observations et mesures"):
        for trace in result.get("traces", []):
            st.markdown(f"**{trace['tool']} — {trace['status']}**")
            st.write(trace["query"])
            st.json(trace["observation"])
        st.json(result.get("events", []))
        if result.get("chunks"):
            st.json(result["chunks"])
        st.json(m)


for message in messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render(message["result"])

question = st.chat_input("Posez votre question sur l'IA et le Machine Learning…")
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in messages]
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Recherche et vérification en cours…"):
            result = (run_classic(question) if mode == "classic"
                      else run_agent(question, mode=mode, history=history))
        render(result)
    messages.append({"role": "assistant", "content": result["answer"], "result": result})
