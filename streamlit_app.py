
import streamlit as st

from src.retriever import search_chunks
from src.rag_chain import generate_answer


# ==========================================
# CONFIGURATION DE L'APPLICATION
# ==========================================

st.set_page_config(
    page_title="AI & ML Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI & ML Knowledge Assistant")

st.write(
    "Assistant intelligent permettant de poser des questions "
    "sur des documents relatifs à l'Intelligence Artificielle "
    "et au Machine Learning."
)

st.divider()


# ==========================================
# INITIALISATION DE L'HISTORIQUE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# BARRE LATERALE
# ==========================================

with st.sidebar:
    st.header("⚙️ Informations")

    st.write("**Modèle d'embedding :**")
    st.write("nomic-embed-text")

    st.write("**Modèle de génération :**")
    st.write("llama3.1:8b")

    st.write("**Base vectorielle :**")
    st.write("ChromaDB")

    st.write("**Top-k :** 3")

    st.divider()

    if st.button("Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()


# ==========================================
# AFFICHAGE DE L'HISTORIQUE
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Afficher les sources de la réponse
        if message["role"] == "assistant":

            if message.get("sources"):
                st.markdown("**📚 Sources des passages récupérés :**")

                for source in message["sources"]:
                    st.write(
                        f"- {source['document']} "
                        f"| Page {source['page']}"
                    )

            # Afficher les chunks récupérés
            if message.get("chunks"):

                with st.expander("🔍 Voir les passages récupérés (Top-3)"):

                    for index, chunk in enumerate(
                        message["chunks"], start=1
                    ):
                        metadata = chunk["metadata"]

                        st.markdown(f"**Chunk {index}**")
                        st.write(
                            f"Source : {metadata['source']}"
                        )
                        st.write(
                            f"Page : {metadata['page']}"
                        )
                        st.write(
                            f"Distance : {chunk['distance']:.4f}"
                        )
                        st.write(chunk["content"])
                        st.divider()


# ==========================================
# SAISIE DE LA QUESTION
# ==========================================

question = st.chat_input(
    "Posez votre question sur l'IA ou le Machine Learning..."
)


# ==========================================
# PIPELINE RAG
# ==========================================

if question:

    # Afficher la question
    with st.chat_message("user"):
        st.markdown(question)

    # Ajouter la question à l'historique
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    try:

        with st.spinner(
            "Recherche des informations et génération de la réponse..."
        ):

            # Étape 1 : Retrieval
            retrieved_chunks = search_chunks(
                question,
                top_k=3
            )

            # Étape 2 : Génération de la réponse
            answer, sources = generate_answer(
                question,
                retrieved_chunks
            )

        # Ajouter la réponse à l'historique
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "chunks": retrieved_chunks
        })

        # Afficher la réponse immédiatement
        st.rerun()

    except Exception as error:

        error_message = (
            "Une erreur est survenue pendant le traitement "
            "de votre question."
        )

        st.error(error_message)
        st.exception(error)
