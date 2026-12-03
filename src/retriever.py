
from pathlib import Path
import chromadb
import ollama

from src.embeddings import EMBEDDING_MODEL

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_DIR / "chroma_db"

TOP_K = 3


def search_chunks(question, top_k=TOP_K):
    """
    Recherche les chunks les plus pertinents
    par rapport à la question de l'utilisateur.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_collection(
        name="ai_ml_documents"
    )

    # Transformer la question en vecteur
    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=question
    )

    question_embedding = response.embeddings[0]

    # Rechercher les chunks les plus proches
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):
        retrieved_chunks.append({
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return retrieved_chunks


def display_retrieved_chunks(chunks):
    """
    Affiche les chunks retrouvés avec leurs sources
    et leurs distances.
    """

    print("\n========== RÉSULTATS RETRIEVAL ==========")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}")
        print("Source :", chunk["metadata"]["source"])
        print("Page :", chunk["metadata"]["page"])
        print("Distance :", round(chunk["distance"], 4))
        print("Contenu :")
        print(chunk["content"])

    print("\n========================================")
