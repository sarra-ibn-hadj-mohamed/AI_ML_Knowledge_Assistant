
from pathlib import Path
import chromadb

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_DIR / "chroma_db"


def index_chunks(chunks, embeddings):
    """
    Enregistre les chunks et leurs embeddings dans ChromaDB.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name="ai_ml_documents",
        metadata={"hnsw:space": "cosine"}
    )

    ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    documents = [
        chunk["content"]
        for chunk in chunks
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in chunks
    ]

    # Ajouter ou mettre à jour les données
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

    print("\n========== INDEXATION ==========")
    print("Vector store : ChromaDB")
    print("Collection :", collection.name)
    print("Nombre de vecteurs indexés :", collection.count())
    print("Type de recherche : Similarité cosinus")
    print("================================")

    return collection
