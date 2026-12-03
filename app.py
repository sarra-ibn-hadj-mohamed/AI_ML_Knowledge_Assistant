
from src.loader import (
    load_documents,
    display_documents,
    verify_extracted_text
)

from src.chunker import create_chunks, display_chunks
from src.embeddings import generate_embeddings
from src.vector_store import index_chunks

from src.retriever import search_chunks, display_retrieved_chunks
from src.rag_chain import generate_answer


def main():
    # Étape 1 : Chargement
    documents = load_documents()
    display_documents(documents)

    # Étape 2 : Extraction et vérification
    verify_extracted_text(documents)

    # Étape 3 : Chunking et métadonnées
    chunks = create_chunks(documents)
    display_chunks(chunks, number=2)

    # Étape 4 : Embeddings
    embeddings, dimension = generate_embeddings(chunks)

    # Étape 5 : Indexation
    collection = index_chunks(chunks, embeddings)

        # Étape 6 : Retrieval
    question = input("\nPosez votre question : ")

    retrieved_chunks = search_chunks(question, top_k=3)
    display_retrieved_chunks(retrieved_chunks)

    # Étape 7 : Context Augmentation
    print("\n========== CONTEXTE CONSTRUIT ==========")

    from src.rag_chain import build_context
    context = build_context(retrieved_chunks)
    print(context)

    # Étape 8 : Answer Generation
    answer, sources = generate_answer(question, retrieved_chunks)

    print("\n========== RÉPONSE FINALE ==========")
    print(answer)

    print("\nSources des passages récupérés :")
    for source in sources:
        print(f"- {source['document']} | Page {source['page']}")

    print("===================================")


if __name__ == "__main__":
    main()
