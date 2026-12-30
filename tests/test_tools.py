
import json
from unittest.mock import patch

from agentic.document_tool import document_search
from src.retriever import search_chunks, TOP_K


# Question déjà utilisée dans le RAG classique
QUESTION = (
    "What are the key concepts of artificial "
    "intelligence mentioned in the Elements of AI course?"
)


def test_document_tool():

    # ==========================================
    # TEST 1 : Vérification de l'outil LangChain
    # ==========================================

    print("\n===== TEST 1 : LANGCHAIN TOOL =====")

    assert document_search.name == "document_search"
    assert document_search.description

    print("Nom :", document_search.name)
    print("Description :", document_search.description)

    print("TEST 1 : OK")

    # ==========================================
    # TEST 2 : Recherche documentaire réelle
    # ==========================================

    print("\n===== TEST 2 : DOCUMENT SEARCH =====")

    response = document_search.invoke({
        "question": QUESTION
    })

    data = json.loads(response)

    assert data["status"] == "success", data
    assert 0 < data["count"] <= TOP_K

    print("Question :", QUESTION)
    print("Nombre de chunks :", data["count"])

    for index, result in enumerate(
        data["results"], start=1
    ):

        print(f"\nChunk {index}")
        print("Source :", result["source"])
        print("Page :", result["page"])
        print("Distance :", result["distance"])
        print("Contenu :", result["content"])

    print("\nTEST 2 : OK")

    # ==========================================
    # TEST 3 : Comparaison avec le RAG classique
    # ==========================================

    print("\n===== TEST 3 : REUSE RETRIEVER =====")

    classic_chunks = search_chunks(
        QUESTION,
        top_k=TOP_K
    )

    classic_ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in classic_chunks
    ]

    tool_ids = [
        result["chunk_id"]
        for result in data["results"]
    ]

    assert classic_ids == tool_ids

    print("Chunks du RAG classique :", classic_ids)
    print("Chunks du Document Tool :", tool_ids)

    print("Mêmes chunks récupérés.")
    print("TEST 3 : OK")

    # ==========================================
    # TEST 4 : Vérification des métadonnées
    # ==========================================

    print("\n===== TEST 4 : METADATA =====")

    for result in data["results"]:

        assert result["source"]
        assert result["page"] >= 1
        assert result["chunk_id"]
        assert result["content"]
        assert isinstance(result["distance"], float)

    print("Sources disponibles")
    print("Pages disponibles")
    print("Identifiants disponibles")
    print("Distances disponibles")

    print("TEST 4 : OK")

    # ==========================================
    # TEST 5 : Question vide
    # ==========================================

    print("\n===== TEST 5 : EMPTY QUESTION =====")

    response = document_search.invoke({
        "question": ""
    })

    empty_data = json.loads(response)

    assert empty_data["status"] == "error"

    print(empty_data["message"])

    print("TEST 5 : OK")

    # ==========================================
    # TEST 6 : Gestion des erreurs techniques
    # ==========================================

    print("\n===== TEST 6 : ERROR HANDLING =====")

    # Simuler une erreur du retriever
    with patch(
        "agentic.document_tool.search_chunks",
        side_effect=RuntimeError(
            "Erreur de connexion simulée"
        )
    ):

        response = document_search.invoke({
            "question": QUESTION
        })

        error_data = json.loads(response)

        assert error_data["status"] == "error"
        assert "simulée" in error_data["message"]

        print(error_data["message"])

    print("TEST 6 : OK")

    print("\n==============================")
    print("Tous les tests Document Tool sont validés !")
    print("==============================")


if __name__ == "__main__":
    test_document_tool()
