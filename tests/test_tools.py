
import json
from unittest.mock import patch

from agentic.document_tool import document_search
from src.retriever import search_chunks, TOP_K

import sqlite3

from agentic.sql_tool import (
    sql_search,
    execute_sql
)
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


def test_sql_tool():

    # TEST 1 : Vérification de l'outil LangChain
    print("\n===== SQL TEST 1 : LANGCHAIN TOOL =====")

    assert sql_search.name == "sql_search"
    assert sql_search.description

    print("SQL TEST 1 : OK")

    # TEST 2 : Génération dynamique et COUNT
    print("\n===== SQL TEST 2 : COUNT =====")

    data = json.loads(sql_search.invoke({
        "question": "How many algorithms are stored in the database?"
    }))

    print("SQL :", data.get("sql"))
    print("Résultat :", data.get("results"))

    assert data["status"] == "success", data
    assert data["results"]["rows"] == [[12]]

    print("SQL TEST 2 : OK")

    # TEST 3 : Filtrage et jointure
    print("\n===== SQL TEST 3 : WHERE + JOIN =====")

    data = json.loads(sql_search.invoke({
        "question": (
            "Return only the names of algorithms "
            "in the Unsupervised Learning category."
        )
    }))

    print("SQL :", data.get("sql"))
    print("Résultat :", data.get("results"))

    assert data["status"] == "success", data

    names = {
        row[0] for row in data["results"]["rows"]
    }

    assert names == {"K-Means", "DBSCAN", "PCA"}

    print("SQL TEST 3 : OK")

    # TEST 4 : Agrégation GROUP BY
    print("\n===== SQL TEST 4 : GROUP BY =====")

    data = json.loads(sql_search.invoke({
        "question": (
            "Return the category name and the "
            "number of algorithms in each category."
        )
    }))

    print("SQL :", data.get("sql"))
    print("Résultat :", data.get("results"))

    assert data["status"] == "success", data

    assert dict(data["results"]["rows"]) == {
        "Supervised Learning": 6,
        "Unsupervised Learning": 3,
        "Deep Learning": 2,
        "Reinforcement Learning": 1
    }

    print("SQL TEST 4 : OK")

    # TEST 5 : Jointure des trois tables
    print("\n===== SQL TEST 5 : MULTI-JOIN =====")

    data = json.loads(sql_search.invoke({
        "question": (
            "Return the algorithm name, category name "
            "and use case for applications in Healthcare."
        )
    }))

    print("SQL :", data.get("sql"))
    print("Résultat :", data.get("results"))

    assert data["status"] == "success", data

    expected = {
        (
            "Logistic Regression",
            "Supervised Learning",
            "Disease classification"
        ),
        (
            "Decision Tree",
            "Supervised Learning",
            "Medical decision support"
        ),
        (
            "SVM",
            "Supervised Learning",
            "Tumor classification"
        ),
        (
            "CNN",
            "Deep Learning",
            "Medical image analysis"
        )
    }

    actual = {
        tuple(row) for row in data["results"]["rows"]
    }

    assert actual == expected

    print("SQL TEST 5 : OK")

    # TEST 6 : Recherche sans résultat
    print("\n===== SQL TEST 6 : NO RESULTS =====")

    with patch(
        "agentic.sql_tool.generate_sql",
        return_value=(
            "SELECT name FROM algorithms "
            "WHERE name = 'UnknownAlgorithm';"
        )
    ):
        data = json.loads(sql_search.invoke({
            "question": "Find UnknownAlgorithm."
        }))

    assert data["status"] == "no_results"
    assert data["results"]["count"] == 0

    print("SQL TEST 6 : OK")

    # TEST 7 : Sécurité SQL
    print("\n===== SQL TEST 7 : SECURITY =====")

    dangerous_queries = [
        "DELETE FROM algorithms;",
        "DROP TABLE categories;",
        "UPDATE algorithms SET name = 'Test';",
        "INSERT INTO categories VALUES (5, 'Test', 'Test');",
        "SELECT * FROM algorithms; DELETE FROM algorithms;",
        "SELECT * FROM sqlite_master;",
        "SELECT load_extension('unknown');"
    ]

    for sql in dangerous_queries:

        try:
            execute_sql(sql)

        except (ValueError, sqlite3.Error):
            print("Requête bloquée :", sql)

        else:
            raise AssertionError(
                f"Requête non bloquée : {sql}"
            )

    print("SQL TEST 7 : OK")

    # TEST 8 : Question vide
    print("\n===== SQL TEST 8 : EMPTY QUESTION =====")

    data = json.loads(sql_search.invoke({
        "question": ""
    }))

    assert data["status"] == "error"

    print("SQL TEST 8 : OK")

    # TEST 9 : Gestion des erreurs Ollama
    print("\n===== SQL TEST 9 : ERROR HANDLING =====")

    with patch(
        "agentic.sql_tool.generate_sql",
        side_effect=RuntimeError(
            "Erreur Ollama simulée"
        )
    ):
        data = json.loads(sql_search.invoke({
            "question": "List all algorithms."
        }))

    assert data["status"] == "error"
    assert "simulée" in data["message"]

    print("SQL TEST 9 : OK")

    # TEST 10 : Intégrité des données
    print("\n===== SQL TEST 10 : DATA INTEGRITY =====")

    expected_counts = {
        "categories": 4,
        "algorithms": 12,
        "applications": 24
    }

    for table, expected_count in expected_counts.items():

        result = execute_sql(
            f"SELECT COUNT(*) FROM {table}"
        )

        count = result["rows"][0][0]

        assert count == expected_count

        print(f"{table} : {count}")

    print("SQL TEST 10 : OK")

    print("\n====================================")
    print("Tous les tests SQL Tool sont validés !")
    print("====================================")


if __name__ == "__main__":
    test_document_tool()
    test_sql_tool()
