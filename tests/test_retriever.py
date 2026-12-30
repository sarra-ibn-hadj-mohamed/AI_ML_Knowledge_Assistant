"""Régression de ciblage de la référence, sans serveur d'embeddings."""
from unittest.mock import patch
from types import SimpleNamespace
from src.retriever import named_sources, search_chunks


def test_source_named():
    assert named_sources("What are the key concepts of AI in the Elements of AI course?") == ["elements_of_ai.pdf"]


def test_filter_and_rerank():
    result = {"documents": [["Course assessment and credits.", "Identify autonomy and adaptivity as key concepts of AI."]],
              "metadatas": [[{"source":"elements_of_ai.pdf", "page":2,"chunk_id":"2"},
                             {"source":"elements_of_ai.pdf", "page":1,"chunk_id":"1"}]],
              "distances": [[0.2,0.25]]}
    with patch("src.retriever.get_collection") as gc, patch("src.retriever.ollama.embed",
             return_value=SimpleNamespace(embeddings=[[0.1,0.2]])):
        collection = gc.return_value
        collection.count.return_value = 205
        collection.query.return_value = result
        chunks = search_chunks("What are the key concepts of AI in the Elements of AI course?")
    assert collection.query.call_args.kwargs["where"] == {"source":"elements_of_ai.pdf"}
    assert "autonomy" in chunks[0]["content"]


def test_original_index_copy(tmp_path):
    """Index réel ; vecteur de requête simulé par un vecteur existant."""
    import shutil
    import chromadb
    from src.retriever import CHROMA_DIR
    path = tmp_path / "chroma"
    shutil.copytree(CHROMA_DIR, path)
    collection = chromadb.PersistentClient(path=str(path)).get_collection("ai_ml_documents")
    assert collection.count() == 205
    stored = collection.get(where={"source": "elements_of_ai.pdf"},
                            include=["documents", "embeddings", "metadatas"])
    i = next(i for i, text in enumerate(stored["documents"])
             if "Identify autonomy and adaptivity" in text)
    vector = list(stored["embeddings"][i])
    with patch("src.retriever.get_collection", return_value=collection), \
         patch("src.retriever.ollama.embed", return_value=SimpleNamespace(embeddings=[vector])):
        chunks = search_chunks("What are the key concepts of artificial intelligence mentioned in the Elements of AI course?")
    assert len(chunks) == 3
    assert all(c["metadata"]["source"] == "elements_of_ai.pdf" for c in chunks)
    assert any("Identify autonomy and adaptivity" in c["content"] for c in chunks)
