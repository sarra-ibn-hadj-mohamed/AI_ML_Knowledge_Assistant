"""Retriever ChromaDB d'origine, avec ciblage optionnel d'un PDF nommé."""
from pathlib import Path
from functools import lru_cache
import re

import chromadb
import ollama
from src.embeddings import EMBEDDING_MODEL

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_DIR / "chroma_db"
TOP_K = 3


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(name="ai_ml_documents")


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("_", " ")))


def named_sources(question):
    """Reconnaît un nom de fichier ou son titre naturel (pas les réponses)."""
    normalized = f" {normalize(question)} "
    return [p.name for p in sorted((PROJECT_DIR / "documents").glob("*.pdf"))
            if f" {normalize(p.stem)} " in normalized]


def search_chunks(question, top_k=TOP_K):
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []
    source_names = named_sources(question)
    kwargs = {}
    if source_names:
        kwargs["where"] = ({"source": source_names[0]} if len(source_names) == 1
                           else {"source": {"$in": source_names}})
    # Même modèle d'embedding, collection et top-k final que le RAG classique.
    response = ollama.embed(model=EMBEDDING_MODEL, input=question)
    # Pour un PDF explicite, récupérer quelques candidats de ce document,
    # puis privilégier les termes précis de la question.
    n = min(count, max(top_k, 10)) if source_names else min(count, top_k)
    results = collection.query(query_embeddings=[response.embeddings[0]],
                               n_results=n,
                               include=["documents", "metadatas", "distances"], **kwargs)
    chunks = [{"content": content, "metadata": meta, "distance": distance}
              for content, meta, distance in zip(results["documents"][0],
                  results["metadatas"][0], results["distances"][0])]
    if source_names:
        # Écarter les mots génériques et ceux du titre pour favoriser le sujet.
        stop = set("what are the of in is to a an and for from about how which two mentioned course according document pdf can does do les le la de des du et dans est quels quelles selon sur pour".split())
        title_words = set(" ".join(normalize(Path(s).stem) for s in source_names).split())
        terms = set(normalize(question).split()) - stop - title_words
        def score(chunk):
            words = set(normalize(chunk["content"]).split())
            overlap = len(terms & words) / max(len(terms), 1)
            return (1.0 - float(chunk["distance"])) + 0.35 * overlap
        chunks.sort(key=score, reverse=True)
    return chunks[:top_k]


def display_retrieved_chunks(chunks):
    print("\n========== RÉSULTATS RETRIEVAL ==========")
    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}")
        print("Source :", chunk["metadata"]["source"])
        print("Page :", chunk["metadata"]["page"])
        print("Distance :", round(chunk["distance"], 4))
        print("Contenu :", chunk["content"])
