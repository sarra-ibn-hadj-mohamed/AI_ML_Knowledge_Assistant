"""Adaptateur LangChain du retriever documentaire original."""
import json
from langchain_core.tools import tool
from src.retriever import search_chunks, TOP_K


@tool
def document_search(question: str) -> str:
    """Recherche des définitions et explications IA/ML dans les PDF locaux.
    Retourne les passages, documents, pages, identifiants et distances."""
    try:
        if not question.strip():
            raise ValueError("La question est vide.")
        chunks = search_chunks(question, top_k=TOP_K)
        results = []
        for chunk in chunks:
            meta = chunk["metadata"]
            results.append({
                "content": chunk["content"], "source": meta["source"],
                "page": meta["page"], "chunk_id": meta["chunk_id"],
                "distance": round(float(chunk["distance"]), 4)
            })
        data = {"status": "success" if results else "no_results",
                "tool": "document_search", "question": question,
                "count": len(results), "results": results}
    except Exception as error:
        data = {"status": "error", "tool": "document_search",
                "message": str(error)}
    return json.dumps(data, ensure_ascii=False, indent=2)
