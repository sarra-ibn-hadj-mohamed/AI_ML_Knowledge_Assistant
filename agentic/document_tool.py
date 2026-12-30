
import json

from langchain_core.tools import tool
from src.retriever import search_chunks, TOP_K


@tool
def document_search(question: str) -> str:
    """
    Recherche des informations dans les documents locaux
    sur l'intelligence artificielle et le Machine Learning.

    Utiliser cet outil pour rechercher des définitions,
    des concepts, des explications théoriques et des
    informations présentes dans les documents PDF.

    Retourne les passages pertinents avec leurs sources,
    leurs pages et leurs distances de similarité.
    """

    # Vérifier que la question n'est pas vide
    if not question.strip():
        return json.dumps({
            "status": "error",
            "message": "La question est vide."
        }, ensure_ascii=False)

    try:

        # Réutiliser le retriever du RAG classique
        chunks = search_chunks(
            question,
            top_k=TOP_K
        )

        # Vérifier si des passages ont été récupérés
        if not chunks:
            return json.dumps({
                "status": "no_results",
                "message": "Aucun passage documentaire trouvé.",
                "results": []
            }, ensure_ascii=False)

        # Préparer les résultats pour l'agent
        results = []

        for chunk in chunks:

            metadata = chunk["metadata"]

            results.append({
                "content": chunk["content"],
                "source": metadata["source"],
                "page": metadata["page"],
                "chunk_id": metadata["chunk_id"],
                "distance": round(
                    float(chunk["distance"]), 4
                )
            })

        # Retourner les résultats au format JSON
        return json.dumps({
            "status": "success",
            "tool": "document_search",
            "question": question,
            "count": len(results),
            "results": results
        }, ensure_ascii=False, indent=2)

    except Exception as error:

        # Gérer les erreurs de récupération
        return json.dumps({
            "status": "error",
            "tool": "document_search",
            "message": str(error)
        }, ensure_ascii=False)
