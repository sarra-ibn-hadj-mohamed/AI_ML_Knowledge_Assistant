"""Recherche Web avec DDGS : extraits et URL, sans téléchargement de pages."""
import json
from datetime import datetime, timezone
from urllib.parse import urlsplit
from ddgs import DDGS
from langchain_core.tools import tool
from agentic.config import MAX_WEB_RESULTS, WEB_TIMEOUT


@tool
def web_search(question: str) -> str:
    """Recherche des informations externes ou récentes sur l'IA et le ML.
    Retourne les titres, extraits et URL des résultats Web."""
    try:
        if not question.strip():
            raise ValueError("La question est vide.")
        # La requête est envoyée à un moteur externe ; pas de données privées.
        raw = DDGS(timeout=WEB_TIMEOUT).text(
            question, max_results=MAX_WEB_RESULTS, safesearch="moderate"
        )
        results = []
        seen = set()
        for item in raw or []:
            url = str(item.get("href") or item.get("url") or "")
            title = str(item.get("title") or "")
            snippet = str(item.get("body") or "")
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                continue
            if url in seen or not snippet.strip():
                continue
            seen.add(url)
            results.append({"title": title, "snippet": snippet[:1500], "url": url})
            if len(results) >= MAX_WEB_RESULTS:
                break
        data = {"status": "success" if results else "no_results",
                "tool": "web_search", "question": question,
                "searched_at": datetime.now(timezone.utc).isoformat(),
                "count": len(results), "results": results}
    except Exception as error:
        data = {"status": "error", "tool": "web_search", "message": str(error)}
    return json.dumps(data, ensure_ascii=False, indent=2)
