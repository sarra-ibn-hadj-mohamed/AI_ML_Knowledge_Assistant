"""Garde-fous légers ; pas une protection exhaustive contre les injections."""
import re
from agentic.config import MAX_QUESTION_LENGTH

REFUSAL = ("Je ne dispose pas de sources suffisantes pour répondre "
           "de manière fiable à cette question.")
OUT_OF_SCOPE = "Cette question est hors du périmètre Intelligence Artificielle et Machine Learning."


def validate_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("La question est vide.")
    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError(f"Question limitée à {MAX_QUESTION_LENGTH} caractères.")
    return question.strip()


def clearly_out_of_scope(question):
    """Refus déterministe des demandes géographiques sans rapport IA/ML.

    Le routeur LLM conserve la responsabilité des autres cas ambigus.
    L'historique ne transforme jamais une question autonome en question IA.
    """
    return bool(re.fullmatch(
        r"(?:please,?\s+)?(?:(?:what is|what's|tell me|name)\s+"
        r"(?:the\s+)?|(?:which city is)\s+(?:the\s+)?|"
        r"(?:quelle est|donne(?:[- ]moi)?)\s+la\s+)?"
        r"capit(?:al|ale)\s+(?:of|de|du|des|d['’])\s*[^?!.]+[?!.]*",
        question.strip(), re.I)) and not bool(re.search(
            r"\b(?:AI|IA|machine learning|artificial intelligence|"
            r"intelligence artificielle)\b", question, re.I))



def check_tool_request(name, query, allowed, traces):
    if name not in allowed:
        raise ValueError("Outil non autorisé dans ce mode.")
    query = validate_question(query)
    if any(t["tool"] == name and t["query"].casefold() == query.casefold()
           for t in traces):
        raise ValueError("Requête identique déjà exécutée : reformuler.")
    return query


def valid_citations(answer, evidence):
    """Au moins une citation, et aucun identifiant inventé."""
    ids = set(re.findall(r"\[([A-Za-z]+\d+)\]", answer))
    allowed = {item["id"] for item in evidence}
    return bool(ids) and ids <= allowed


def cited_sources(answer, evidence):
    ids = set(re.findall(r"\[([A-Za-z]+\d+)\]", answer))
    return [item for item in evidence if item["id"] in ids]
