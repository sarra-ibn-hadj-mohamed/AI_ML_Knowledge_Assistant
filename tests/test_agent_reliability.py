"""Régressions des captures Streamlit : vraie SQLite, LLM simulé si nécessaire."""
import json
from unittest.mock import patch
from types import SimpleNamespace

import pytest

from agentic.agent import run_agent
from agentic.sql_tool import sql_search, exact_catalog_sql, execute_sql

HISTORY = [
    {"role": "user", "content": "List supervised algorithms in the catalog."},
    {"role": "assistant", "content": "There are six supervised algorithms."},
]

@pytest.mark.parametrize("question, table", [
    ("How many algorithms are stored in our SQL catalog?", "algorithms"),
    ("How many categories in our SQL database?", "categories"),
    ("How many applications in our SQL catalog?", "applications"),
    ("Combien d'algorithmes sont stockés dans notre base de données SQL ?", "algorithms"),
])
def test_total_without_old_category_filter(question, table):
    # Le test vérifie la vraie base, pas une constante renvoyée par le modèle.
    expected = execute_sql(f"SELECT COUNT(*) FROM {table}")["rows"][0][0]
    with patch("agentic.agent.ask_json", side_effect=AssertionError("LLM inutile")), \
         patch("agentic.sql_tool.call_llm", side_effect=AssertionError("LLM inutile")):
        result = run_agent(question, history=HISTORY)
    assert result["status"] == "success"
    assert result["answer"] == f"{expected} [S1]"
    assert result["metrics"]["llm_calls"] == 0
    assert result["metrics"]["tool_calls"] == 1
    assert "WHERE" not in result["sources"][0]["sql"]


@pytest.mark.parametrize("question", [
    "What is the capital of Japan?",
    "Capital of France?",
    "Quelle est la capitale de la Tunisie ?",
])
def test_geography_has_no_fake_pdf_citation(question):
    with patch("agentic.agent.ask_json", side_effect=AssertionError("LLM inutile")):
        result = run_agent(question, history=HISTORY)
    assert result["status"] == "refused"
    assert not result["sources"] and not result["traces"]
    assert result["metrics"]["llm_calls"] == 0


def test_filtered_queries_remain_dynamic():
    q = "How many algorithms are used in Healthcare?"
    assert exact_catalog_sql(q) is None
    with patch("agentic.sql_tool.call_llm",
               return_value="SELECT COUNT(DISTINCT algorithm_id) FROM applications WHERE domain = 'Healthcare'") as llm:
        result = json.loads(sql_search.invoke({"question": q}))
    assert result["status"] == "success"
    assert result["results"]["rows"] == [[4]]
    llm.assert_called_once()


QUESTION = ("Explain unsupervised learning according to our PDFs and list "
            "the unsupervised algorithms in our SQL database.")
DOC = {"status": "success", "results": [{
    "source": "introduction_to_ml.pdf", "page": 4, "chunk_id": "d1",
    "distance": 0.2, "content": "Unsupervised learning uses inputs without targets."
}]}


def test_two_sources_append_missing_sql_values():
    # Le plan LLM sélectionne les bonnes sources, mais modifie la clause SQL.
    # Le brouillon et le réviseur oublient tous deux les valeurs du SQL.
    plan = {"action": "search", "queries": [
        {"tool": "document_search", "query": "unsupervised learning"},
        {"tool": "sql_search", "query": "list supervised algorithms"},
    ]}
    from agentic.agent import TOOLS
    local_tools = {**TOOLS, "document_search": SimpleNamespace(invoke=lambda _: json.dumps(DOC))}
    with patch("agentic.agent.TOOLS", local_tools), \
         patch("agentic.agent.ask_json", side_effect=[
             plan,
             {"answer": "Unsupervised learning uses inputs without targets. [D1]"},
             {"verdict": "pass", "citations": ["D1"]},
         ]):
        result = run_agent(QUESTION, history=HISTORY)
    assert result["status"] == "success", result
    assert {"K-Means", "DBSCAN", "PCA"} <= set(
        result["answer"].split("**Catalogue SQL :** ")[1].split(" [S1]")[0].split(", "))
    assert {s["id"] for s in result["sources"]} == {"D1", "S1"}
    assert result["metrics"]["tool_calls"] == 2


def test_multi_source_does_not_become_sql_only_if_planner_omits_pdf():
    plan = {"action": "search", "queries": [
        {"tool": "sql_search", "query": "list unsupervised algorithms"},
    ]}
    from agentic.agent import TOOLS
    local_tools = {**TOOLS, "document_search": SimpleNamespace(invoke=lambda _: json.dumps(DOC))}
    with patch("agentic.agent.TOOLS", local_tools), \
         patch("agentic.agent.ask_json", side_effect=[
             plan, {"answer": "Unsupervised learning uses inputs without targets. [D1]"},
             {"verdict": "pass", "citations": ["D1"]},
         ]):
        result = run_agent(QUESTION)
    assert result["status"] == "success"
    assert {s["kind"] for s in result["sources"]} == {"document", "sql"}


def test_sql_remains_available_if_document_not_validated():
    plan = {"action": "search", "queries": [
        {"tool": "document_search", "query": "unsupervised learning"},
        {"tool": "sql_search", "query": "list unsupervised algorithms"},
    ]}
    from agentic.agent import TOOLS
    local_tools = {**TOOLS, "document_search": SimpleNamespace(invoke=lambda _: json.dumps(DOC))}
    with patch("agentic.agent.TOOLS", local_tools), \
         patch("agentic.agent.ask_json", side_effect=[
             plan, {"answer": "Unsupported claim [D1]"}, {"verdict": "insufficient"}
         ]):
        result = run_agent(QUESTION)
    assert result["status"] == "partial"
    assert [s["kind"] for s in result["sources"]] == ["sql"]
    assert all(name in result["answer"] for name in ["DBSCAN", "K-Means", "PCA"])
