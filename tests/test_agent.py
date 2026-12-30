"""Le graphe et les budgets sont testés sans Ollama/Web, avec réponses simulées."""
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

from agentic.agent import run_agent, compact_evidence
from agentic.guardrails import valid_citations

D = {"status": "success", "results": [{"source": "course.pdf", "page": 1,
      "chunk_id": "d1", "distance": 0.1, "content": "AI involves autonomy."}]}
S = {"status": "success", "source": "database/ai_ml.db", "sql": "SELECT COUNT(*) FROM algorithms",
     "results": {"columns": ["COUNT(*)"], "rows": [[12]], "count": 1, "truncated": False}}
W = {"status": "success", "results": [{"title": "Test web", "url": "https://example.org",
      "snippet": "Example information."}]}


def plan(*names):
    return {"action": "search", "queries": [{"tool": n, "query": n + " query"} for n in names]}


def fake_tools(doc=D, sql=S, web=W):
    return {name: SimpleNamespace(description=name, invoke=lambda _, d=value: json.dumps(d))
            for name, value in (("document_search", doc), ("sql_search", sql), ("web_search", web))}


def run_script(decisions, question="Question sur IA", mode="multi", history=None, tools=None):
    with patch("agentic.agent.TOOLS", tools or fake_tools()), \
         patch("agentic.agent.ask_json", side_effect=decisions) as calls:
        result = run_agent(question, mode=mode, history=history)
    return result, calls.call_count


def test_three_sources_single_plan():
    answer = "Autonomy [D1], 12 algorithms [S1], example [W1]."
    result, n = run_script([plan("document_search", "sql_search", "web_search"),
                            {"answer": answer}, {"verdict": "pass"}])
    assert result["status"] == "success", result
    assert n == 3  # trois appels agent (le LLM SQL est simulé dans ce test)
    assert [t["tool"] for t in result["traces"]] == ["document_search", "sql_search", "web_search"]
    assert {x["id"] for x in result["sources"]} == {"D1", "S1", "W1"}


def test_simple_document_three_calls():
    result, n = run_script([plan("document_search"), {"answer": "Autonomy [D1]."},
                            {"verdict": "pass"}])
    assert result["status"] == "success"
    assert n == 3 and len(result["traces"]) == 1
    assert result["answer"] == "Autonomy [D1]."


def test_two_sources():
    result, n = run_script([plan("document_search", "sql_search"),
        {"answer": "Autonomy [D1]; 12 [S1]."}, {"verdict": "pass"}])
    assert result["status"] == "success" and n == 3 and len(result["sources"]) == 2


def test_document_mode_blocks_web():
    result, n = run_script([plan("web_search")], mode="documents")
    assert not result["traces"] and result["status"] == "error" and n == 1


def test_reflection_retry_without_replanning():
    result, n = run_script([plan("document_search"), {"answer": "Incorrect [D1]."},
        {"verdict": "retry", "tool": "document_search", "query": "AI autonomy definition"},
        {"answer": "Autonomy [D1]."}, {"verdict": "revise", "answer": "Autonomy [D1]."}])
    assert result["answer"] == "Autonomy [D1]."
    assert result["retries"] == 1 and len(result["traces"]) == 2 and n == 5


def test_reflection_limit():
    result, n = run_script([plan("document_search"), {"answer": "Incorrect [D1]."},
        {"verdict": "retry", "tool": "document_search", "query": "Different query"},
        {"answer": "Incorrect [D1]."},
        {"verdict": "retry", "tool": "document_search", "query": "Another query"}])
    assert result["status"] == "insufficient" and len(result["traces"]) == 2 and n == 5


def test_tool_error_partial():
    result, _ = run_script([plan("document_search", "web_search"),
        {"answer": "Autonomy [D1]. Web unavailable."}, {"verdict": "pass"}],
        tools=fake_tools(web={"status": "error", "message": "offline"}))
    assert result["status"] == "partial" and "web" in result["answer"]


def test_tool_error_and_no_result():
    result, n = run_script([plan("document_search", "web_search"),
                            {"verdict": "insufficient"}],
        tools=fake_tools(doc={"status": "error"}, web={"status": "no_results"}))
    assert result["status"] == "insufficient" and n == 2
    assert [t["status"] for t in result["traces"]] == ["error", "no_results"]


def test_empty_sql_is_evidence():
    empty = {**S, "status": "no_results",
             "results": {"columns": ["name"], "rows": [], "count": 0, "truncated": False}}
    result, _ = run_script([plan("sql_search"), {"answer": "No match in catalog [S1]."},
                           {"verdict": "pass"}], tools=fake_tools(sql=empty))
    assert result["status"] == "success" and result["sources"][0]["id"] == "S1"


def test_out_of_scope():
    result, n = run_script([{"action": "refuse"}], question="Capital of Japan?")
    assert result["status"] == "refused" and not result["traces"] and n == 0


def test_memory_passed_to_llm():
    with patch("agentic.agent.TOOLS", fake_tools()), \
         patch("agentic.agent.ask_json", side_effect=[plan("sql_search"),
               {"answer":"12 [S1]"}, {"verdict":"pass"}]) as ask:
        result = run_agent("Et combien ?", history=[{"role":"user","content":"algorithmes du catalogue"}])
    assert result["status"] == "success"
    assert "algorithmes du catalogue" in ask.call_args_list[0].args[0]


def test_invalid_citations():
    assert not valid_citations("Inventé [D99]", [{"id": "D1"}])
    result, _ = run_script([plan("document_search"), {"answer": "Fake [D99]"},
                           {"verdict": "pass"}])
    assert result["status"] == "insufficient" and not result["sources"]


def test_empty_question():
    result = run_agent(" ")
    assert result["status"] == "error" and result["metrics"]["llm_calls"] == 0


def test_graph_counts_sql_call(monkeypatch, tmp_path):
    from langchain_core.messages import AIMessage
    from agentic import sql_tool
    db = tmp_path / "metrics.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE algorithms (id INTEGER)")
        conn.execute("INSERT INTO algorithms VALUES (1)")
    monkeypatch.setattr(sql_tool, "DB_PATH", db)
    responses = [json.dumps(plan("sql_search")),
                 "SELECT COUNT(*) FROM algorithms WHERE id = 1",
                 json.dumps({"answer": "One [S1]."}), json.dumps({"verdict": "pass"})]
    model = SimpleNamespace()
    with patch("agentic.metrics.get_model", return_value=model), \
         patch.object(model, "invoke", create=True, side_effect=[
             AIMessage(content=r, usage_metadata={"input_tokens": 10,
               "output_tokens": 5, "total_tokens": 15}) for r in responses]):
        result = run_agent("How many algorithms with id 1 are in the SQL catalog?")
    assert result["status"] == "success", result
    assert result["metrics"]["llm_calls"] == 4
    assert result["metrics"]["total_tokens"] == 60
