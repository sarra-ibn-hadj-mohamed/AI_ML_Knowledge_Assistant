"""Tests supplémentaires rapides, sans Web réel ni génération Ollama."""
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch
import pytest
from agentic import sql_tool
from agentic.web_tool import web_search
from agentic.document_tool import document_search
from agentic.metrics import measure, summary


@pytest.fixture
def test_db(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    root = Path(__file__).resolve().parent.parent / "database"
    with sqlite3.connect(db) as conn:
        conn.executescript((root / "schema.sql").read_text(encoding="utf-8"))
        conn.executescript((root / "seed.sql").read_text(encoding="utf-8"))
    monkeypatch.setattr(sql_tool, "DB_PATH", db)
    return db


def test_sql_read_only(test_db):
    assert sql_tool.execute_sql("SELECT COUNT(id) FROM algorithms")["rows"] == [[12]]
    assert sql_tool.execute_sql("SELECT COUNT(*) FROM applications")["rows"] == [[24]]
    for query in ("DELETE FROM algorithms", "SELECT * FROM sqlite_master",
                  "SELECT load_extension('x')", "SELECT * FROM algorithms; DROP TABLE algorithms"):
        with pytest.raises((ValueError, sqlite3.Error)):
            sql_tool.execute_sql(query)


def test_sql_mock_generation(test_db):
    with patch("agentic.sql_tool.generate_sql", return_value="SELECT COUNT(*) FROM categories"):
        data = json.loads(sql_tool.sql_search.invoke({"question": "How many categories?"}))
    assert data["status"] == "success"
    assert data["results"]["rows"] == [[4]]


def test_document_empty():
    assert json.loads(document_search.invoke({"question": ""}))["status"] == "error"


def test_web_sources():
    with patch("agentic.web_tool.DDGS") as ddgs:
        ddgs.return_value.text.return_value = [
            {"title": "Example", "href": "https://example.org", "body": "AI example."},
            {"title": "Duplicate", "href": "https://example.org", "body": "Repeated."},
            {"title": "Invalid", "href": "file:///secret", "body": "Invalid."}]
        data = json.loads(web_search.invoke({"question": "AI news"}))
    assert data["status"] == "success" and data["count"] == 1
    assert data["results"][0]["url"] == "https://example.org"


def test_web_empty_results():
    with patch("agentic.web_tool.DDGS") as ddgs:
        ddgs.return_value.text.return_value = []
        assert json.loads(web_search.invoke({"question": "AI news"}))["status"] == "no_results"


def test_web_error():
    with patch("agentic.web_tool.DDGS", side_effect=RuntimeError("offline")):
        assert json.loads(web_search.invoke({"question": "AI news"}))["status"] == "error"


def test_web_empty_question():
    assert json.loads(web_search.invoke({"question": " "}))["status"] == "error"


def test_metrics_nested_sql(test_db):
    from agentic import metrics
    from langchain_core.messages import AIMessage
    with patch("agentic.metrics.get_model") as llm:
        llm.return_value.invoke.return_value = AIMessage(
            content="SELECT COUNT(*) FROM algorithms WHERE id = 1",
            usage_metadata={"input_tokens": 20, "output_tokens": 8, "total_tokens": 28})
        with measure() as stats:
            data = json.loads(sql_tool.sql_search.invoke({"question": "Count algorithms with id 1"}))
        assert data["status"] == "success"
        assert summary(stats)["total_tokens"] == 28
        assert stats["llm_calls"] == 1
