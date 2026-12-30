"""Les données incluses et les protections doivent rester intactes."""
import sqlite3
from agentic.config import DB_PATH
from agentic.sql_tool import execute_sql


def test_database_integrity():
    with sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert [conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("categories", "algorithms", "applications")] == [4, 12, 24]


def test_database_join_aggregation():
    rows = execute_sql("""SELECT c.name, COUNT(a.id) FROM categories c
        JOIN algorithms a ON c.id = a.category_id GROUP BY c.name""")["rows"]
    assert dict(rows) == {"Supervised Learning": 6, "Unsupervised Learning": 3,
                         "Deep Learning": 2, "Reinforcement Learning": 1}


if __name__ == "__main__":
    test_database_integrity()
    test_database_join_aggregation()
    print("Base SQLite : OK")
