
import json
import re
import sqlite3
import time

from pathlib import Path
from langchain_core.tools import tool
from langchain_ollama import ChatOllama


# ==========================================
# 1. Configuration
# ==========================================

DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "database"
    / "ai_ml.db"
)

MODEL_NAME = "llama3.1:8b"

MAX_ROWS = 100
SQL_TIMEOUT = 5


# ==========================================
# 2. Schéma de la base de données
# ==========================================

DATABASE_SCHEMA = """
categories (
    id INTEGER PRIMARY KEY,
    name TEXT,
    description TEXT
)

algorithms (
    id INTEGER PRIMARY KEY,
    category_id INTEGER REFERENCES categories(id),
    name TEXT,
    description TEXT
)

applications (
    id INTEGER PRIMARY KEY,
    algorithm_id INTEGER REFERENCES algorithms(id),
    domain TEXT,
    use_case TEXT
)
"""


# ==========================================
# 3. Génération dynamique de la requête SQL
# ==========================================

def generate_sql(question):
    """Transformer une question en requête SQLite."""

    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=0
    )

    prompt = f"""
You are an expert in SQLite.

Convert the user question into a valid SQL query.

DATABASE SCHEMA:
{DATABASE_SCHEMA}

DATABASE INFORMATION:
- All database values are in English.
- Categories include Supervised Learning,
  Unsupervised Learning, Deep Learning,
  and Reinforcement Learning.
- Use the foreign keys to join tables.

RULES:
- Generate exactly one SELECT query.
- Use only the three provided tables.
- Use JOIN when necessary.
- Use WHERE for filtering.
- Use COUNT and GROUP BY for aggregation.
- Never generate INSERT, UPDATE, DELETE,
  DROP, ALTER or CREATE statements.
- Return only the SQL query.
- Do not include explanations or Markdown.
- If the question requests a modification
  or cannot be answered using this schema,
  return UNSUPPORTED.

USER QUESTION:
{question}

SQL QUERY:
"""

    response = llm.invoke(prompt)

    sql = response.content.strip()

    # Nettoyer les éventuelles balises Markdown
    sql = re.sub(
        r"^```(?:sql)?\s*",
        "",
        sql,
        flags=re.IGNORECASE
    )

    sql = re.sub(r"\s*```$", "", sql)

    return sql.strip()


# ==========================================
# 4. Validation de la requête SQL
# ==========================================

def validate_sql(sql):
    """Autoriser uniquement les requêtes SELECT."""

    if not sql or not sql.strip():
        raise ValueError("La requête SQL est vide.")

    sql = sql.strip()

    # Autoriser uniquement SELECT
    if not re.match(r"^SELECT\b", sql, re.IGNORECASE):
        raise ValueError(
            "Seules les requêtes SELECT sont autorisées."
        )

    # Refuser les requêtes multiples
    if ";" in sql.rstrip(";"):
        raise ValueError(
            "Les requêtes multiples sont interdites."
        )

    return sql


# ==========================================
# 5. Autorisation SQLite
# ==========================================

ALLOWED_TABLES = {
    "categories",
    "algorithms",
    "applications"
}

ALLOWED_FUNCTIONS = {
    "count", "sum", "avg", "min", "max",
    "lower", "upper", "length", "round",
    "coalesce", "ifnull", "abs", "like",
    "group_concat", "trim", "substr"
}

def sql_authorizer(action, arg1, arg2, db_name, trigger):
    """Limiter les opérations SQL à la lecture seule."""

    # Autoriser SELECT
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK

    # Autoriser la lecture des trois tables
    if action == sqlite3.SQLITE_READ:
        if (
            (arg1 or "").lower() in ALLOWED_TABLES
            and db_name in ("main", None)
        ):
            return sqlite3.SQLITE_OK

    # Autoriser les fonctions SQL nécessaires
    if action == sqlite3.SQLITE_FUNCTION:
        function_name = (arg2 or arg1 or "").lower()

        if function_name in ALLOWED_FUNCTIONS:
            return sqlite3.SQLITE_OK

    # Diagnostic des opérations bloquées
    print(
        "Opération refusée :",
        action, arg1, arg2, db_name
    )

    # Bloquer toutes les autres opérations
    return sqlite3.SQLITE_DENY

# ==========================================
# 6. Exécution sécurisée de la requête
# ==========================================

def execute_sql(sql):
    """Exécuter une requête SQL en lecture seule."""

    sql = validate_sql(sql)

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Base de données SQLite introuvable."
        )

    # Connexion strictement en lecture seule
    conn = sqlite3.connect(
        DB_PATH.as_uri() + "?mode=ro",
        uri=True
    )

    try:
        # Protection supplémentaire
        conn.execute("PRAGMA query_only = ON")

        # Limiter les opérations autorisées
        conn.set_authorizer(sql_authorizer)

        # Limiter la durée d'exécution SQL
        deadline = time.monotonic() + SQL_TIMEOUT

        conn.set_progress_handler(
            lambda: int(time.monotonic() > deadline),
            1000
        )

        cursor = conn.execute(sql)

        columns = [
            column[0]
            for column in cursor.description
        ]

        # Limiter le nombre de résultats
        rows = cursor.fetchmany(MAX_ROWS + 1)

        truncated = len(rows) > MAX_ROWS

        rows = rows[:MAX_ROWS]

        return {
            "columns": columns,
            "rows": [list(row) for row in rows],
            "count": len(rows),
            "truncated": truncated
        }

    finally:
        conn.close()


# ==========================================
# 7. Création du SQL Tool LangChain
# ==========================================

@tool
def sql_search(question: str) -> str:
    """
    Interroge la base SQLite locale sur les catégories,
    les algorithmes de Machine Learning et leurs
    applications.

    Utiliser cet outil pour compter, filtrer, lister,
    comparer et rechercher les données enregistrées
    dans la base relationnelle.

    Génère automatiquement une requête SQL SELECT
    à partir de la question et retourne les résultats
    ainsi que la requête exécutée.
    """

    if not question.strip():
        return json.dumps({
            "status": "error",
            "tool": "sql_search",
            "message": "La question est vide."
        }, ensure_ascii=False)

    sql = None

    try:

        # Générer la requête avec le LLM
        sql = generate_sql(question)

        # Vérifier et exécuter la requête
        results = execute_sql(sql)

        # Vérifier si des résultats existent
        status = (
            "success"
            if results["count"] > 0
            else "no_results"
        )

        return json.dumps({
            "status": status,
            "tool": "sql_search",
            "question": question,
            "sql": sql,
            "source": "database/ai_ml.db",
            "results": results
        }, ensure_ascii=False, indent=2)

    except Exception as error:

        return json.dumps({
            "status": "error",
            "tool": "sql_search",
            "sql": sql,
            "message": str(error)
        }, ensure_ascii=False)
