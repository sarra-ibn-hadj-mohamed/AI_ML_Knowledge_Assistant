
import sqlite3
from pathlib import Path

# Chemins des fichiers
BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "ai_ml.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"
SEED_PATH = BASE_DIR / "seed.sql"


def create_database():
    """Créer et alimenter la base SQLite."""

    # Charger les scripts SQL
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    seed = SEED_PATH.read_text(encoding="utf-8")

    # Connexion à la base
    conn = sqlite3.connect(DB_PATH)

    try:
        # Activer les clés étrangères
        conn.execute("PRAGMA foreign_keys = ON")

        # Créer les tables
        conn.executescript(schema)

        # Alimenter les tables dans une transaction
        conn.executescript(
            "BEGIN;\n" + seed + "\nCOMMIT;"
        )

        # Afficher les résultats
        print("Base de données créée avec succès !")
        print("Chemin :", DB_PATH)

        print("\n===== CONTENU DE LA BASE =====")

        tables = [
            "categories",
            "algorithms",
            "applications"
        ]

        for table in tables:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            print(f"{table} : {count} lignes")

    except sqlite3.Error:
        conn.rollback()
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    create_database()
