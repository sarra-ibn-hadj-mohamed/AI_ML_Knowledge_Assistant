"""Initialisation idempotente de la base déjà validée."""
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "ai_ml.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"
SEED_PATH = BASE_DIR / "seed.sql"


def create_database():
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.executescript("BEGIN;\n" + SEED_PATH.read_text(encoding="utf-8") + "\nCOMMIT;")
        print("Base de données créée avec succès !")
        print("Chemin :", DB_PATH)
        for table in ("categories", "algorithms", "applications"):
            print(f"{table} : {conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]} lignes")
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    create_database()
