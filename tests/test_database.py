
import sqlite3
from pathlib import Path

# Chemin vers la base SQLite
DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "database"
    / "ai_ml.db"
)


def run_tests():

    # Vérifier que la base existe
    assert DB_PATH.exists(), "Base de données introuvable"

    # Connexion en lecture seule
    conn = sqlite3.connect(
        DB_PATH.as_uri() + "?mode=ro",
        uri=True
    )

    try:
        cursor = conn.cursor()

        # ==========================================
        # TEST 1 : Nombre d'enregistrements
        # ==========================================

        print("\n===== TEST 1 : SELECT =====")

        expected = {
            "categories": 4,
            "algorithms": 12,
            "applications": 24
        }

        for table, expected_count in expected.items():
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            count = cursor.fetchone()[0]

            assert count == expected_count
            print(f"{table} : {count}")

        print("TEST 1 : OK")

        # ==========================================
        # TEST 2 : Filtrage
        # ==========================================

        print("\n===== TEST 2 : WHERE =====")

        cursor.execute("""
            SELECT name
            FROM algorithms
            WHERE category_id = 2
            ORDER BY id
        """)

        results = cursor.fetchall()

        for row in results:
            print(row[0])

        assert len(results) == 3

        print("TEST 2 : OK")

        # ==========================================
        # TEST 3 : Jointure de deux tables
        # ==========================================

        print("\n===== TEST 3 : JOIN =====")

        cursor.execute("""
            SELECT a.name, c.name
            FROM algorithms a
            JOIN categories c
                ON a.category_id = c.id
            ORDER BY a.id
        """)

        results = cursor.fetchall()

        for row in results:
            print(row)

        assert len(results) == 12

        print("TEST 3 : OK")

        # ==========================================
        # TEST 4 : Agrégation
        # ==========================================

        print("\n===== TEST 4 : GROUP BY =====")

        cursor.execute("""
            SELECT c.name, COUNT(a.id)
            FROM categories c
            JOIN algorithms a
                ON c.id = a.category_id
            GROUP BY c.id, c.name
            ORDER BY c.id
        """)

        results = cursor.fetchall()

        for row in results:
            print(row)

        assert dict(results) == {
            "Supervised Learning": 6,
            "Unsupervised Learning": 3,
            "Deep Learning": 2,
            "Reinforcement Learning": 1
        }

        print("TEST 4 : OK")

        # ==========================================
        # TEST 5 : Jointure de trois tables
        # ==========================================

        print("\n===== TEST 5 : MULTI-JOIN =====")

        cursor.execute("""
            SELECT
                a.name,
                c.name,
                p.use_case
            FROM applications p
            JOIN algorithms a
                ON p.algorithm_id = a.id
            JOIN categories c
                ON a.category_id = c.id
            WHERE p.domain = 'Healthcare'
            ORDER BY p.id
        """)

        results = cursor.fetchall()

        for row in results:
            print(row)

        assert len(results) == 4

        print("TEST 5 : OK")

        # ==========================================
        # TEST 6 : Intégrité des clés étrangères
        # ==========================================

        print("\n===== TEST 6 : FOREIGN KEYS =====")

        cursor.execute("PRAGMA foreign_key_check")

        errors = cursor.fetchall()

        assert len(errors) == 0

        print("Aucune relation invalide")
        print("TEST 6 : OK")

        # ==========================================
        # TEST 7 : Lecture seule
        # ==========================================

        print("\n===== TEST 7 : READ ONLY =====")

        try:
            cursor.execute("""
                DELETE FROM algorithms WHERE id = 12
            """)

        except sqlite3.OperationalError as error:
            assert "readonly" in str(error).lower()
            print("Modification interdite :", error)

        else:
            conn.rollback()
            raise AssertionError(
                "La modification aurait dû être bloquée"
            )

        print("TEST 7 : OK")

        print("\n==============================")
        print("Tous les tests sont validés !")
        print("==============================")

    finally:
        conn.close()


if __name__ == "__main__":
    run_tests()
