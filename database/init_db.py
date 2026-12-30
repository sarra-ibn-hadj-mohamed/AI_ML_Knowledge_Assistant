
import sqlite3
from pathlib import Path

# Chemin de la base de données
DB_PATH = Path(__file__).resolve().parent / "ai_ml.db"


def create_database():
    """Créer et alimenter la base de données SQLite."""

    conn = sqlite3.connect(DB_PATH)

    try:
        # Activer les clés étrangères
        conn.execute("PRAGMA foreign_keys = ON")

        cursor = conn.cursor()

        # ==========================================
        # 1. Création des tables
        # ==========================================

        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS categories (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                description TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS algorithms (
                id INTEGER PRIMARY KEY,
                category_id INTEGER NOT NULL,
                name TEXT NOT NULL UNIQUE,
                description TEXT NOT NULL,
                FOREIGN KEY (category_id)
                    REFERENCES categories(id)
            );

            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY,
                algorithm_id INTEGER NOT NULL,
                domain TEXT NOT NULL,
                use_case TEXT NOT NULL,
                FOREIGN KEY (algorithm_id)
                    REFERENCES algorithms(id)
            );
        """)

        # ==========================================
        # 2. Données des catégories
        # ==========================================

        categories = [
            (1, "Supervised Learning",
             "Learning from labeled data."),

            (2, "Unsupervised Learning",
             "Discovering patterns in unlabeled data."),

            (3, "Deep Learning",
             "Learning using multilayer neural networks."),

            (4, "Reinforcement Learning",
             "Learning through actions and rewards.")
        ]

        # ==========================================
        # 3. Données des algorithmes
        # ==========================================

        algorithms = [
            (1, 1, "Linear Regression",
             "Predicts continuous numerical values."),

            (2, 1, "Logistic Regression",
             "Predicts class probabilities."),

            (3, 1, "Decision Tree",
             "Makes predictions using decision rules."),

            (4, 1, "Random Forest",
             "Combines multiple decision trees."),

            (5, 1, "SVM",
             "Finds a decision boundary between classes."),

            (6, 1, "KNN",
             "Predicts using the nearest neighbors."),

            (7, 2, "K-Means",
             "Groups data into K clusters."),

            (8, 2, "DBSCAN",
             "Identifies density-based clusters and noise."),

            (9, 2, "PCA",
             "Reduces the dimensionality of data."),

            (10, 3, "CNN",
             "Extracts spatial features using convolutions."),

            (11, 3, "RNN",
             "Processes sequential data."),

            (12, 4, "Q-Learning",
             "Learns action values through rewards.")
        ]

        # ==========================================
        # 4. Données des applications
        # ==========================================

        applications = [
            (1, 1, "Finance", "Revenue prediction"),
            (2, 1, "Real Estate", "House price prediction"),

            (3, 2, "Healthcare", "Disease classification"),
            (4, 2, "Finance", "Credit risk classification"),

            (5, 3, "Healthcare", "Medical decision support"),
            (6, 3, "Education", "Student dropout prediction"),

            (7, 4, "Industry", "Predictive maintenance"),
            (8, 4, "Finance", "Fraud detection"),

            (9, 5, "NLP", "Text classification"),
            (10, 5, "Healthcare", "Tumor classification"),

            (11, 6, "Retail", "Product recommendation"),
            (12, 6, "Computer Vision", "Image classification"),

            (13, 7, "Marketing", "Customer segmentation"),
            (14, 7, "NLP", "Document clustering"),

            (15, 8, "Cybersecurity", "Anomaly detection"),
            (16, 8, "Geography", "Spatial clustering"),

            (17, 9, "Computer Vision", "Feature reduction"),
            (18, 9, "Data Science", "Data visualization"),

            (19, 10, "Healthcare", "Medical image analysis"),
            (20, 10, "Computer Vision", "Object detection"),

            (21, 11, "NLP", "Text generation"),
            (22, 11, "Finance", "Time series forecasting"),

            (23, 12, "Robotics", "Robot navigation"),
            (24, 12, "Gaming", "Game strategy learning")
        ]

        # ==========================================
        # 5. Insertion des données
        # ==========================================

        cursor.executemany("""
            INSERT OR IGNORE INTO categories
            (id, name, description)
            VALUES (?, ?, ?)
        """, categories)

        cursor.executemany("""
            INSERT OR IGNORE INTO algorithms
            (id, category_id, name, description)
            VALUES (?, ?, ?, ?)
        """, algorithms)

        cursor.executemany("""
            INSERT OR IGNORE INTO applications
            (id, algorithm_id, domain, use_case)
            VALUES (?, ?, ?, ?)
        """, applications)

        conn.commit()

        # ==========================================
        # 6. Affichage des résultats
        # ==========================================

        print("Base de données créée avec succès !")
        print("Chemin :", DB_PATH)

        print("\n===== CONTENU DE LA BASE =====")

        for table in ["categories", "algorithms", "applications"]:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            count = cursor.fetchone()[0]
            print(f"{table} : {count} lignes")

    finally:
        conn.close()


if __name__ == "__main__":
    create_database()
