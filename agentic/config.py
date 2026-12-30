"""Paramètres communs, adaptés à une machine avec peu de VRAM."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "ai_ml.db"
# Conserver le modèle initial pour la comparaison. Possibilité de sélectionner
# un autre modèle déjà installé via une variable d'environnement.
MODEL_NAME = os.getenv("AI_ML_MODEL", "llama3.1:8b")
NUM_CTX = int(os.getenv("AI_ML_NUM_CTX", "4096"))
NUM_PREDICT = 512
PLAN_PREDICT = 384
LLM_TIMEOUT = 180
KEEP_ALIVE = "5m"
MAX_TOOL_CALLS = 4  # trois sources + une relance
MAX_REFLECTION_RETRIES = 1
MAX_HISTORY_MESSAGES = 4
MAX_QUESTION_LENGTH = 2000
MAX_WEB_RESULTS = 3
WEB_TIMEOUT = 12
MAX_SQL_ROWS = 100
SQL_TIMEOUT = 5
GRAPH_LIMIT = 24
