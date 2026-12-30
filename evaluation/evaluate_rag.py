"""Lancement de la comparaison RAG classique / agentique documentaire."""
from evaluation.benchmark import run

if __name__ == "__main__":
    run(document_only=True)
