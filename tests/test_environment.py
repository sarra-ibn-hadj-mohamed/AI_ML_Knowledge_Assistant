"""Vérifie les imports nécessaires."""
def test_environment():
    import langchain_core
    import langgraph
    import langchain_ollama
    import chromadb
    import ollama
    import ddgs
    import pandas
    import matplotlib
    import streamlit
    import pymupdf


if __name__ == "__main__":
    test_environment()
    print("Environnement prêt.")
