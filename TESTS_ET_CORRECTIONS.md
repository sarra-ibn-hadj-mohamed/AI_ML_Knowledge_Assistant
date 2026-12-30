# Vérification technique de la version corrigée

## Constat initial

L'archive fournie contenait les quatre PDF, les deux bases, le code source,
les dépendances installées dans .venv et l'historique Git, mais pas le dossier
tests. Les fichiers evaluation/evaluate_rag.py et evaluate_agentic.py étaient
vides. La structure LangGraph replanifiait après chaque recherche.
La question documentaire T1 avait été présentée dans une capture avec 407,557 s,
6 appels LLM, 3 appels outils, 10 479 tokens et statut insufficient.

## Contrôles exécutés

- 28 tests Pytest réussis dans l'environnement de vérification Python 3.12
  (tests de graphe avec LLM/outils simulés, métriques, protections SQL,
  erreurs, mémoire, citations, limites, imports).
- SQLite réel : integrity_check = ok, aucune violation de clé étrangère,
  4 catégories, 12 algorithmes, 24 applications. Agrégation par catégorie testée.
- Index ChromaDB réel : 205 chunks ; ouverture sur copie isolée, filtre sur
  elements_of_ai.pdf, récupération d'un passage contenant « Identify autonomy
  and adaptivity as key concepts of AI » (page 1). Pour ce test hors ligne,
  le vecteur de requête a été simulé à partir d'un vecteur stocké. Ce n'est
  pas une validation de la génération d'embedding réelle de la question.
- Interface Streamlit : démarrage, réponse simulée et changement de mode testés.
- Évaluation et graphiques : exécution sur des données de test simulées dans
  un dossier temporaire non livré.
- Compilation des sources Python réussie.
- PDF d'origine, base SQL et fichiers ChromaDB préservés à l'identique.

## Limites de la vérification

Le serveur et les modèles Ollama de l'ordinateur de Sarra ne sont pas accessibles
depuis l'environnement de vérification. Le temps de réponse après optimisation,
la génération réelle des réponses, la qualité réelle des décisions de l'agent
et la recherche Web réelle restent à mesurer sur cet ordinateur.
Il n'y a pas de résultat expérimental inventé dans l'archive.
Le premier test à réaliser est T1 dans Streamlit, puis smoke_test et benchmark.
