# Correctif de fiabilité — Agentic RAG

À appliquer sur la dernière version du projet (après Correctif_agent_RAG).
L'archive est un correctif, pas un nouveau projet : remplacer les fichiers
correspondants à la racine du projet existant. Conserver les PDF, .venv, .git,
la base SQLite et l'index ChromaDB. Aucune réindexation ni réinitialisation.

## Changements

- Les totaux globaux explicitement demandés au catalogue (algorithmes,
  catégories, applications) utilisent un SELECT COUNT(*) exact, sans filtre
  hérité. La réponse est lue dans SQLite, jamais écrite en dur.
- Les listes simples par catégorie connue utilisent une jointure SQL exacte.
  Les autres requêtes, notamment les filtres et agrégations complexes, restent
  générées dynamiquement par Ollama. Les protections lecture seule restent.
- Pour une question mixte avec une clause SQL simple reconnue, le plan conserve
  cette clause et n'oublie pas les sources explicitement demandées. Si la
  synthèse ne contient pas les résultats SQL validés, ils sont ajoutés à la
  réponse avec leur citation. Si une autre partie n'a pas été validée, le
  statut reste partiel et la limitation est indiquée.
- Refus immédiat des questions géographiques autonomes sur les capitales,
  sans appel documentaire ni faux identifiant de source. Les autres demandes
  hors domaine restent évaluées par le routeur LLM : ce garde-fou n'est pas
  exhaustif.
- Les tests antérieurs sont conservés. Deux tests de comptabilisation utilisent
  désormais une requête filtrée nécessitant réellement le LLM ; le test de refus
  attend zéro appel LLM. Onze scénarios de régression ont été ajoutés.
  Le smoke test vérifie aussi les valeurs SQL et la couverture des sources.

## CMD

Arrêter Streamlit (Ctrl+C), puis extraire le ZIP à la racine du projet.
Depuis la racine, avec l'environnement virtuel :

    .venv\Scripts\activate
    python -m pytest -q tests
    python -m streamlit run streamlit_app.py

Dans le mode Agentic RAG (PDF + SQL + Web), effacer la conversation entre les
tests indépendants et ne conserver la mémoire que pour le test de suivi.

1. How many algorithms are stored in our SQL catalog?
   Attendu : 12 [S1], 0 appel LLM, 1 appel SQL.
2. What is the capital of Japan?
   Attendu : refused, aucune source, 0 appel outil/LLM.
3. Explain unsupervised learning according to our PDFs and list the
   unsupervised algorithms in our SQL database.
   Attendu : une explication documentée et DBSCAN, K-Means, PCA [S1],
   citations documentaires et SQL. PCA relève de la réduction dimensionnelle.

Tests automatiques dans l'environnement de correction : 45 réussis.
Le comptage et la liste ont été exécutés sur la vraie base SQLite fournie.
Les tests du graphe combiné simulent les sorties du LLM ; la validation
Streamlit/Ollama et Web réelle doit être effectuée sur le PC de l'utilisateur.
Le temps exact dépend de la machine. Les métriques de comptage simple peuvent
afficher zéro LLM : le routage et la vérification sont déterministes pour
ce cas précis ; les autres requêtes restent agentiques et utilisent Ollama.
