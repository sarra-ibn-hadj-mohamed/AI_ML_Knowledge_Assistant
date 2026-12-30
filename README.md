# AI & ML Knowledge Assistant — Agentic RAG

Version complète corrigée du mini-projet de Sarra Ibn Hadj Mohamed.
Architecture **Single Agent** avec LangChain, LangGraph, Ollama et Streamlit.
L'archive inclut le corpus de quatre PDF, l'index ChromaDB original (205 chunks),
la base SQLite originale (4 catégories, 12 algorithmes, 24 applications), le
RAG classique, l'agent multi-sources, les tests et l'évaluation.

## Démarrage sous Windows

Arrêter l'ancienne application (Ctrl+C) et sauvegarder le dossier existant.
Extraire l'archive dans un dossier à part pour un test isolé, ou **remplacer
les fichiers du projet existant** en conservant son dossier .git et sa .venv
locale. L'archive ne contient ni .git, ni .venv : ces dossiers sont spécifiques
à l'ordinateur et au dépôt.

Depuis la racine du projet :

```cmd
.venv\Scripts\activate
python -m pip install -r requirements.txt
ollama list
python -m pytest -q tests
python -m streamlit run streamlit_app.py
```

Si le projet est extrait dans un nouveau dossier, créer d'abord l'environnement
avec `py -3.11 -m venv .venv` (ou `python -m venv .venv`), puis l'activer.
Ollama doit être installé et en cours d'exécution. Modèles d'origine :
`llama3.1:8b` et `nomic-embed-text`. Ne télécharger que les modèles absents.
**Ne pas lancer app.py pour démarrer l'interface** : ce script historique
construit l'index et n'est utile que lorsque l'index doit être reconstruit.
La base SQL est déjà présente ; `python database/init_db.py` est une
initialisation idempotente si nécessaire.

Ouvrir http://localhost:8501. Le fichier LANCER_APP.cmd permet de relancer
rapidement l'application quand l'environnement est déjà prêt.

## Pourquoi cette version est plus légère

La version précédente demandait au LLM de décider à nouveau après chaque outil.
Pour la question T1, une exécution locale a affiché 407,557 s, 6 appels LLM,
10 479 tokens et 3 appels outils, avec réponse insuffisante.
La nouvelle version produit **un plan groupé** (un appel), exécute les outils
prévus, génère une réponse (un appel) puis la vérifie (un appel). Une relance
Reflection est autorisée si nécessaire. Text-to-SQL compte son appel séparé.

- PDF seul sans relance : 3 générations LLM et normalement une recherche.
- SQL ou combinaison avec SQL : 3 générations agent + 1 Text-to-SQL si ce
  dernier est appelé une fois, hors relance.
- Une relance supplémentaire au maximum ; plafond 4 recherches au total.
- Contexte de 4096 tokens et génération plafonnée ; clients Ollama réutilisés.
- En cas de verdict pass, le vérificateur conserve la réponse candidate sans
  demander au modèle de la reproduire ; correction possible en cas de revise.
- L'index d'origine est réutilisé. Quand le nom d'un PDF est explicitement
  mentionné, le retriever filtre le document et rerange les candidats par
  similarité et concordance lexicale. Top-k final reste 3 dans les deux modes.
- Les preuves du prompt sont compactées ; la trace conserve le résultat brut.

Ces changements réduisent le nombre théorique d'appels et la taille des prompts.
Ils ne garantissent pas un temps précis sur la machine locale. La qualité et
la latence réelles doivent être mesurées. Le modèle 8B peut rester lent sur
une GTX 1650 4 Go. Pendant une réponse, dans un autre CMD : `ollama ps`
et `nvidia-smi`. Si un autre modèle **déjà installé** est choisi, le configurer
dans CMD avant de lancer l'app, par exemple :

```cmd
set AI_ML_MODEL=nom_exact_du_modele
```

Le modèle est partagé par les trois modes et le benchmark. Revenir au modèle
initial avec `set AI_ML_MODEL=`. Si un contexte de 4096 est insuffisant pour des
requêtes complexes, tester `set AI_ML_NUM_CTX=8192` (plus coûteux en mémoire),
et conserver le même paramètre pour les modes comparés. Le modèle d'embeddings
reste inchangé ; il ne faut pas réindexer uniquement pour changer de LLM.

## Architecture

```mermaid
flowchart TD
    Q[Question et historique] --> P[LLM : plan groupé]
    P -->|Hors périmètre| F[Réponse finale]
    P -->|Plan validé| T[Documents - SQL - Web]
    T -->|Autres outils prévus| T
    T -->|Observations| D[LLM : réponse candidate]
    D --> R[LLM : Reflection]
    R -->|Au plus une relance| T
    R -->|Valider / corriger / insuffisance| F
```

LangChain définit les trois outils, LangGraph gère l'état et les chemins
conditionnels. Le choix et la reformulation sont dynamiques, mais le nombre
d'appels est borné. La mémoire de session (4 derniers messages, contenu borné)
sert à résoudre les références, jamais comme preuve nouvelle.

## Code source

| Fichier | Rôle |
|---|---|
| src/loader.py, chunker.py, embeddings.py, vector_store.py | Pipeline d'indexation original |
| src/retriever.py | Recherche vectorielle partagée, ciblage PDF nommé et reranking |
| src/rag_chain.py | Prompt et fonctions classiques d'origine |
| agentic/config.py | Paramètres modèle, contexte, limites |
| agentic/document_tool.py | Outil LangChain de retrieval |
| agentic/sql_tool.py | Génération SQL, protection SELECT, exécution |
| agentic/web_tool.py | Recherche externe via DDGS, extraits et URL |
| agentic/guardrails.py | Vérification entrées, outils autorisés, citations |
| agentic/metrics.py | Temps de génération, compteurs LLM et tokens |
| agentic/agent.py | Plan, état LangGraph, recherches, synthèse, Reflection |
| agentic/classic.py | Baseline instrumentée (même modèle et même retriever) |
| streamlit_app.py | Les trois modes, historique, traçabilité, métriques |
| database/schema.sql, seed.sql, init_db.py | Schéma et alimentation |
| evaluation/benchmark.py, visualization.py | Mesures, tableaux, figures |
| evaluation/smoke_test.py | Scénarios de validation réelle regroupés |
| tests/ | Tests hors ligne |

## Test de l'application (commencer par T1)

Dans le mode Agentic RAG (PDF + SQL + Web), poser :

```text
What are the key concepts of artificial intelligence mentioned in the Elements of AI course?
```

Vérifier : autonomy and adaptivity, source elements_of_ai.pdf, page 1 ;
3 appels LLM et 1 appel documentaire sont attendus en l'absence de relance.
Il ne s'agit pas d'une mesure réelle anticipée. Regarder les actions dans
« Traçabilité : actions, observations et mesures » si la réponse échoue.
Ne pas continuer le benchmark si cette réponse reste insuffisante ou trop lente.

Puis, tester les questions SQL, Web, les combinaisons et la mémoire.
Le script suivant enchaîne tous les scénarios réels et sauvegarde les traces :

```cmd
python -m evaluation.smoke_test
```

Ne pas confondre les tests offline utilisant des doubles de test et ce test
réel nécessitant les modèles Ollama et Internet. Les vérifications automatiques
portent sur les parcours et résultats techniques ; contrôler les réponses aussi.

## Évaluation comparative

Après validation fonctionnelle, arrêter Streamlit avec Ctrl+C :

```cmd
python -m evaluation.benchmark --quick
python -m evaluation.visualization
```

L'essai court contient T1 et M4. Pour l'analyse complète :

```cmd
python -m evaluation.benchmark
python -m evaluation.visualization
```

T1–T5 : comparaison à sources identiques (classique vs documents).
M1–M4 : valeur ajoutée SQL/Web (documents vs multi-sources).
Même modèle, même corpus, température 0, fenêtre de contexte, retriever et
top-k pour les modes comparés. L'ordre alterne ; le préchauffage est exclu.
Les tokens d'entrée/sortie de tous les appels de génération sont ajoutés, y
compris Text-to-SQL. Les embeddings ne sont pas des appels de génération.
Les échecs et valeurs manquantes restent visibles. Aucune donnée simulée de
performance n'est livrée.

Le benchmark crée un dossier dans evaluation/results/ avec results.csv et
traces.jsonl. Compléter manuellement les notes au vu de la preuve :

- quality, accuracy, relevance, citation_score : 0 insuffisant, 1 partiel,
  2 complet et correct.
- hallucination : 0 aucune identifiée, 1 affirmation inventée.
- notes : justification, page, SQL ou URL, limites.
- Laisser vide si non évalué ; ne jamais inventer un résultat.

Relancer visualization après notation pour créer summary.csv et les PNG. Les
notes vides ne sont pas transformées en zéro. Pour le rapport, utiliser
RAPPORT_A_COMPLETER.md et les preuves réelles. Le fichier questions.json
contient les questions historiques et les nouvelles questions multi-sources.

## Garde-fous et limites

SQL : requête SELECT unique, mode=ro, query_only, authorizer avec liste
blanche des trois tables/fonctions, timeout SQLite et plafond de lignes.
Le Web envoie la requête à un moteur externe : **ne saisir aucun secret ou
donnée personnelle**. Les extraits Web peuvent être incomplets ou anciens.
Le périmètre IA/ML et la pertinence sont vérifiés par le LLM ; ce mécanisme
n'offre pas de garantie absolue. La syntaxe des citations est vérifiée,
pas l'implication logique de chaque affirmation. La Reflection utilise
le même modèle, qui peut se tromper. Si les preuves sont insuffisantes,
le système signale sa limite au lieu de fabriquer une réponse.
Les preuves longues peuvent être compactées ; la trace garde les observations
intégrales et les limites de résultats. Le bonus MCP et l'architecture
multi-agent alternative ne sont pas implémentés.

## Publication GitHub

Le projet doit rester public selon le cahier des charges. Garder l'historique
du dépôt existant. Contrôler git status et git diff avant commit.
Ne pas publier .venv, secrets, caches ou résultats non vérifiés. Le fichier
.gitignore ignore l'index ChromaDB généré (il est fourni dans cette archive)
et les résultats locaux. Si l'index n'est pas versionné, le dépôt doit fournir
le corpus autorisé et les instructions de reconstruction via app.py.
Ne jamais exposer des informations sensibles dans les traces.

Voir TESTS_ET_CORRECTIONS.md pour les contrôles réalisés sur cette version.
