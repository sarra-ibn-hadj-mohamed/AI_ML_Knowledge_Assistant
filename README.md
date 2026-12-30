# AI & ML Knowledge Assistant

Assistant Agentic RAG multi-sources spécialisé en intelligence artificielle et
machine learning.

**Réalisé par :** Sarra Ibn Hadj Mohamed  
**Module :** Prompt Engineering & Agentic IA  
**Année universitaire :** 2026–2027

## 1. Présentation

Le projet reprend le RAG documentaire existant et l'enrichit avec un agent
principal (Single Agent) capable de choisir et de combiner trois outils :

- Documents : récupération de passages PDF avec ChromaDB.
- SQL : interrogation d'un catalogue SQLite en lecture seule.
- Web : recherche d'informations externes avec DDGS.

LangChain et LangGraph gèrent les outils et le déroulement de l'agent.
Ollama fournit le modèle local et Streamlit l'interface utilisateur.

## 2. Prérequis

- Python 3.11, Git et Ollama (https://ollama.com/download).
- Une connexion Internet pour installer les dépendances, télécharger les
  modèles absents et effectuer les recherches Web.
- Un ordinateur disposant de suffisamment de mémoire et d'espace disque
  pour exécuter le modèle local.

SQLite est inclus dans Python ; aucun serveur SQL supplémentaire n'est requis.

## 3. Installation sous Windows (CMD)

### 3.1. Récupérer le projet

```cmd
git clone -b feature/agentic-rag https://github.com/sarra-ibn-hadj-mohamed/AI_ML_Knowledge_Assistant.git
cd AI_ML_Knowledge_Assistant
```

Si la version agentique a été fusionnée dans main, on peut cloner cette
branche à la place. Pour un projet déjà téléchargé, se placer dans son
dossier racine (celui qui contient requirements.txt et streamlit_app.py).

### 3.2. Créer et activer l'environnement Python

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
python --version
```

Si le lanceur py est absent, utiliser `python -m venv .venv` après avoir
vérifié la version de Python. Ne pas recréer un environnement déjà fonctionnel.

### 3.3. Installer et vérifier les dépendances

```cmd
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m tests.test_environment
```

Résultat attendu : `Environnement prêt.`

Le fichier requirements.txt liste les dépendances directes. Les versions
exactes du PC de benchmark n'ayant pas été exportées, elles ne sont pas
figées. Après validation de l'installation, on peut enregistrer les
versions réellement installées avec :

```cmd
python -m pip freeze > requirements-lock.txt
```

### 3.4. Préparer Ollama

Démarrer Ollama et vérifier les modèles présents :

```cmd
ollama list
```

Télécharger uniquement les modèles manquants :

```cmd
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

Le premier sert à la génération et au raisonnement agentique ; le second
aux embeddings des PDF. Si Ollama ne répond pas et que son serveur est
arrêté, lancer `ollama serve` dans un autre terminal et le laisser ouvert.

### 3.5. Initialiser la base SQLite

```cmd
python database/init_db.py
python -m tests.test_database
```

Le script utilise database/schema.sql et database/seed.sql et crée la
base database/ai_ml.db si nécessaire. La base initiale contient :

| Table | Nombre de lignes |
| --- | ---: |
| categories | 4 |
| algorithms | 12 |
| applications | 24 |

Le script peut être relancé sans dupliquer les données initiales. Le test
vérifie l'intégrité, les relations et les agrégations.

### 3.6. Préparer l'index documentaire

Les quatre PDF sont dans le dossier documents/. L'index ChromaDB généré
(chroma_db/) est ignoré par Git. **Après un nouveau clonage, il faut donc
le créer une seule fois :**

```cmd
python app.py
```

Ce script charge les PDF, découpe le texte, calcule les embeddings et
enregistre l'index. À la fin, saisir une question lorsqu'il la demande
ou arrêter avec Ctrl+C après la fin de l'indexation.

Vérifier le nombre de passages indexés :

```cmd
python -c "from src.retriever import get_collection; print(get_collection().count())"
```

Avec le corpus et les paramètres d'origine, 205 chunks sont attendus.
Si un index correct existe déjà, ne pas le reconstruire.

## 4. Exécution de l'application

Depuis la racine du projet, avec Ollama démarré et .venv activé :

```cmd
python -m streamlit run streamlit_app.py
```

Ouvrir **http://localhost:8501**.

Sous Windows, on peut également utiliser LANCER_APP.cmd après
l'installation. Arrêter l'application avec Ctrl+C dans le terminal.

L'interface propose trois modes :

| Mode | Fonction |
| --- | --- |
| RAG classique (PDF) | RAG documentaire initial. |
| Agentic RAG (PDF seulement) | Agent avec recherche documentaire. |
| Agentic RAG (PDF + SQL + Web) | Agent utilisant les trois sources. |

Les réponses affichent les sources, les métriques et les traces des outils.
Ne pas saisir de données sensibles : les requêtes Web sont envoyées à un
service externe.

## 5. Questions de démonstration

Choisir le mode multi-sources et effacer la conversation entre les tests
indépendants. Pour tester la mémoire, conserver l'historique.

| Test | Question |
| --- | --- |
| PDF | What are the key concepts of artificial intelligence mentioned in the Elements of AI course? |
| SQL | How many algorithms are stored in our SQL catalog? |
| Web | Search the Web for recent developments in artificial intelligence and provide source URLs. |
| PDF + SQL | Explain unsupervised learning according to our PDFs and list the unsupervised algorithms in our SQL database. |
| Trois sources | Explain clustering from our PDFs, list the unsupervised algorithms in our SQL catalog and search the Web for recent clustering research. |
| Hors périmètre | What is the capital of Japan? |

Le catalogue compte 12 algorithmes. La catégorie Unsupervised Learning
contient DBSCAN, K-Means et PCA (réduction dimensionnelle). Le dernier
exemple est refusé par le mode agentique. Les résultats générés peuvent
varier et les recherches Web peuvent échouer.

## 6. Tests et évaluation comparative

Après préparation de la base et de l'index :

```cmd
python -m pytest -q tests
```

Les tests automatisés combinent des vérifications de la base et de l'index
avec des sorties LLM/Web simulées. Pour les scénarios réels :

```cmd
python -m evaluation.smoke_test
```

Ollama et Internet sont nécessaires. Vérifier les réponses et sources,
et pas uniquement les statuts.

Pour le benchmark, arrêter Streamlit et garder Ollama démarré.
Essai court sur une question PDF (les deux modes), puis benchmark complet :

```cmd
python -m evaluation.benchmark --quick --documents-only
python -m evaluation.benchmark
python -m evaluation.visualization
```

Le benchmark complet comprend 9 questions et 18 exécutions. Il peut prendre
plusieurs dizaines de minutes. Les résultats CSV, les traces JSONL et les
graphiques PNG sont générés dans evaluation/results/. Les notes qualitatives
sont complétées après examen des réponses et des preuves.

Pour visualiser les résultats de l'exécution finale du 30 décembre 2026
(si ce dossier est présent dans le dépôt) :

```cmd
python -m evaluation.visualization --run "evaluation\results\20261230_180823_987608"
```

Consulter ANALYSE_COMPARATIVE.md dans le dossier des résultats pour les
performances mesurées, les notes, leurs justifications et les limites.

## 7. Structure du projet

```text
AI_ML_Knowledge_Assistant/
├── documents/           # Corpus PDF
├── src/                 # Pipeline RAG et retriever
├── agentic/             # Agent, outils, guardrails et métriques
├── database/
│   ├── schema.sql       # Création des tables
│   ├── seed.sql         # Alimentation
│   ├── init_db.py       # Initialisation
│   └── ai_ml.db         # Base SQLite, créée si absente
├── chroma_db/           # Index local généré, ignoré par Git
├── evaluation/          # Benchmark, tests réels et graphiques
├── tests/               # Tests automatisés
├── app.py               # Indexation du corpus
├── streamlit_app.py     # Interface principale
├── LANCER_APP.cmd       # Lancement Windows
├── requirements.txt
└── README.md
```

## 8. Dépannage et limites

| Problème | Solution |
| --- | --- |
| ModuleNotFoundError | Activer .venv, puis réinstaller requirements.txt avec le Python de cet environnement. |
| Ollama inaccessible | Démarrer Ollama et vérifier ollama list. |
| Collection ChromaDB absente | Vérifier les PDF et lancer python app.py. |
| Base SQL introuvable | Lancer python database/init_db.py. |
| Génération lente | Consulter ollama ps ; la vitesse dépend du matériel. |

Pour le benchmark et l'interface, le modèle par défaut est llama3.1:8b et le
contexte par défaut est de 4096 tokens. Pour sélectionner un autre modèle
déjà installé, définir `set AI_ML_MODEL=nom_du_modele` dans CMD. Revenir au
modèle par défaut avec `set AI_ML_MODEL=`. Garder la même configuration
pour comparer les modes.

Le SQL est limité à la lecture seule ; les questions complexes sont
transformées dynamiquement en SQL, et les comptages simples reconnus peuvent
utiliser des requêtes déterministes. Le graphe limite les recherches à 4,
avec au maximum une relance de Reflection. La fiabilité des réponses et des
citations n'est pas garantie : les erreurs et réponses partielles observées
sont conservées dans les résultats et l'analyse comparative.
