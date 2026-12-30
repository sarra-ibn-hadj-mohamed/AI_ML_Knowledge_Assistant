# Rapport — Mini-projet Agentic IA
**Projet : AI & ML Knowledge Assistant** — Sarra Ibn Hadj Mohamed

> Trame à compléter après les exécutions. Aucun résultat final n'est supposé.

## 1. Problématique et objectif
Expliquer les limites du RAG documentaire initial, notamment T2 et T3, puis le besoin
de sélectionner et combiner PDF, catalogue SQL et Web.

## 2. Architecture et justification
Reprendre le schéma Mermaid du README. Justifier Single Agent (trois outils,
faible complexité, un état partagé). Décrire les nœuds plan (sélection groupée), search (boucle bornée sans replanification), draft et reflection (une relance maximale).

## 3. Implémentation
Présenter les trois sources, la base pédagogique (4/12/24), les protections SQL,
les instructions de décision, la mémoire, la Reflection, les limites de recherche
et l'interface. Identifier les fonctions/fichiers du README.

## 4. Tests fonctionnels
Insérer les sorties réelles de evaluation/results/smoke_*.jsonl et les captures de l'interface :
PDF seul, SQL seul, Web seul, deux sources, trois sources, recherche sans résultat,
question hors périmètre, mémoire et tests d'erreurs. Indiquer ce qui est simulé.

## 5. Analyse comparative
Insérer les tableaux issus de summary.csv, graphiques PNG et quelques exemples de
réponses vérifiées. Comparer à sources identiques T1–T5, puis comparer l'apport
SQL/Web M1–M4. Documenter modèle, machine, top-k, température, contexte, ordre,
contexte (4096 par défaut), temps, tokens, appels LLM, exactitude, qualité, pertinence et hallucinations.
Justifier chaque note avec des éléments de preuve. Signaler les échecs.

## 6. Analyse critique
Analyser les compromis : qualité vs latence/tokens, qualité réelle des citations,
extraits Web, erreurs de génération SQL, limites de la mémoire et de la Reflection.
Différencier données pédagogiques du catalogue et informations issues du Web.
Aucun bonus n'est revendiqué sans implémentation.

## 7. Conclusion et perspectives
Synthétiser les apports réellement mesurés, les limites et les améliorations
possibles (reranking, validation des citations, tests répétés).
