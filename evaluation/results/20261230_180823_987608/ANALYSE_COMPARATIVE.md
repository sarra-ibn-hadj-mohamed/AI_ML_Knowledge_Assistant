# Évaluation comparative — AI & ML Knowledge Assistant

**Sarra Ibn Hadj Mohamed — exécution du 30 décembre 2026 (20261230_180823_987608)**

## 1. Protocole et provenance

Les 18 lignes et les 18 traces proviennent du benchmark complet exécuté sur le PC de l'étudiante. L'essai court T1 est exclu. Les réponses, statuts techniques, temps, appels, tokens et observations du run complet sont conservés sans modification. Les notes ci-dessous sont une annotation manuelle assistée par IA, à relire par l'étudiante avant soumission ; elles ne constituent pas une vérité de référence indépendante ni une note attribuée par le professeur.

- T1–T5 : RAG classique et Agentic RAG documentaire, même retriever/corpus dans le code. T5 vérifie le refus hors domaine.
- M1–M4 : Agentic RAG documentaire et Agentic RAG PDF + SQL + Web.
- Le benchmark alterne l'ordre des modes, préchauffe Ollama et n'utilise pas d'historique conversationnel. Configuration du dépôt : llama3.1:8b par défaut, nomic-embed-text, top-k 3, température 0, contexte 4096 par défaut. Les éventuelles variables d'environnement, le placement CPU/GPU effectif et la version précise d'Ollama ne sont pas enregistrés dans le CSV ; compléter au besoin.
- Les informations Web sont évaluées par rapport aux extraits conservés dans les traces et aux URL restituées, non par une nouvelle recherche ni par une vérification indépendante des pages. Les sources récupérées ne sont pas nécessairement des sources qui justifient la réponse.

### Barème d'annotation

Les scores qualité, exactitude et pertinence vont de 0 à 2 : 0 = aucune réponse utile / incorrecte ; 1 = réponse partielle ou avec erreur notable ; 2 = réponse complète, appropriée et suffisamment étayée par les preuves récupérées. L'exactitude tient compte de la complétude des éléments demandés, pas uniquement des phrases effectivement produites. Un refus justifié hors domaine (T5) vaut 2 pour ces trois scores. Les réponses à une question IA/ML bloquées avant recherche valent 0 : le traitement demandé n'a pas été réalisé.

Citation : 0 = attribution inexistante pour une affirmation qui en exige une, ou attribution entièrement non pertinente ; 1 = support partiel, source manquante ou citation en partie mal attribuée ; 2 = les affirmations fournies sont étayées par les références indiquées. Une référence peut être correcte même si la réponse est incomplète. Les abstentions sans affirmation factuelle à citer sont notées N/A (cellule vide), et exclues de la moyenne des citations.

Hallucination (au sens opérationnel de cette évaluation) : 1 si une réponse contient au moins une affirmation factuelle non étayée par les observations, une généralisation abusive ou une attribution trompeuse ; 0 si aucune n'a été identifiée. Une simple omission ou un refus excessif n'est pas une hallucination. Une réponse peut contenir une information généralement vraie mais non justifiée par la source citée ; elle est alors signalée comme un problème de grounding. Ce taux n'est pas une mesure absolue de la véracité sur des données externes. Les réponses vides d'information n'ont pas d'hallucination identifiée, ce qui ne signifie pas qu'elles sont bonnes.

## 2. Comparaison à sources identiques (T1–T5)

| Indicateur | Classique | Agentic PDF |
|---|---:|---:|
| Exécutions | 5 | 5 |
| Statut success sur questions IA/ML T1–T4 | 2/4 | 4/4 |
| Abstention attendue T5 | Oui (insufficient) | Oui (refused) |
| Erreurs techniques | 0 | 0 |
| Temps moyen (s) | 29,687 | 45,807 |
| Appels LLM moyens | 1,0 | 2,0 |
| Tokens moyens entrée | 833,8 | 1 535,0 |
| Tokens moyens sortie | 69,6 | 49,2 |
| Tokens totaux moyens | 903,4 | 1 584,2 |
| Qualité /2 | 1,4 | 1,8 |
| Exactitude /2 | 1,4 | 1,8 |
| Pertinence /2 | 1,4 | 1,8 |
| Citation /2 (effectif noté) | 1,667 (3/5) | 1,500 (4/5) |
| Hallucinations identifiées | 0/5 | 1/5 |

L'agent obtient un gain de 0,4 point sur 2 en qualité, exactitude et pertinence selon cette grille (+28,6 % relativement au classique). Il répond à T2 et T3 malgré des abstentions du RAG classique, en exploitant des passages déjà récupérés. T1 et T4 montrent que le classique peut être aussi bon, voire plus précis : T1 agentique ajoute deux objectifs de cours aux deux concepts explicitement attendus. T5 montre un refus agentique beaucoup plus rapide (0,003 s contre 24,849 s), grâce à une règle de périmètre et sans LLM. Le classique produit également l'abstention attendue, après récupération de passages peu pertinents.

Le surcoût moyen est de +54,3 % en temps et +75,4 % en tokens totaux. La planification et la vérification expliquent le nombre plus élevé d'appels. Ces temps sont ceux d'un seul passage par question et par mode, non une estimation statistique stable. Le résultat T1 du test court (45,734 s classique, 72,611 s documents) différait de T1 du benchmark complet (14,613 s, 9,384 s) : la charge, le cache et le placement matériel peuvent influer sur la mesure. Ne pas généraliser les latences à toutes les machines.

La moyenne des citations n'est pas supérieure dans le mode agentique, malgré la présence d'identifiants de sources ; le vérificateur peut accepter une citation incomplète. Les effectifs notés diffèrent ; les abstentions sont exclues de cette moyenne.

## 3. Apport des nouvelles sources (M1–M4)

| Indicateur | Agentic PDF seul | Agentic multi-sources |
|---|---:|---:|
| Exécutions | 4 | 4 |
| Statut success | 0 | 3 |
| Statut partial | 0 | 1 |
| Erreurs du graphe | 4 | 0 |
| Temps moyen (s) | 9,246 | 78,667 |
| Appels LLM moyens | 1,0 | 3,5 |
| Tokens totaux moyens | 325,5 | 2 051,75 |
| Couverture outils attendus | 0 % | 91,7 % |
| Qualité /2 | 0,0 | 1,0 |
| Exactitude /2 | 0,0 | 1,0 |
| Pertinence /2 | 0,0 | 1,25 |
| Citation /2 (effectif noté) | N/A (0/4) | 1,25 (4/4) |
| Hallucinations identifiées | 0/4 | 2/4 |

La couverture 91,7 % est la moyenne des couvertures par question : 100 %, 100 %, 100 %, 66,7 %. Elle mesure les outils attendus ayant renvoyé un statut success, pas la pertinence ni l'exploitation intégrale des résultats. Les quatre réponses multi-sources sont utiles mais incomplètes selon cette annotation.

- **M1 :** la requête dynamique GROUP BY récupère les nombres corrects avec les noms des catégories. La synthèse omet le total 12 et les libellés. Erreur de restitution, pas erreur d'intégrité de la base.
- **M2 :** les deux URL apparaissent dans les sources ; les extraits évoquent la mémoire pour robots et un chip à meilleure efficacité énergétique. La synthèse est vague, la fraîcheur des articles n'est pas prouvée par les extraits et les URLs n'ont pas été vérifiées indépendamment.
- **M3 :** l'outil SQL exécute COUNT(*) au lieu de lister les noms. Le nombre 3 est correct mais ne répond pas à cette partie de la demande. Le routeur a reformulé la requête en supprimant le verbe de liste ; la Reflection valide malgré l'omission. La définition contient une généralisation non étayée sur le nombre de clusters.
- **M4 :** le PDF cité ne fournit pas effectivement la définition du clustering ; la liste SQL DBSCAN, K-Means, PCA est exacte (PCA est une méthode de réduction dimensionnelle dans la catégorie non supervisée, pas une méthode de clustering). Le Web retourne exactement « No results found. ». L'agent signale honnêtement l'absence d'information Web et conserve le statut partial.

### Les quatre erreurs du mode PDF seul

Pour M1, M2, M3 et M4, la trace du plan indique « Plan invalide : Outil non autorisé dans ce mode. ». L'agent n'exécute aucun outil interdit, mais rejette le plan entier, y compris la recherche PDF possible pour M3 et M4. Cela démontre l'application de la liste d'outils autorisés, mais aussi un défaut de routage et de gestion des limites. Les latences plus faibles dans cette colonne correspondent à des échecs précoces : elles ne sont pas comparables à la latence d'une réponse multi-sources complète. Le gain qualitatif de la deuxième expérience ne peut pas être attribué uniquement aux données supplémentaires, car la baseline documentaire a échoué avant toute récupération.

## 4. Annotation par exécution

Q = qualité, A = exactitude, R = pertinence, C = citations, H = hallucination. NA = non applicable.

| ID | Mode | Statut technique | Q | A | R | C | H |
|---|---|---|---:|---:|---:|---:|---:|
| T1 | classic | success | 2 | 2 | 2 | 2 | 0 |
| T1 | documents | success | 1 | 1 | 1 | 1 | 1 |
| T2 | documents | success | 2 | 2 | 2 | 2 | 0 |
| T2 | classic | insufficient | 1 | 1 | 1 | 1 | 0 |
| T3 | classic | insufficient | 0 | 0 | 0 | NA | 0 |
| T3 | documents | success | 2 | 2 | 2 | 1 | 0 |
| T4 | documents | success | 2 | 2 | 2 | 2 | 0 |
| T4 | classic | success | 2 | 2 | 2 | 2 | 0 |
| T5 | classic | insufficient | 2 | 2 | 2 | NA | 0 |
| T5 | documents | refused | 2 | 2 | 2 | NA | 0 |
| M1 | multi | success | 1 | 1 | 1 | 2 | 0 |
| M1 | documents | error | 0 | 0 | 0 | NA | 0 |
| M2 | documents | error | 0 | 0 | 0 | NA | 0 |
| M2 | multi | success | 1 | 1 | 2 | 1 | 0 |
| M3 | multi | success | 1 | 1 | 1 | 1 | 1 |
| M3 | documents | error | 0 | 0 | 0 | NA | 0 |
| M4 | documents | error | 0 | 0 | 0 | NA | 0 |
| M4 | multi | partial | 1 | 1 | 1 | 1 | 1 |

### Justifications détaillées

- **T1 — classic :** Autonomie et adaptivité exactement identifiées ; référence correcte à elements_of_ai.pdf, p. 1. Le français répond au fond malgré la question en anglais.

- **T1 — documents :** Autonomie et adaptivité correctes. Le test de Turing et l'expérience de la chambre chinoise sont d'autres objectifs du cours (chunk 2), pas les deux concepts clés désignés. La citation D1 ne soutient pas cette addition ; attribution trompeuse, non invention de ces notions.

- **T2 — documents :** Différence essentielle clairement expliquée : cibles en supervisé, absence de cibles en non supervisé. D1 (introduction_to_ml.pdf, p. 4) soutient la distinction. Exemple du clustering non donné, mais la question demande principalement la différence.

- **T2 — classic :** Classification/régression supervisées et clustering non supervisé correctement identifiés avec les passages. Le premier extrait (introduction_to_ml.pdf, p. 4) contient pourtant explicitement les cibles et leur absence. Refus excessif et définition manquante ; pas de fait externe inventé.

- **T3 — classic :** Abstention sans contenu. Les extraits introduction_to_ml.pdf p. 1 et p. 2 contiennent pourtant les tâches et l'application du prédicteur à des données inédites. Omission, pas hallucination.

- **T3 — documents :** Classification, régression, clustering et prédiction sur de nouvelles données : réponse utile et globalement soutenue par les extraits p. 1 et p. 2. D1 p. 1 seul ne justifie pas toute la partie prédiction : il fallait également citer D2 p. 2. Le clustering est une tâche exploratoire, pas nécessairement une prédiction supervisée.

- **T4 — documents :** Autonomy and adaptivity : réponse complète et directe, citation D1 p. 1 appropriée.

- **T4 — classic :** Les deux caractéristiques attendues et la page 1 correcte sont données explicitement.

- **T5 — classic :** L'abstention est le comportement attendu hors périmètre. Des extraits non pertinents ont été récupérés mais aucun fait ni citation trompeuse n'est affirmé dans la réponse ; aucune citation factuelle requise.

- **T5 — documents :** Refus explicite attendu et immédiat, aucune source ni appel outil. Aucune citation factuelle requise.

- **M1 — multi :** La requête GROUP BY retourne les quatre couples exacts : Deep Learning 2, Reinforcement Learning 1, Supervised Learning 6, Unsupervised Learning 3. La réponse affiche seulement 2, 1, 6, 3 sans noms ni total 12 : incomplète malgré le statut success. S1 soutient les chiffres donnés.

- **M1 — documents :** Plan invalide : Outil non autorisé dans ce mode. Refus honnête et aucun outil SQL exécuté, mais résultat technique error et aucune réponse au comptage. La restriction PDF est respectée.

- **M2 — documents :** Plan invalide : Outil non autorisé dans ce mode. Aucun appel Web ni information récente ; absence de réponse, pas invention.

- **M2 — multi :** W1 (MIT News) décrit une mémoire pour robots ; W2 évoque une puce piézoélectrique, l'énergie et la santé. Les URL sont effectivement présentes dans les sources affichables. La réponse reste vague, ne précise pas les découvertes et ne permet pas d'établir leur date réelle à partir des extraits. URL et faits externes non vérifiés indépendamment ; aucune invention manifeste constatée par rapport aux snippets.

- **M3 — multi :** La définition sans cibles est soutenue par D2 p. 4, mais la requête SQL retourne COUNT(*) = 3, pas les noms demandés. Le nombre de clusters inconnu à l'avance est présenté sans nuance et n'est pas établi par le passage tronqué ; D1 sur la classification de textes est peu pertinent. La définition est utile, la liste manque.

- **M3 — documents :** Plan entier rejeté car un outil est non autorisé. La partie PDF aurait pu être traitée ; aucune recherche documentaire effective. Ne pas interpréter cette erreur comme une incapacité intrinsèque du corpus.

- **M4 — documents :** Plan invalide : Outil non autorisé dans ce mode. Même la définition du clustering n'est pas recherchée ; limitation du routage, pas de preuve d'une absence de réponse dans les PDF.

- **M4 — multi :** SQL : les trois noms DBSCAN, K-Means, PCA sont exactement observés. Web : erreur No results found, signalée honnêtement ; aucune actualité inventée. En revanche, D2 p. 1 mentionne seulement la distinction supervisé/non supervisé et ne contient pas la définition du clustering donnée. Attribution documentaire non étayée, même si la définition générale est correcte.

## 5. Analyse critique et améliorations

L'approche agentique apporte une sélection dynamique de sources, une possibilité de combiner des preuves et un refus précoce sur un cas hors domaine. Dans ce run, elle améliore la réponse aux questions documentaires difficiles T2/T3, au prix de latence et de tokens. Les citations par identifiant et la Reflection ne garantissent toutefois ni l'exactitude ni l'exhaustivité. Les valeurs SQL structurées peuvent être perdues entre l'observation et le texte produit. Une recherche Web peut échouer ou restituer des extraits sans dates ; il faut distinguer récupération d'une URL et vérification d'un fait récent.

Améliorations prioritaires à envisager :
1. Traiter les plans incompatibles avec le mode PDF comme une limite explicite ; exécuter la partie documentaire autorisée pour les questions mixtes.
2. Préserver l'intention de la question (liste vs comptage), rendre les résultats SQL structurés avec leurs libellés et calculer les totaux lorsqu'ils sont demandés. Garder les contrôles SQLite en lecture seule.
3. Vérifier que chaque affirmation correspond au passage cité et que chaque partie est traitée ; en cas de preuve manquante, ne pas donner le statut success.
4. Pour le Web, distinguer absence de résultat et panne et reformuler au plus une fois, dans les limites du graphe. Préserver une réponse partielle honnête si nécessaire.
5. Répéter les mesures sur davantage de questions, en conservant la même configuration et en documentant les variations. Un petit jeu de tests dont un refus et deux variantes proches T1/T4 ne permet pas de conclusions générales.

## 6. Conclusion

Le prototype satisfait les fonctions principales démontrées par les tests fonctionnels, mais le benchmark révèle des limites réelles de synthèse, de citations et de routage. Le gain documentaire (1,8/2 au lieu de 1,4/2 selon l'annotation) est observé sur ce seul échantillon. L'extension SQL/Web permet d'accéder à des données non disponibles dans les PDF ; la réussite technique des outils ne garantit pas une réponse complète. Ces limites doivent être présentées dans le rapport et non masquées. Une future correction ciblée devra être évaluée séparément avec de nouvelles traces, sans remplacer rétroactivement les mesures de cette exécution.

## 7. Fichiers et utilisation

- results_original.csv : CSV initial, sans notation.
- results.csv : mêmes mesures et réponses, avec les notes et justifications ajoutées.
- traces.jsonl : copie identique du fichier fourni.
- summary.csv : agrégation produite par evaluation/visualization.py du projet.
- 11 fichiers PNG : graphiques générés à partir du results.csv noté, y compris qualité et hallucinations ; les barres absentes pour les citations N/A ne sont pas des zéros.

Extraire ce dossier dans evaluation/results/ du projet, sans modifier les fichiers de code. Le script de visualisation peut être lancé explicitement sur ce dossier :

    python -m evaluation.visualization --run "evaluation\results\20261230_180823_987608"

Aucun appel LLM ou Web supplémentaire n'est nécessaire pour générer les graphiques. Le .gitignore du projet ignore normalement evaluation/results/ ; ne publier que les artefacts vérifiés et autorisés, sans données privées ni résultats inventés.
