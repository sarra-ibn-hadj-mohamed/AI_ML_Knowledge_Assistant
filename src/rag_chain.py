
import ollama

# Modèle LLM utilisé pour générer les réponses
LLM_MODEL = "llama3.1:8b"

# Réponse utilisée lorsque le corpus ne contient pas l'information
REFUS_MESSAGE = (
    "Je ne trouve pas suffisamment d'informations dans les "
    "documents fournis pour répondre à cette question."
)

# Template du prompt RAG
PROMPT_TEMPLATE = """
Tu es un assistant documentaire spécialisé en Intelligence
Artificielle et Machine Learning.

Ta tâche est de répondre à la question de l'utilisateur en utilisant
UNIQUEMENT les informations présentes dans le CONTEXTE fourni.

RÈGLES OBLIGATOIRES :
1. Réponds uniquement avec les informations explicitement présentes
   dans le contexte.
2. Ne complète jamais les informations manquantes avec tes
   connaissances générales.
3. Ne transforme pas un objectif pédagogique, un exemple ou une
   caractéristique en définition.
4. Ne présente jamais une déduction comme un fait du document.
5. Si le contexte ne contient pas directement la réponse, réponds
   exactement :
   "Je ne trouve pas suffisamment d'informations dans les
   documents fournis pour répondre à cette question."
6. Cite uniquement les documents et les pages qui soutiennent
   réellement ta réponse.
7. Donne une réponse claire et concise.

CONTEXTE :
{context}

QUESTION :
{question}

RÉPONSE :
"""


def build_context(chunks):
    """
    Construit le contexte à partir des chunks récupérés.
    Chaque passage contient sa source et son numéro de page.
    """

    context_parts = []

    for index, chunk in enumerate(chunks, start=1):
        source = chunk["metadata"]["source"]
        page = chunk["metadata"]["page"]
        content = chunk["content"]

        passage = (
            f"[Passage {index} | Source : {source} | Page : {page}]\n"
            f"{content}"
        )

        context_parts.append(passage)

    return "\n\n".join(context_parts)


def generate_answer(question, chunks):
    """
    Génère une réponse à partir des passages récupérés
    en utilisant le modèle llama3.1:8b.
    Retourne la réponse et les sources des passages récupérés.
    """

    # Vérifier si des chunks ont été récupérés
    if not chunks:
        return REFUS_MESSAGE, []

    # Étape 1 : Construire le contexte
    context = build_context(chunks)

    # Étape 2 : Construire le prompt final
    prompt = PROMPT_TEMPLATE.format(
        context=context,
        question=question
    )

    # Étape 3 : Envoyer le prompt au LLM
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0
        }
    )

    answer = response["message"]["content"].strip()

    # Étape 4 : Récupérer les sources des passages
    sources = []

    for chunk in chunks:
        source_info = {
            "document": chunk["metadata"]["source"],
            "page": chunk["metadata"]["page"]
        }

        # Éviter les sources en double
        if source_info not in sources:
            sources.append(source_info)

    return answer, sources
