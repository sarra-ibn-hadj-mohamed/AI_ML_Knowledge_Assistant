
import ollama

EMBEDDING_MODEL = "nomic-embed-text"
BATCH_SIZE = 32


def generate_embeddings(chunks):
    """
    Transforme les contenus des chunks en vecteurs numériques
    avec le modèle nomic-embed-text.
    """

    texts = [chunk["content"] for chunk in chunks]
    all_embeddings = []

    # Traiter les chunks par lots
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=batch
        )

        batch_embeddings = response.embeddings
        all_embeddings.extend(batch_embeddings)

    # Mesurer la dimension réelle du vecteur
    dimension = len(all_embeddings[0]) if all_embeddings else 0

    print("\n========== EMBEDDINGS ==========")
    print("Modèle utilisé :", EMBEDDING_MODEL)
    print("Nombre de vecteurs générés :", len(all_embeddings))
    print("Dimension des vecteurs :", dimension)
    print("================================")

    return all_embeddings, dimension

