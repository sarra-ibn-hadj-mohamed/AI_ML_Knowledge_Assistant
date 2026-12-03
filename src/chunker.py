
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Paramètres du découpage
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def create_chunks(documents):
    """
    Découpe le texte des documents en chunks
    et associe des métadonnées à chaque chunk.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for document in documents:
        for page in document["pages_text"]:

            text = page["text"].strip()

            if not text:
                continue

            page_chunks = splitter.split_text(text)

            for index, chunk_text in enumerate(page_chunks, start=1):
                chunk = {
                    "content": chunk_text,
                    "metadata": {
                        "chunk_id": (
                            f"{document['name']}_"
                            f"page{page['page']}_chunk{index}"
                        ),
                        "source": document["name"],
                        "page": page["page"]
                    }
                }

                chunks.append(chunk)

    return chunks


def display_chunks(chunks, number=2):
    """
    Affiche quelques chunks avec leur contenu
    et leurs métadonnées.
    """

    print("\n========== CHUNKS GÉNÉRÉS ==========")
    print(f"Nombre total de chunks : {len(chunks)}")

    for chunk in chunks[:number]:
        print("\n-----------------------------------")
        print("Identifiant :", chunk["metadata"]["chunk_id"])
        print("Source      :", chunk["metadata"]["source"])
        print("Page        :", chunk["metadata"]["page"])
        print("\nContenu :")
        print(chunk["content"])

    print("\n===================================")
