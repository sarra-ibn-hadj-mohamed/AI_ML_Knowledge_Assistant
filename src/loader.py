
from pathlib import Path
import pymupdf

import re
# Chemin du dossier contenant les documents PDF
PROJECT_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_DIR / "documents"

#fonction pour charger les documents PDF du dossier documents
def load_documents():
    """
    Charge les fichiers PDF du dossier documents.
    Retourne une liste contenant les informations et le texte de chaque document.
    """
    documents = []

    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    for pdf_path in pdf_files:
        pdf = pymupdf.open(pdf_path)

        pages_text = []

        for page_number, page in enumerate(pdf, start=1):
            raw_text = page.get_text("text")
            text = clean_text(raw_text)

            pages_text.append({
                "page": page_number,
                "text": text
            })

        documents.append({
            "name": pdf_path.name,
            "path": str(pdf_path),
            "pages": len(pdf),
            "pages_text": pages_text
        })

        pdf.close()

    return documents

#fonction pour afficher les documents chargés
def display_documents(documents):
    """
    Affiche la liste des documents chargés.
    """
    print("\n========== DOCUMENTS CHARGÉS ==========")

    if not documents:
        print("Aucun fichier PDF trouvé dans le dossier documents.")
        return

    for index, document in enumerate(documents, start=1):
        print(f"\nDocument {index}")
        print(f"Nom       : {document['name']}")
        print(f"Pages     : {document['pages']}")
        print(f"Statut    : Chargé avec succès")

    print("\n=======================================")
    print(f"Total des documents : {len(documents)}")


#fonction pour vérifier la qualité du texte extrait des PDF
def verify_extracted_text(documents):
    """
    Vérifie la qualité du texte extrait des PDF.
    """
    print("\n========== VÉRIFICATION DU TEXTE ==========")

    for document in documents:
        print(f"\nDocument : {document['name']}")

        empty_pages = 0
        total_characters = 0

        for page in document["pages_text"]:
            text = page["text"].strip()

            if not text:
                empty_pages += 1

            total_characters += len(text)

        print(f"Nombre de pages : {document['pages']}")
        print(f"Caractères extraits : {total_characters}")
        print(f"Pages vides : {empty_pages}")

        # Afficher un extrait de la première page
        first_page = document["pages_text"][0]["text"]

        print("\nExtrait du texte :")
        print(first_page[:500])

    print("\n==========================================")


#cette fonction nettoie le texte extrait des PDF sans supprimer les informations utiles
def clean_text(text):
    """
    Nettoie le texte extrait des PDF sans supprimer les informations utiles.
    """

    # Remplacer quelques caractères typographiques
    text = text.replace("\ufb01", "fi")
    text = text.replace("\ufb02", "fl")
    text = text.replace("\u00ad", "")

    # Recoller les mots coupés à la fin d'une ligne
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)

    # Réduire les espaces et tabulations multiples
    text = re.sub(r"[ \t]+", " ", text)

    # Réduire les lignes vides excessives
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()