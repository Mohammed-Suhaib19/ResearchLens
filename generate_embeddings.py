"""Backfill missing SQLite embeddings and synchronize ChromaDB vectors."""

from sentence_transformers import SentenceTransformer

from database.db_manager import get_all_documents, initialize_database
from embeddings.embedding_manager import generate_embeddings_for_file


MODEL_NAME = "all-MiniLM-L6-v2"


def main():
    initialize_database()
    documents = get_all_documents()
    if not documents:
        print("No research papers are available.")
        return

    model = SentenceTransformer(MODEL_NAME)
    for document in documents:
        title = document["title"] or document["original_name"] or "Unknown paper"
        try:
            saved = generate_embeddings_for_file(document["file_hash"], model)
            print(f"{title}: saved {saved} embeddings and synchronized vectors.")
        except Exception as error:
            print(f"{title}: processing failed ({type(error).__name__}: {error}).")


if __name__ == "__main__":
    main()
