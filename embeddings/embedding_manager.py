import json
from typing import Any

from database.db_manager import (
    get_unembedded_chunks,
    get_chunks_with_embeddings,
    save_embeddings,
)
from vector_store.chroma_manager import store_embeddings


# Keep this identical to the SentenceTransformer model used by the app.
MODEL_NAME = "all-MiniLM-L6-v2"


def generate_embeddings_for_file(file_hash: str, model: Any) -> int:
    """
    Generate missing embeddings for one PDF, save them in SQLite,
    and synchronize all of that PDF's saved embeddings to ChromaDB.

    Returning the number newly saved in SQLite preserves the existing
    function behaviour expected by app.py.
    """

    # 1. Fetch only chunks that do not yet have an SQLite embedding.
    chunks = get_unembedded_chunks(file_hash)
    saved_count = 0

    if chunks:
        # Ignore blank chunks: embedding an empty string adds little value
        # and may create noisy retrieval results.
        valid_chunks = [
            chunk for chunk in chunks
            if isinstance(chunk["text"], str) and chunk["text"].strip()
        ]

        if valid_chunks:
            texts = [chunk["text"] for chunk in valid_chunks]

            # 2. Encode the batch in one model call (faster than one call/chunk).
            vectors = model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

            if len(vectors) != len(valid_chunks):
                raise RuntimeError(
                    "Embedding count does not match the number of input chunks."
                )

            # 3. Pair each vector with its SQLite chunk ID.
            embedding_records = [
                (int(chunk["id"]), vector)
                for chunk, vector in zip(valid_chunks, vectors)
            ]

            # 4. Persist embeddings in SQLite first.
            saved_count = save_embeddings(embedding_records, MODEL_NAME)

    # 5. Read all saved embeddings for this PDF, not just newly generated ones.
    # This makes retries repair a failed/partial ChromaDB synchronization.
    all_chunks = get_chunks_with_embeddings(file_hash)

    if not all_chunks:
        return saved_count

    chunk_ids = []
    texts = []
    vectors = []
    metadatas = []

    for chunk in all_chunks:
        text = chunk["text"]
        embedding_json = chunk["embedding"]

        if not isinstance(text, str) or not text.strip() or not embedding_json:
            continue

        try:
            vector = json.loads(embedding_json)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Stored embedding for chunk {chunk['id']} is invalid JSON."
            ) from error
        if not isinstance(vector, list) or not vector:
            raise ValueError(f"Stored embedding for chunk {chunk['id']} is empty.")

        chunk_ids.append(str(chunk["id"]))
        texts.append(text)
        vectors.append(vector)
        metadatas.append(
            {
                "document_id": int(chunk["document_id"]),
                "page_number": int(chunk["page_number"]),
                "file_hash": str(file_hash),
                "model_name": str(chunk["model_name"] or MODEL_NAME),
            }
        )

    if chunk_ids:
        # 6. Upsert is idempotent: existing IDs are updated, not duplicated.
        store_embeddings(chunk_ids, vectors, texts, metadatas)

    return saved_count
