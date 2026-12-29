import math
import os
from pathlib import Path
from typing import Any, Sequence

import chromadb


# Persistent local vector database directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.getenv("RESEARCHLENS_DATA_DIR", str(PROJECT_ROOT))).expanduser()
CHROMA_PATH = str(DATA_ROOT / "database" / "chroma_db")
COLLECTION_NAME = "researchlens_chunks"

Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def store_embeddings(
    chunk_ids: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    texts: Sequence[str],
    metadatas: Sequence[dict[str, Any]],
    batch_size: int = 256,
) -> int:
    """
    Insert or update vectors in ChromaDB in batches.

    ChromaDB upsert makes this safe to call again after an interrupted
    upload: the same chunk ID is updated instead of stored twice.
    """

    lengths = {
        len(chunk_ids),
        len(embeddings),
        len(texts),
        len(metadatas),
    }
    if len(lengths) != 1:
        raise ValueError(
            "chunk_ids, embeddings, texts, and metadatas must have equal lengths."
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    if not chunk_ids:
        return 0

    for start in range(0, len(chunk_ids), batch_size):
        end = start + batch_size

        batch_ids = [str(value) for value in chunk_ids[start:end]]
        batch_vectors = [
            [float(value) for value in vector]
            for vector in embeddings[start:end]
        ]
        if any(
            not vector or any(not math.isfinite(value) for value in vector)
            for vector in batch_vectors
        ):
            raise ValueError("Embeddings must contain finite numeric values.")
        batch_texts = [str(value) for value in texts[start:end]]
        batch_metadatas = list(metadatas[start:end])

        # ChromaDB requires each vector in a collection to have the same
        # dimensionality. Its upsert call will raise if dimensions differ.
        collection.upsert(
            ids=batch_ids,
            embeddings=batch_vectors,
            documents=batch_texts,
            metadatas=batch_metadatas,
        )

    return len(chunk_ids)


def search_embeddings(query_embedding, top_k: int = 5, document_ids=None):
    """Return nearest chunks, or None when the collection is empty."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    where = None
    if document_ids is not None:
        ids = sorted({int(value) for value in document_ids})
        if not ids:
            return None
        where = {"document_id": {"$in": ids}}

    total_vectors = collection.count()
    if total_vectors == 0:
        return None

    # Accept either a NumPy vector or a regular Python list.
    if hasattr(query_embedding, "tolist"):
        query_vector = query_embedding.tolist()
    else:
        query_vector = list(query_embedding)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, total_vectors),
        include=["documents", "metadatas", "distances"],
        where=where,
    )

    return results



def count_embeddings_for_file(file_hash: str) -> int:
    """Count vectors indexed for one PDF using its SHA-256 file hash."""
    result = collection.get(
        where={"file_hash": str(file_hash)},
        include=["metadatas"],
    )
    return len(result.get("ids", []))


def get_vector_count() -> int:
    """Return the total number of ChromaDB vectors."""
    return int(collection.count())
