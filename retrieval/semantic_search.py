from database.db_manager import get_documents_by_ids
from vector_store.chroma_manager import search_embeddings


def semantic_search(query, model, top_k=5, document_ids=None):
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not isinstance(query, str) or not query.strip():
        return []

    query_embedding = model.encode(
        query.strip(), convert_to_numpy=True, show_progress_bar=False
    )
    chroma_results = search_embeddings(
        query_embedding, top_k=top_k, document_ids=document_ids
    )
    if not chroma_results:
        return []

    ids = (chroma_results.get("ids") or [[]])[0]
    texts = (chroma_results.get("documents") or [[]])[0]
    metadatas = (chroma_results.get("metadatas") or [[]])[0]
    distances = (chroma_results.get("distances") or [[]])[0]

    found_ids = {
        int(metadata["document_id"])
        for metadata in metadatas
        if isinstance(metadata, dict) and metadata.get("document_id") is not None
    }
    paper_lookup = {
        int(document["id"]): document
        for document in get_documents_by_ids(found_ids)
    }

    results = []
    for chunk_id, text, metadata, distance in zip(ids, texts, metadatas, distances):
        if not isinstance(metadata, dict) or not isinstance(text, str) or not text.strip():
            continue
        try:
            document_id = int(metadata["document_id"])
            page_number = int(metadata["page_number"])
            distance = float(distance)
        except (KeyError, TypeError, ValueError):
            continue
        paper = paper_lookup.get(document_id)
        if paper is None:
            continue
        results.append({
            "chunk_id": int(chunk_id),
            "document_id": document_id,
            "page_number": page_number,
            "text": text,
            "title": paper["title"] or paper["original_name"],
            "filename": paper["original_name"],
            "score": 1.0 - distance,
        })
    return results
