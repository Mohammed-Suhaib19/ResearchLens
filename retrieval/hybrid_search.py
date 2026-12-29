from retrieval.bm25_search import bm25_search
from retrieval.semantic_search import semantic_search


def hybrid_search(query, model, top_k=5, rrf_k=60, document_ids=None):
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")

    candidate_k = max(top_k * 2, top_k)
    semantic_results = semantic_search(
        query, model, top_k=candidate_k, document_ids=document_ids
    )
    keyword_results = bm25_search(
        query, top_k=candidate_k, document_ids=document_ids
    )

    fused = {}
    for channel, results in (("semantic", semantic_results), ("bm25", keyword_results)):
        for rank, result in enumerate(results, start=1):
            chunk_id = int(result["chunk_id"])
            if chunk_id not in fused:
                fused[chunk_id] = {
                    **result,
                    "score": 0.0,
                    "semantic_score": None,
                    "bm25_score": None,
                }
            fused[chunk_id]["score"] += 1.0 / (rrf_k + rank)
            fused[chunk_id][f"{channel}_score"] = float(result["score"])

    results = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
    return results[:top_k]
