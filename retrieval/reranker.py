from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_reranker():
    return CrossEncoder(MODEL_NAME)


def rerank_results(query, results, reranker, top_k=5):
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not results:
        return []

    candidates = []
    seen = set()
    for result in results:
        text = result.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        chunk_id = result.get("chunk_id")
        key = chunk_id if chunk_id is not None else (
            result.get("document_id"), result.get("page_number"), text.strip()
        )
        if key in seen:
            continue
        seen.add(key)
        candidates.append(result)

    if not candidates:
        return []
    if reranker is None:
        return candidates[:top_k]

    scores = reranker.predict([[query, item["text"]] for item in candidates])
    if len(scores) != len(candidates):
        raise RuntimeError("Reranker returned a different number of scores than passages.")

    ranked = []
    for result, score in zip(candidates, scores):
        updated = dict(result)
        updated["rerank_score"] = float(score)
        ranked.append(updated)
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:top_k]
