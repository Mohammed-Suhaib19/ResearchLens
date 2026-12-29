import re

from rank_bm25 import BM25Okapi

from database.db_manager import get_retrieval_records


def tokenize(text):
    return re.findall(r"\w+", str(text).casefold())


def bm25_search(query, top_k=5, document_ids=None):
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    records = get_retrieval_records(document_ids)
    if not records:
        return []

    tokenized_corpus = [tokenize(record["text"]) for record in records]
    nonempty = [index for index, tokens in enumerate(tokenized_corpus) if tokens]
    if not nonempty:
        return []

    corpus = [tokenized_corpus[index] for index in nonempty]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query_tokens)

    ranked = []
    for local_index, score in enumerate(scores):
        record_index = nonempty[local_index]
        record = records[record_index]
        if not any(token in tokenized_corpus[record_index] for token in query_tokens):
            continue
        ranked.append({
            "chunk_id": int(record["chunk_id"]),
            "document_id": int(record["document_id"]),
            "page_number": int(record["page_number"]),
            "text": record["text"],
            "title": record["title"],
            "filename": record["filename"],
            "score": float(score),
        })

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]
