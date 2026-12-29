import re

from database.db_manager import get_all_documents
from llm_client import generate_json, generate_text
from retrieval.hybrid_search import hybrid_search
from retrieval.reranker import rerank_results


MAX_ROUNDS = 2
MAX_SUBQUERIES = 3
RETRIEVAL_TOP_K = 10
RERANK_TOP_K = 8


def _explicit_document_matches(query, documents):
    normalized_query = re.sub(r"[^\w]+", " ", query.casefold()).strip()
    matches = []
    for document in documents:
        title = document["title"] or ""
        filename = document["original_name"] or ""
        author = document["author"] or ""
        stem = re.sub(r"\.pdf$", "", filename, flags=re.I)
        candidates = [title, stem, author]
        if any(
            len(value.strip()) >= 5
            and re.sub(r"[^\w]+", " ", value.casefold()).strip() in normalized_query
            for value in candidates
        ):
            matches.append(int(document["id"]))
    return matches


def _build_query_plan(query, documents):
    paper_list = "\n".join(
        f"{int(document['id'])}: {document['title'] or document['original_name']} "
        f"({document['original_name']}; author: {document['author'] or 'unknown'})"
        for document in documents[:100]
    ) or "No papers are currently available."
    prompt = f"""
You are a research retrieval planner. Classify the question and produce no more
than three concise, distinct searches that preserve its key concepts.
Choose document IDs only when the user explicitly names a paper or clearly
asks about one paper in the available library. Otherwise return an empty list.
Return JSON only with this schema:
{{"query_type":"fact_lookup|summary|method|comparison|other",
  "subqueries":["query 1"],"document_ids":[]}}

Available papers (ID: title, filename):
{paper_list}

Question:
{query}
"""
    explicit_ids = _explicit_document_matches(query, documents)
    try:
        result = generate_json(prompt)
        raw_subqueries = result.get("subqueries", [])
        subqueries = []
        if isinstance(raw_subqueries, list):
            for item in raw_subqueries:
                if isinstance(item, str) and item.strip() and item.strip() not in subqueries:
                    subqueries.append(item.strip())
        valid_ids = {int(document["id"]) for document in documents}
        raw_ids = result.get("document_ids", [])
        selected_ids = [
            int(value) for value in raw_ids
            if str(value).isdigit() and int(value) in valid_ids
        ] if isinstance(raw_ids, list) else []
        # Prefer a deterministic exact name match if one appears in the query.
        document_ids = explicit_ids or selected_ids
        query_type = str(result.get("query_type", "other")).strip().lower()
        allowed_types = {"fact_lookup", "summary", "method", "comparison", "other"}
        if query_type not in allowed_types:
            query_type = "other"
        return {
            "query_type": query_type,
            "subqueries": (subqueries or [query])[:MAX_SUBQUERIES],
            "document_ids": document_ids,
        }
    except Exception as error:
        print(f"Query planning failed ({type(error).__name__}); using the original query.")
        return {
            "query_type": "other",
            "subqueries": [query],
            "document_ids": explicit_ids,
        }


def plan_query(query):
    """Keep the original simple public API for callers that need searches only."""
    return _build_query_plan(query, get_all_documents())["subqueries"]


def retrieve_evidence(subqueries, model, document_ids=None):
    """Run hybrid retrieval and deduplicate the same chunk across searches."""
    unique_results = {}
    for search_query in subqueries:
        results = hybrid_search(
            search_query,
            model,
            top_k=RETRIEVAL_TOP_K,
            document_ids=document_ids,
        ) or []
        for result in results:
            chunk_id = result.get("chunk_id")
            key = chunk_id if chunk_id is not None else (
                result.get("document_id"), result.get("page_number"), result.get("text")
            )
            existing = unique_results.get(key)
            if existing is None or result.get("score", 0) > existing.get("score", 0):
                unique_results[key] = result
    return list(unique_results.values())


def evaluate_evidence(query, results):
    if not results:
        return {
            "sufficient": False,
            "reason": "No relevant passages were retrieved.",
            "follow_up_query": "",
        }
    evidence = "\n\n".join(
        f"Passage {index}: {item.get('text', '')}"
        for index, item in enumerate(results[:RERANK_TOP_K], start=1)
    )
    prompt = f"""
Assess whether these passages directly contain enough evidence to answer the
question. Related keywords alone do not count. Return JSON only:
{{"sufficient":true,"reason":"brief explanation",
  "follow_up_query":"a targeted search, or empty string"}}

Question:
{query}

Passages:
{evidence}
"""
    try:
        result = generate_json(prompt)
        sufficient = result.get("sufficient")
        if not isinstance(sufficient, bool):
            raise ValueError("Evidence sufficiency must be a boolean.")
        follow_up = result.get("follow_up_query", "")
        return {
            "sufficient": sufficient,
            "reason": str(result.get("reason", "")),
            "follow_up_query": follow_up.strip() if isinstance(follow_up, str) else "",
        }
    except Exception as error:
        print(f"Evidence evaluation failed ({type(error).__name__}).")
        return {
            "sufficient": False,
            "reason": "Evidence evaluation could not be completed.",
            "follow_up_query": "",
        }


def validate_citations(answer, sources):
    valid_ids = {source["source_id"] for source in sources}
    cited_ids = set(re.findall(r"\[(S\d+)\]", answer))
    invalid_ids = cited_ids - valid_ids
    cleaned_answer = re.sub(
        r"\[(S\d+)\]",
        lambda match: match.group(0) if match.group(1) in valid_ids else "",
        answer,
    )
    return cleaned_answer, {
        "valid": bool(cited_ids) and not invalid_ids,
        "invalid_citations": sorted(invalid_ids),
        "cited_sources": sorted(cited_ids & valid_ids),
    }


def evaluate_answer_faithfulness(answer, sources):
    evidence = "\n\n".join(
        f"[{source['source_id']}] {source['text']}" for source in sources
    )
    prompt = f"""
Check whether factual claims in this answer are supported by the supplied
passages. Do not use outside knowledge. Return JSON only:
{{"faithful":true,"reason":"brief explanation","unsupported_claims":[]}}

Answer:
{answer}

Evidence:
{evidence}
"""
    try:
        result = generate_json(prompt)
        faithful = result.get("faithful")
        if not isinstance(faithful, bool):
            raise ValueError("Faithfulness result must contain a boolean.")
        claims = result.get("unsupported_claims", [])
        if not isinstance(claims, list):
            claims = []
        return {
            "status": "passed" if faithful else "failed",
            "reason": str(result.get("reason", "")),
            "unsupported_claims": [str(item) for item in claims],
        }
    except Exception as error:
        print(f"Faithfulness evaluation failed ({type(error).__name__}).")
        return {
            "status": "not evaluated",
            "reason": "The local LLM could not complete the faithfulness review.",
            "unsupported_claims": [],
        }


def generate_answer(query, results, evidence_evaluation=None, query_type="other"):
    sources = []
    for index, item in enumerate(results, start=1):
        sources.append({
            "source_id": f"S{index}",
            "title": item.get("title") or item.get("filename") or "Unknown paper",
            "filename": item.get("filename") or "",
            "document_id": item.get("document_id"),
            "page_number": item.get("page_number"),
            "chunk_id": item.get("chunk_id"),
            "text": item.get("text", ""),
        })
    context = "\n\n".join(
        f"[{source['source_id']}]\nPaper: {source['title']}\n"
        f"Page: {source['page_number']}\nEvidence: {source['text']}"
        for source in sources
    )
    evidence_sufficient = bool((evidence_evaluation or {}).get("sufficient"))
    evidence_reason = (evidence_evaluation or {}).get("reason", "")
    prompt = f"""
You are ResearchLens, an academic research assistant. Answer using only the
supplied research evidence. Do not invent findings or add unsupported facts.
Use citations like [S1] immediately after claims supported by that passage.
If the evidence is insufficient, say so clearly and limit the answer to what
the passages establish. Mention uncertainty or conflicting evidence.

Question type: {query_type}
Evidence sufficiency review: {evidence_sufficient}
Review reason: {evidence_reason}

Question:
{query}

Research evidence:
{context}
"""
    answer = generate_text(prompt)
    answer, citation_validation = validate_citations(answer, sources)
    return {
        "answer": answer,
        "sources": sources,
        "citation_validation": citation_validation,
        "faithfulness_evaluation": evaluate_answer_faithfulness(answer, sources),
    }


def run_agentic_rag(query, model, reranker):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Please provide a non-empty research question.")
    query = query.strip()
    documents = get_all_documents()
    if not documents:
        return _empty_response("No research papers are available yet.", 0, "other")

    plan = _build_query_plan(query, documents)
    subqueries = plan["subqueries"]
    document_ids = plan["document_ids"] or None
    accumulated = {}
    ranked_results = []
    evaluation = {"sufficient": False, "reason": "No retrieval was completed."}
    rounds_completed = 0

    for round_number in range(MAX_ROUNDS):
        rounds_completed += 1
        retrieved = retrieve_evidence(subqueries, model, document_ids)
        for result in retrieved:
            key = result.get("chunk_id") or (
                result.get("document_id"), result.get("page_number"), result.get("text")
            )
            accumulated[key] = result
        if not accumulated:
            evaluation = {
                "sufficient": False,
                "reason": "No relevant passages were retrieved from the available papers.",
            }
            break

        ranked_results = rerank_results(
            query, list(accumulated.values()), reranker, top_k=RERANK_TOP_K
        ) or []
        if not ranked_results:
            evaluation = {
                "sufficient": False,
                "reason": "Retrieved passages did not contain usable text.",
            }
            break
        evaluation = evaluate_evidence(query, ranked_results)
        if evaluation["sufficient"]:
            break
        follow_up = evaluation.get("follow_up_query", "").strip()
        if not follow_up or round_number == MAX_ROUNDS - 1:
            break
        subqueries = [follow_up]

    if not ranked_results:
        response = _empty_response(
            "I could not find relevant passages in your uploaded papers.",
            rounds_completed,
            plan["query_type"],
        )
    else:
        response = generate_answer(
            query, ranked_results, evaluation, plan["query_type"]
        )
    response["evaluation"] = evaluation
    response["query_type"] = plan["query_type"]
    response["retrieval_rounds"] = rounds_completed
    response["document_filter"] = document_ids or []
    return response


def _empty_response(message, rounds_completed, query_type):
    return {
        "answer": message,
        "sources": [],
        "citation_validation": {
            "valid": False, "invalid_citations": [], "cited_sources": []
        },
        "faithfulness_evaluation": {
            "status": "not evaluated",
            "reason": "No evidence was available to verify an answer.",
            "unsupported_claims": [],
        },
        "evaluation": {
            "sufficient": False,
            "reason": message,
            "follow_up_query": "",
        },
        "query_type": query_type,
        "retrieval_rounds": rounds_completed,
    }
