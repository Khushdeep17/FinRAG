from typing import List, Tuple

from crag.llm import LLMClient

_GRADER_SYSTEM_PROMPT = """You are a strict financial retrieval relevance grader (Corrective RAG).
Given a search query and a numbered list of retrieved filing chunks, decide for EACH chunk whether it contains concrete facts, figures, tables, or commentary useful to answer the query.
Return valid JSON:
{"grades": [{"index": 0, "relevant": true, "reason": "short one-line justification"}]}"""

_REWRITE_SYSTEM_PROMPT = """You are a financial search query rewriter.
The initial retrieval returned no relevant chunks. Rewrite the query using exact financial terminology, synonyms, or metric names (e.g., Revenue from operations, EBITDA, PAT, attrition, guidance) to improve hybrid dense+BM25 retrieval.
Return valid JSON:
{"rewritten_query": "..."}"""


def grade_chunks(
    query: str,
    chunks: List[dict],
    llm: LLMClient,
) -> Tuple[List[dict], List[dict]]:
    """
    Batch-evaluate retrieved chunks for relevance in a single LLM call.
    Returns (relevant_chunks, irrelevant_chunks).
    """
    if not chunks:
        return [], []

    blocks: List[str] = []
    for idx, chunk in enumerate(chunks):
        meta = chunk.get("metadata", chunk)
        source_info = (
            f"{meta.get('company', '')} | {meta.get('fiscal_year', '')} "
            f"{meta.get('quarter') or ''} | {meta.get('source_file', '')} Pg {meta.get('page_num', '')}"
        )
        blocks.append(f"[{idx}] ({source_info})\n{chunk.get('text', '')[:1200]}")

    user_prompt = f"Query: {query}\n\nRetrieved Chunks:\n" + "\n\n".join(blocks)

    verdict_map = {}
    try:
        data = llm.generate_json(_GRADER_SYSTEM_PROMPT, user_prompt)
        for g in data.get("grades", []):
            if isinstance(g, dict) and "index" in g:
                verdict_map[int(g["index"])] = g
    except Exception:
        verdict_map = {}

    relevant: List[dict] = []
    irrelevant: List[dict] = []
    for idx, chunk in enumerate(chunks):
        verdict = verdict_map.get(idx)
        is_rel = bool(verdict.get("relevant", True)) if verdict is not None else True
        reason = str(verdict.get("reason", "")) if verdict is not None else "Grader fallback: kept chunk"

        annotated = dict(chunk)
        annotated["grade_reason"] = reason
        if is_rel:
            relevant.append(annotated)
        else:
            irrelevant.append(annotated)

    return relevant, irrelevant


def rewrite_query(original_query: str, llm: LLMClient) -> str:
    """Rewrite a poorly matching query into sharper financial retrieval terms."""
    try:
        data = llm.generate_json(
            _REWRITE_SYSTEM_PROMPT,
            f"Original query: {original_query}",
        )
        rewritten = str(data.get("rewritten_query", "")).strip()
        return rewritten or original_query
    except Exception:
        return original_query
