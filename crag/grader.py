from typing import List, Tuple

from crag.llm import LLMClient

_GRADER_SYSTEM_PROMPT = """You are a strict financial retrieval relevance grader (Corrective RAG).
Given a search query and a retrieved filing chunk, decide whether the chunk contains concrete facts, figures, tables, or commentary useful to answer the query.
Return valid JSON:
{"relevant": true, "reason": "short one-line justification"}"""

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
    Evaluate retrieved chunks for relevance.
    Returns (relevant_chunks, irrelevant_chunks).
    """
    relevant: List[dict] = []
    irrelevant: List[dict] = []

    for chunk in chunks:
        meta = chunk.get("metadata", chunk)
        source_info = f"{meta.get('company', '')} | {meta.get('fiscal_year', '')} {meta.get('quarter') or ''} | {meta.get('source_file', '')} Pg {meta.get('page_num', '')}"
        user_prompt = f"Query: {query}\n\nSource: {source_info}\nChunk:\n{chunk.get('text', '')[:3000]}"

        try:
            verdict = llm.generate_json(_GRADER_SYSTEM_PROMPT, user_prompt)
            is_rel = bool(verdict.get("relevant", False))
            reason = str(verdict.get("reason", ""))
        except Exception:
            is_rel = True
            reason = "Grader fallback: kept chunk"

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
