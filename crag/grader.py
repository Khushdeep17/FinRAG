from typing import List, Tuple

from crag.llm import LLMClient
from crag.telemetry import record_failure
from ingestion.metadata import format_page_span

_GRADER_SYSTEM_PROMPT = """You are a strict retrieval relevance grader (Corrective RAG).
Given a search query and numbered chunks, return ONLY the indices of chunks that contain facts, figures, tables, or commentary directly useful to answer the query.
If the query specifies a target company or fiscal year/period (e.g. Target: HDFCBANK FY30) and a chunk only reports a different company or non-overlapping historical period with no facts/guidance for the target period, exclude it.
Return valid JSON:
{"relevant_indices": [0, 2]}"""

_REWRITE_SYSTEM_PROMPT = """You are a search query rewriter.
The initial retrieval returned no relevant chunks. Rewrite the query using sharper terminology, synonyms, or metric names to improve hybrid dense+BM25 retrieval.
Return valid JSON:
{"rewritten_query": "..."}"""


def grade_chunks(
    query: str,
    chunks: List[dict],
    llm: LLMClient,
) -> Tuple[List[dict], List[dict]]:
    """
    Batch-evaluate retrieved chunks for relevance in a single lean LLM call.
    Returns (relevant_chunks, irrelevant_chunks).
    """
    if not chunks:
        return [], []

    blocks: List[str] = []
    for idx, chunk in enumerate(chunks):
        meta = chunk.get("metadata", chunk)
        source_info = (
            f"{meta.get('company', '')} | {meta.get('fiscal_year', '')} "
            f"{meta.get('quarter') or ''} | {meta.get('source_file', '')} "
            f"{format_page_span(meta.get('page_num', ''), meta.get('page_end'))}"
        )
        text_to_grade = chunk.get("child_text") or chunk.get("text", "")
        blocks.append(f"[{idx}] ({source_info})\n{text_to_grade[:2500]}")

    user_prompt = f"Query: {query}\n\nChunks:\n" + "\n\n".join(blocks)

    failed = False
    try:
        data = llm.generate_json(_GRADER_SYSTEM_PROMPT, user_prompt)
        raw_indices = data.get("relevant_indices")
        if isinstance(raw_indices, list):
            rel_set = {int(i) for i in raw_indices}
        else:
            failed = True
            rel_set = set(range(len(chunks)))
    except Exception:
        failed = True
        rel_set = set(range(len(chunks)))

    if failed:
        record_failure("grader_failed")

    relevant: List[dict] = []
    irrelevant: List[dict] = []
    for idx, chunk in enumerate(chunks):
        annotated = dict(chunk)
        if idx in rel_set:
            annotated["grade_reason"] = "Grader fallback (error)" if failed else "Relevant"
            relevant.append(annotated)
        else:
            annotated["grade_reason"] = "Filtered by CRAG grader"
            irrelevant.append(annotated)

    return relevant, irrelevant


def rewrite_query(original_query: str, llm: LLMClient) -> str:
    """Rewrite a poorly matching query into sharper retrieval terms."""
    try:
        data = llm.generate_json(
            _REWRITE_SYSTEM_PROMPT,
            f"Original query: {original_query}",
        )
        rewritten = str(data.get("rewritten_query", "")).strip()
        if rewritten:
            return rewritten
    except Exception:
        pass
    record_failure("rewriter_failed")
    return original_query
