import re
from typing import Any, Dict, List, Tuple

from crag.llm import LLMClient
from crag.telemetry import stage_timer
from ingestion.metadata import format_page_span
from tools.calculator import run_calculations

_CITATION_VARIANT_RE = re.compile(
    r"([\[【\(])\s*(?:source\s*:\s*)?([^\]\[【】\(\)\|]+?)\s*\|\s*Pg\.?\s*(\d+(?:\s*[-–]\s*\d+)?)\s*([\]】\)])",
    re.IGNORECASE,
)
_BRACKET_PAIRS = {"[": "]", "【": "】", "(": ")"}


def normalize_citations(text: str) -> str:
    """Normalize (...), 【...】, and 'source:' citation variants to '[source_file | Pg X]'."""
    def _repl(match: re.Match[str]) -> str:
        open_b, src, pg_raw, close_b = match.groups()
        if _BRACKET_PAIRS.get(open_b) != close_b:
            return match.group(0)
        pg = re.sub(r"\s*[-–]\s*", "-", pg_raw.strip())
        return f"[{src.strip()} | Pg {pg}]"

    return _CITATION_VARIANT_RE.sub(_repl, text)

_MATH_PLAN_SYSTEM_PROMPT = """You are a financial data extraction assistant.
Given the user question and verified context chunks, extract the exact numeric inputs needed and express any required calculations as math expressions.
Allowed functions: abs, round, min, max, pct_change(old_val, new_val), margin(part, total).
Formatting rules: use no thousands separators in numbers, and separate function arguments with ', '.
If the context does NOT contain the needed numbers, return an empty list.
Return valid JSON:
{
  "calculations": [
    {"label": "YoY Revenue Growth %", "expression": "pct_change(59000, 64000)"}
  ]
}"""

_GENERATOR_SYSTEM_PROMPT = """You are FinRAG, a strict, fact-grounded financial research assistant.
Rules:
1. Answer ONLY using the verified filing chunks and deterministic Python calculator outputs provided below.
2. NEVER invent, estimate, or extrapolate numbers or calendar dates (such as quarter-end months) not explicitly stated in the context.
3. Clearly distinguish parent/standalone company metrics from subsidiary metrics if a retrieved chunk covers a subsidiary.
4. Attach inline citations for every claim or number using ASCII square brackets matching the source header format, e.g. [source_file | Pg X] or [source_file | Pg X-Y] (never use 【】).
5. If the verified context lacks enough information to answer the question reliably, respond clearly with:
   "Insufficient data in the indexed financial filings to answer this reliably."
6. Keep the answer concise, structured, and executive-ready (use Markdown tables when comparing periods or companies)."""


def format_context(chunks: List[dict], max_total_chars: int = 14000) -> Tuple[str, List[str]]:
    """Format verified chunks into numbered context blocks within safe token budget."""
    blocks: List[str] = []
    citations: List[str] = []
    total_chars = 0

    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", chunk)
        source_file = meta.get("source_file", "unknown.pdf")
        page_str = format_page_span(meta.get("page_num", "?"), meta.get("page_end"))
        company = meta.get("company", "")
        period = " ".join(filter(None, [meta.get("fiscal_year"), meta.get("quarter")]))
        cite = f"[{source_file} | {page_str}]"

        header = f"--- Source {idx}: {company} ({period}) {cite} ---"
        body = chunk.get("text", "")[:3200]
        block = f"{header}\n{body}"
        if blocks and total_chars + len(block) > max_total_chars:
            break

        if cite not in citations:
            citations.append(cite)
        blocks.append(block)
        total_chars += len(block)

    return "\n\n".join(blocks), citations


def generate_grounded_answer(
    query: str,
    verified_chunks: List[dict],
    llm: LLMClient,
    requires_calculation: bool = False,
    math_llm: LLMClient | None = None,
) -> Dict[str, Any]:
    """
    Generate a strictly grounded answer with inline citations and optional
    deterministic Python calculator outputs.
    """
    if not verified_chunks:
        return {
            "answer": "Insufficient data in the indexed financial filings to answer this reliably.",
            "citations": [],
            "calculations": [],
            "refused": True,
        }

    context_str, citations = format_context(verified_chunks)
    calculations: List[Dict[str, Any]] = []
    extractor_llm = math_llm or llm

    if requires_calculation:
        try:
            with stage_timer("math_extraction"):
                plan = extractor_llm.generate_json(
                    _MATH_PLAN_SYSTEM_PROMPT,
                    f"Question: {query}\n\nVerified Context:\n{context_str}",
                )
            calc_requests = plan.get("calculations", [])
            if isinstance(calc_requests, list) and calc_requests:
                with stage_timer("calculator"):
                    calculations = run_calculations(calc_requests)
        except Exception:
            calculations = []

    calc_block = ""
    if calculations:
        calc_lines = [
            f"- {c['label']}: `{c['expression']}` = **{c.get('value', c.get('error'))}**"
            for c in calculations
        ]
        calc_block = "\n\nDeterministic Python Calculator Outputs:\n" + "\n".join(calc_lines)

    user_prompt = (
        f"Question: {query}\n\n"
        f"Verified Filing Context:\n{context_str}"
        f"{calc_block}\n\n"
        "Provide a clear, grounded answer with inline [source_file | Pg X] citations."
    )

    with stage_timer("generation"):
        raw_answer = llm.generate_text(_GENERATOR_SYSTEM_PROMPT, user_prompt).strip()
    answer = normalize_citations(raw_answer)
    refused = "insufficient data in the indexed financial filings" in answer.lower()

    return {
        "answer": answer,
        "citations": citations,
        "calculations": calculations,
        "refused": refused,
    }
