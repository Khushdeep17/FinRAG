from typing import List, Optional
from pydantic import BaseModel, Field

from crag.llm import LLMClient
from crag.telemetry import record_failure


class SubQuery(BaseModel):
    """Focused retrieval query with optional metadata filters."""

    search_query: str = Field(..., description="Targeted search query for hybrid retrieval")
    company: Optional[str] = Field(None, description="Company ticker/name if specified, e.g., TCS, INFY, RELIANCE")
    fiscal_year: Optional[str] = Field(None, description="Fiscal year if specified, e.g., FY25, FY26")
    quarter: Optional[str] = Field(None, description="Quarter if specified, e.g., Q1, Q2, Q3, Q4")
    doc_type: Optional[str] = Field(
        None,
        description="One of annual_report, earnings_transcript, investor_presentation, financial_results, or null",
    )


class RoutedQuery(BaseModel):
    sub_queries: List[SubQuery]
    requires_calculation: bool = Field(
        False,
        description="True if answering requires arithmetic such as YoY growth, margins, ratios, or differences",
    )


_ROUTER_SYSTEM_PROMPT = """You are a financial query router for an NSE/BSE corporate filings RAG system.
Decompose the user's question into 1 or more focused sub-queries with metadata filters.
Rules:
- If the user compares multiple companies, quarters, or years, output a separate sub-query per entity/period.
- Normalize company names to uppercase tickers/short names when obvious (e.g., HDFCBANK, ICICIBANK, RELIANCE, TCS, INFY) or null if unspecified.
- Normalize Indian fiscal periods: Apr-Mar year (e.g., Oct-Dec 2025 = Q3 FY26, Oct-Dec 2024 = Q3 FY25, Jan-Mar 2026 = Q4 FY26). Set fiscal_year (e.g., FY25, FY26) and quarter (Q1..Q4), or null if unspecified.
- Keep search_query focused on the financial metric/topic and standard synonyms/abbreviations (e.g., "Capital Adequacy Ratio CAR CRAR", "Net Interest Margin NIM", "Gross NPA GNPA") without filler words like "Compare".
- Set doc_type ONLY if the user explicitly mentions a document type (e.g., "transcript", "presentation", "annual report"); otherwise ALWAYS set doc_type to null so all filing types are searched.
- Set requires_calculation to true if the question asks for growth rates, margins, ratios, sums, or differences.
Return valid JSON matching:
{
  "sub_queries": [
    {
      "search_query": "...",
      "company": null,
      "fiscal_year": null,
      "quarter": null,
      "doc_type": null
    }
  ],
  "requires_calculation": false
}"""


def route_and_decompose(query: str, llm: LLMClient) -> RoutedQuery:
    """Extract metadata filters and split multi-company/multi-period queries."""
    try:
        data = llm.generate_json(_ROUTER_SYSTEM_PROMPT, f"User question: {query}")
        routed = RoutedQuery(**data)
        if routed.sub_queries:
            return routed
    except Exception:
        pass

    record_failure("router_failed")
    return RoutedQuery(sub_queries=[SubQuery(search_query=query)], requires_calculation=False)
