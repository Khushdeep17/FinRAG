from typing import Literal, Optional
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata attached to every parsed document and chunk for Qdrant filtering."""

    company: str = Field(..., description="Company ticker or name, e.g., TCS, INFY, RELIANCE")
    fiscal_year: str = Field(..., description="Fiscal year, e.g., FY25, FY26")
    quarter: Optional[str] = Field(None, description="Quarter if applicable, e.g., Q1, Q2, Q3, Q4, or None for Annual Report")
    doc_type: Literal[
        "annual_report",
        "earnings_transcript",
        "investor_presentation",
        "financial_results",
    ] = Field(
        ..., description="Type of financial filing"
    )
    source_file: str = Field(..., description="Original PDF filename")
    page_num: int = Field(..., ge=1, description="1-indexed page number")
    section: Optional[str] = Field(None, description="Section heading if detected")
    is_table: bool = Field(False, description="Whether this chunk contains a Markdown table")


class ParentChunk(BaseModel):
    """Larger parent context passed to the LLM after child retrieval."""

    parent_id: str
    text: str
    metadata: DocumentMetadata


class ChildChunk(BaseModel):
    """Smaller precision chunk indexed in Qdrant for hybrid search."""

    chunk_id: str
    parent_id: str
    text: str
    metadata: DocumentMetadata
