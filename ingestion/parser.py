import json
from pathlib import Path
from typing import List

from docling.document_converter import DocumentConverter

from ingestion.metadata import DocumentMetadata


def parse_pdf_to_markdown_pages(
    pdf_path: Path,
    company: str,
    fiscal_year: str,
    doc_type: str,
    quarter: str | None = None,
) -> List[dict]:
    """
    Parse a financial PDF using Docling to preserve tables as clean Markdown.
    Returns a list of page-level dicts with text and metadata.
    """
    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    doc = result.document

    pages_output: List[dict] = []

    # Export full markdown if page-level iteration isn't needed, or iterate by page
    # Docling's export_to_markdown() preserves tables cleanly.
    for page_no in sorted(doc.pages.keys()):
        page_md = doc.export_to_markdown(page_no=page_no)
        if not page_md or not page_md.strip():
            continue

        meta = DocumentMetadata(
            company=company.upper(),
            fiscal_year=fiscal_year.upper(),
            quarter=quarter.upper() if quarter else None,
            doc_type=doc_type,
            source_file=pdf_path.name,
            page_num=page_no,
            is_table=("|" in page_md and "---" in page_md),
        )
        pages_output.append({"text": page_md.strip(), "metadata": meta.model_dump()})

    return pages_output


def save_parsed_pages(pages: List[dict], output_path: Path) -> None:
    """Save parsed page records to JSON in data/processed/."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(pages, f, indent=2, ensure_ascii=False)
