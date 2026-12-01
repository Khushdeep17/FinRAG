import hashlib
from typing import List, Tuple

from ingestion.metadata import ChildChunk, DocumentMetadata, ParentChunk


def _make_id(prefix: str, text: str, page_num: int, idx: int) -> str:
    digest = hashlib.md5(f"{prefix}:{page_num}:{idx}:{text[:80]}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _split_text_with_overlap(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Simple word-based splitter that respects chunk_size and overlap."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return chunks


def build_parent_child_chunks(
    parsed_pages: List[dict],
    parent_words: int = 900,
    child_words: int = 250,
    child_overlap: int = 50,
) -> Tuple[List[ParentChunk], List[ChildChunk]]:
    """
    Create hierarchical parent-child chunks from Docling-parsed pages.
    - Child chunks (~250 words) are indexed in Qdrant for high-precision retrieval.
    - Parent chunks (~900 words, or full table) are passed to the LLM for rich context.
    """
    parents: List[ParentChunk] = []
    children: List[ChildChunk] = []

    for page in parsed_pages:
        meta = DocumentMetadata(**page["metadata"])
        text = page["text"]

        parent_texts = _split_text_with_overlap(text, chunk_size=parent_words, overlap=100)
        for p_idx, p_text in enumerate(parent_texts):
            parent_id = _make_id("parent", p_text, meta.page_num, p_idx)
            parents.append(ParentChunk(parent_id=parent_id, text=p_text, metadata=meta))

            child_texts = _split_text_with_overlap(p_text, chunk_size=child_words, overlap=child_overlap)
            for c_idx, c_text in enumerate(child_texts):
                child_id = _make_id("child", c_text, meta.page_num, c_idx)
                children.append(
                    ChildChunk(
                        chunk_id=child_id,
                        parent_id=parent_id,
                        text=c_text,
                        metadata=meta,
                    )
                )

    return parents, children
