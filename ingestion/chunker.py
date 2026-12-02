import hashlib
import re
from typing import List, Tuple

from ingestion.metadata import ChildChunk, DocumentMetadata, ParentChunk

_IMAGE_COMMENT_RE = re.compile(r"<!--\s*image\s*-->", re.IGNORECASE)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


def _make_id(prefix: str, source_file: str, page_num: int, idx: int, text: str) -> str:
    digest = hashlib.md5(
        f"{prefix}:{source_file}:{page_num}:{idx}:{text[:120]}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _clean_markdown(text: str) -> str:
    """Remove Docling image placeholders and normalize whitespace."""
    cleaned = _IMAGE_COMMENT_RE.sub("", text)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _split_large_table(table_lines: List[str], max_words: int) -> List[str]:
    """
    Split an oversized Markdown table along row boundaries while repeating
    the 2-line table header (| col | + | --- |) in every sub-chunk.
    """
    if len(table_lines) <= 3:
        return ["\n".join(table_lines)]

    has_separator = len(table_lines) >= 2 and set(table_lines[1].strip()) <= set("|-: ")
    header_lines = table_lines[:2] if has_separator else []
    body_lines = table_lines[2:] if has_separator else table_lines
    header_text = "\n".join(header_lines)
    header_words = len(header_text.split())

    chunks: List[str] = []
    current_rows: List[str] = []
    current_words = header_words

    for row in body_lines:
        row_words = len(row.split())
        if current_rows and current_words + row_words > max_words:
            block = (header_text + "\n" + "\n".join(current_rows)).strip()
            chunks.append(block)
            current_rows = [row]
            current_words = header_words + row_words
        else:
            current_rows.append(row)
            current_words += row_words

    if current_rows:
        block = (header_text + "\n" + "\n".join(current_rows)).strip()
        chunks.append(block)

    return chunks


def _split_prose_words(text: str, max_words: int, overlap: int) -> List[str]:
    """Fallback word splitter only for single prose paragraphs exceeding max_words."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks: List[str] = []
    start = 0
    step = max(1, max_words - overlap)
    while start < len(words):
        end = min(len(words), start + max_words)
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return chunks


def _segment_markdown_blocks(text: str, max_block_words: int) -> List[Tuple[str, str | None]]:
    """
    Parse Markdown into structural blocks: (block_text, active_section).
    Keeps Markdown tables intact and splits oversized tables only at row boundaries.
    """
    lines = text.splitlines()
    blocks: List[Tuple[str, str | None]] = []
    current_section: str | None = None
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            current_section = heading_match.group(2).strip()
            blocks.append((stripped, current_section))
            i += 1
            continue

        # Contiguous Markdown table block
        if stripped.startswith("|"):
            table_lines: List[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].rstrip())
                i += 1
            table_text = "\n".join(table_lines)
            if len(table_text.split()) > max_block_words:
                for sub_table in _split_large_table(table_lines, max_block_words):
                    blocks.append((sub_table, current_section))
            else:
                blocks.append((table_text, current_section))
            continue

        # Prose paragraph block
        para_lines: List[str] = []
        while i < len(lines):
            cur = lines[i].strip()
            if not cur or cur.startswith("|") or _HEADING_RE.match(cur):
                break
            para_lines.append(lines[i].rstrip())
            i += 1
        para_text = "\n".join(para_lines).strip()
        if para_text:
            for sub_para in _split_prose_words(para_text, max_block_words, overlap=40):
                blocks.append((sub_para, current_section))

    return blocks


def _pack_blocks(
    blocks: List[Tuple[str, str | None]],
    max_words: int,
    carry_last_prose_block: bool = True,
) -> List[Tuple[str, str | None]]:
    """
    Pack structural blocks up to max_words without cutting paragraphs or table rows.
    """
    packed: List[Tuple[str, str | None]] = []
    buf: List[Tuple[str, str | None]] = []
    buf_words = 0

    for block_text, section in blocks:
        w = len(block_text.split())
        if buf and buf_words + w > max_words:
            chunk_text = "\n\n".join(b[0] for b in buf).strip()
            chunk_section = next((b[1] for b in reversed(buf) if b[1]), None)
            packed.append((chunk_text, chunk_section))

            # Optional 1-block overlap when the last block is short prose (not a large table)
            last_text, last_sec = buf[-1]
            last_w = len(last_text.split())
            if (
                carry_last_prose_block
                and not last_text.lstrip().startswith("|")
                and last_w <= max_words // 3
                and last_w + w <= max_words
            ):
                buf = [(last_text, last_sec), (block_text, section)]
                buf_words = last_w + w
            else:
                buf = [(block_text, section)]
                buf_words = w
        else:
            buf.append((block_text, section))
            buf_words += w

    if buf:
        chunk_text = "\n\n".join(b[0] for b in buf).strip()
        chunk_section = next((b[1] for b in reversed(buf) if b[1]), None)
        packed.append((chunk_text, chunk_section))

    return packed


def _contextual_prefix(meta: DocumentMetadata, section: str | None) -> str:
    """Anthropic Contextual Retrieval style generic metadata header for child chunks."""
    period = " ".join(filter(None, [meta.fiscal_year, meta.quarter]))
    parts = [meta.company, period, meta.doc_type, f"{meta.source_file} Pg {meta.page_num}"]
    if section:
        parts.append(f"Section: {section}")
    return "[" + " | ".join(filter(None, parts)) + "]"


def build_parent_child_chunks(
    parsed_pages: List[dict],
    parent_words: int = 900,
    child_words: int = 260,
    min_page_words: int = 25,
) -> Tuple[List[ParentChunk], List[ChildChunk]]:
    """
    Create structure- & table-aware hierarchical parent-child chunks:
    - Filters out empty/boilerplate slides (< min_page_words).
    - Never splits Markdown tables mid-row; repeats headers on oversized tables.
    - Prepends generic contextual metadata headers to child chunks for sharper retrieval.
    """
    parents: List[ParentChunk] = []
    children: List[ChildChunk] = []

    for page in parsed_pages:
        meta = DocumentMetadata(**page["metadata"])
        cleaned = _clean_markdown(page["text"])
        if len(cleaned.split()) < min_page_words:
            continue

        parent_blocks = _segment_markdown_blocks(cleaned, max_block_words=parent_words)
        packed_parents = _pack_blocks(parent_blocks, max_words=parent_words, carry_last_prose_block=True)

        for p_idx, (p_text, p_section) in enumerate(packed_parents):
            p_meta = meta.model_copy(
                update={
                    "section": p_section,
                    "is_table": ("|" in p_text and "---" in p_text),
                }
            )
            parent_id = _make_id("parent", meta.source_file, meta.page_num, p_idx, p_text)
            parents.append(ParentChunk(parent_id=parent_id, text=p_text, metadata=p_meta))

            child_blocks = _segment_markdown_blocks(p_text, max_block_words=child_words)
            packed_children = _pack_blocks(child_blocks, max_words=child_words, carry_last_prose_block=True)

            for c_idx, (c_text, c_section) in enumerate(packed_children):
                c_meta = p_meta.model_copy(
                    update={
                        "section": c_section or p_section,
                        "is_table": ("|" in c_text and "---" in c_text),
                    }
                )
                prefix = _contextual_prefix(c_meta, c_meta.section)
                contextual_text = f"{prefix}\n{c_text}"
                child_id = _make_id("child", meta.source_file, meta.page_num, c_idx, c_text)
                children.append(
                    ChildChunk(
                        chunk_id=child_id,
                        parent_id=parent_id,
                        text=contextual_text,
                        metadata=c_meta,
                    )
                )

    return parents, children
