import hashlib
import re
from collections import defaultdict
from typing import Dict, List, Tuple

from ingestion.metadata import ChildChunk, DocumentMetadata, ParentChunk, format_page_span

_IMAGE_COMMENT_RE = re.compile(r"<!--\s*image\s*-->", re.IGNORECASE)
_PAGE_MARKER_RE = re.compile(r"<!--\s*page:(\d+)\s*-->")
_MULTI_DASH_RE = re.compile(r"-{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


def _make_id(
    prefix: str,
    source_file: str,
    page_num: int,
    idx: int,
    text: str,
    parent_id: str = "",
) -> str:
    digest = hashlib.md5(
        f"{prefix}:{source_file}:{page_num}:{idx}:{parent_id}:{text}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _clean_markdown(text: str) -> str:
    """Remove Docling image placeholders, collapse padded dash separators, and normalize whitespace."""
    cleaned = _IMAGE_COMMENT_RE.sub("", text)
    cleaned = _MULTI_DASH_RE.sub("---", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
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

        # Preserve synthetic page marker lines as zero-heading markers
        if _PAGE_MARKER_RE.match(stripped):
            blocks.append((stripped, current_section))
            i += 1
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            current_section = heading_match.group(2).strip()
            blocks.append((stripped, current_section))
            i += 1
            continue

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

        para_lines: List[str] = []
        while i < len(lines):
            cur = lines[i].strip()
            if not cur or cur.startswith("|") or _HEADING_RE.match(cur) or _PAGE_MARKER_RE.match(cur):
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
        w = 0 if _PAGE_MARKER_RE.match(block_text.strip()) else len(block_text.split())
        if buf and buf_words + w > max_words:
            chunk_text = "\n\n".join(b[0] for b in buf).strip()
            chunk_section = next((b[1] for b in reversed(buf) if b[1]), None)
            packed.append((chunk_text, chunk_section))

            last_text, last_sec = buf[-1]
            last_w = len(last_text.split())
            if (
                carry_last_prose_block
                and not last_text.lstrip().startswith("|")
                and not _PAGE_MARKER_RE.match(last_text.strip())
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
    page_span = format_page_span(meta.page_num, meta.page_end)
    parts = [meta.company, period, meta.doc_type, f"{meta.source_file} {page_span}"]
    if section:
        parts.append(f"Section: {section}")
    return "[" + " | ".join(filter(None, parts)) + "]"


def _extract_page_and_strip(text: str, current_page: int) -> Tuple[str, int, int, int]:
    """
    Inspect synthetic <!-- page:N --> markers to find the start/end pages of actual
    text in this chunk and the cursor page for the next chunk, then strip markers.
    """
    matches = list(_PAGE_MARKER_RE.finditer(text))
    if not matches:
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", text).strip()
        return cleaned, current_page, current_page, current_page

    content_pages: List[int] = []
    pos = 0
    active_page = current_page
    for m in matches:
        if text[pos : m.start()].strip():
            content_pages.append(active_page)
        active_page = int(m.group(1))
        pos = m.end()
    if text[pos:].strip():
        content_pages.append(active_page)

    next_page = int(matches[-1].group(1))
    start_page = content_pages[0] if content_pages else current_page
    end_page = content_pages[-1] if content_pages else current_page
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", _PAGE_MARKER_RE.sub("", text)).strip()
    return cleaned, start_page, end_page, next_page


def _is_separator_row(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and set(stripped) <= set("|-: ")


def _flatten_transcript_tables(text: str, last_speaker: str | None = None) -> Tuple[str, str | None]:
    """
    Flatten 2-column Markdown tables (Docling speaker-turn exports) into
    'Speaker: text' paragraphs, carrying forward the last non-empty speaker label
    for empty-speaker continuation rows while leaving multi-column tables intact.
    """
    lines = text.splitlines()
    out_lines: List[str] = []
    i = 0

    while i < len(lines):
        if not lines[i].strip().startswith("|"):
            out_lines.append(lines[i])
            i += 1
            continue

        table_lines: List[str] = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            table_lines.append(lines[i].rstrip())
            i += 1

        parsed_rows: List[List[str]] = []
        is_two_col = True
        for tline in table_lines:
            if _is_separator_row(tline):
                continue
            cells = [c.strip() for c in tline.strip().strip("|").split("|")]
            if len(cells) != 2:
                is_two_col = False
                break
            parsed_rows.append(cells)

        if not is_two_col or not parsed_rows:
            out_lines.extend(table_lines)
            continue

        for speaker_raw, utterance in parsed_rows:
            speaker = speaker_raw.rstrip(":").strip()
            utterance = utterance.strip()
            if speaker:
                last_speaker = speaker
            active_speaker = speaker or last_speaker
            if not utterance:
                continue
            if active_speaker:
                out_lines.append(f"{active_speaker}: {utterance}")
            else:
                out_lines.append(utterance)
            out_lines.append("")

    flattened = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(out_lines)).strip()
    return flattened, last_speaker


def _prepare_stream_units(parsed_pages: List[dict], min_page_words: int) -> List[dict]:
    """
    Merge consecutive earnings_transcript pages per source_file with page markers
    so Q&A turns are never severed across page breaks, while keeping slide decks
    and financial statement pages isolated per page.
    """
    transcript_groups: Dict[str, List[dict]] = defaultdict(list)
    units: List[dict] = []

    for page in parsed_pages:
        meta = DocumentMetadata(**page["metadata"])
        cleaned = _clean_markdown(page["text"])
        if len(cleaned.split()) < min_page_words:
            continue

        if meta.doc_type == "earnings_transcript":
            transcript_groups[meta.source_file].append(
                {"text": cleaned, "metadata": meta.model_dump()}
            )
        else:
            units.append({"text": cleaned, "metadata": meta.model_dump()})

    for _, group in transcript_groups.items():
        group.sort(key=lambda p: p["metadata"]["page_num"])
        first_meta = dict(group[0]["metadata"])
        last_speaker: str | None = None
        merged_parts: List[str] = []
        for p in group:
            flat_text, last_speaker = _flatten_transcript_tables(p["text"], last_speaker)
            if flat_text:
                merged_parts.append(f"<!-- page:{p['metadata']['page_num']} -->\n{flat_text}")
        if merged_parts:
            units.append({"text": "\n\n".join(merged_parts), "metadata": first_meta})

    return units


def build_parent_child_chunks(
    parsed_pages: List[dict],
    parent_words: int = 900,
    child_words: int = 200,
    min_page_words: int = 25,
) -> Tuple[List[ParentChunk], List[ChildChunk]]:
    """
    Create structure- & table-aware hierarchical parent-child chunks:
    - Filters out empty/boilerplate slides (< min_page_words).
    - Merges consecutive earnings_transcript pages to preserve Q&A continuity across page breaks.
    - Never splits Markdown tables mid-row; repeats headers on oversized tables.
    - Prepends generic contextual metadata headers to child chunks for sharper retrieval.
    """
    parents: List[ParentChunk] = []
    children: List[ChildChunk] = []

    units = _prepare_stream_units(parsed_pages, min_page_words=min_page_words)

    for unit in units:
        base_meta = DocumentMetadata(**unit["metadata"])
        current_page = base_meta.page_num

        parent_blocks = _segment_markdown_blocks(unit["text"], max_block_words=parent_words)
        packed_parents = _pack_blocks(parent_blocks, max_words=parent_words, carry_last_prose_block=True)

        for p_idx, (raw_p_text, p_section) in enumerate(packed_parents):
            p_text, p_start_page, p_end_page, next_p_page = _extract_page_and_strip(
                raw_p_text, current_page
            )
            parent_entry_page = current_page
            current_page = next_p_page
            if not p_text:
                continue

            p_meta = base_meta.model_copy(
                update={
                    "page_num": p_start_page,
                    "page_end": p_end_page,
                    "section": p_section,
                    "is_table": ("|" in p_text and "---" in p_text),
                }
            )
            parent_id = _make_id("parent", base_meta.source_file, p_start_page, p_idx, p_text)
            parents.append(ParentChunk(parent_id=parent_id, text=p_text, metadata=p_meta))

            child_blocks = _segment_markdown_blocks(raw_p_text, max_block_words=child_words)
            packed_children = _pack_blocks(child_blocks, max_words=child_words, carry_last_prose_block=True)

            child_page = parent_entry_page
            for c_idx, (raw_c_text, c_section) in enumerate(packed_children):
                c_text, c_start_page, c_end_page, next_c_page = _extract_page_and_strip(
                    raw_c_text, child_page
                )
                child_page = next_c_page
                if not c_text:
                    continue

                c_meta = p_meta.model_copy(
                    update={
                        "page_num": c_start_page,
                        "page_end": c_end_page,
                        "section": c_section or p_section,
                        "is_table": ("|" in c_text and "---" in c_text),
                    }
                )
                prefix = _contextual_prefix(c_meta, c_meta.section)
                contextual_text = f"{prefix}\n{c_text}"
                child_id = _make_id(
                    "child",
                    base_meta.source_file,
                    c_start_page,
                    c_idx,
                    c_text,
                    parent_id=parent_id,
                )
                children.append(
                    ChildChunk(
                        chunk_id=child_id,
                        parent_id=parent_id,
                        text=contextual_text,
                        metadata=c_meta,
                    )
                )

    return parents, children
