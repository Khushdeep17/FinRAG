import json
from pathlib import Path

from crag.generator import normalize_citations
from evals.ir_metrics import (
    SourceSpan,
    _to_span,
    compute_ir_summary,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from evals.generation_eval import _CITATION_RE
from ingestion.chunker import (
    _PAGE_MARKER_RE,
    _clean_markdown,
    _extract_page_and_strip,
    _flatten_transcript_tables,
    _pack_blocks,
    _prepare_stream_units,
    _segment_markdown_blocks,
    build_parent_child_chunks,
)
from ingestion.metadata import format_page_span


def test_extract_page_and_strip_midpage_and_trailing_marker():
    # Text precedes first marker -> starts on current_page=2, ends on 3
    text = "Continuation from page 2.\n\n<!-- page:3 -->\nText on page 3."
    cleaned, start, end, next_page = _extract_page_and_strip(text, current_page=2)
    assert start == 2
    assert end == 3
    assert next_page == 3
    assert "<!--" not in cleaned

    # Trailing empty marker -> chunk content ends on 2, cursor advances to 3
    trailing = "Still on page 2.\n\n<!-- page:3 -->"
    cleaned2, start2, end2, next_page2 = _extract_page_and_strip(trailing, current_page=2)
    assert start2 == 2
    assert end2 == 2
    assert next_page2 == 3
    assert cleaned2 == "Still on page 2."

    # Leading empty marker -> content actually begins on page 2
    leading = "<!-- page:1 -->\n<!-- page:2 -->\nHello from page 2."
    cleaned3, start3, end3, next_page3 = _extract_page_and_strip(leading, current_page=1)
    assert start3 == 2
    assert end3 == 2
    assert next_page3 == 2
    assert cleaned3 == "Hello from page 2."


def test_clean_markdown_collapses_padded_dashes():
    raw = (
        "<!-- image -->\n"
        "| Metric | Value |\n"
        "|--------------------|:--------------------:|\n"
        "| NIM | 3.35% |\n"
        "| Other | -- |\n"
    )
    cleaned = _clean_markdown(raw)
    assert "|---|:---:|" in cleaned
    assert "| -- |" in cleaned
    assert "<!-- image -->" not in cleaned
    assert "----" not in cleaned


def test_flatten_transcript_tables_and_speaker_carry_forward():
    page1 = (
        "| Moderator: | Welcome everyone. |\n"
        "|------------|-------------------|\n"
        "| | Please stay muted. |\n"
    )
    # Without prior speaker, an opening empty cell stays plain text
    flat0, _ = _flatten_transcript_tables("| | Opening note. |\n|---|---|")
    assert flat0 == "Opening note."

    flat1, last_speaker = _flatten_transcript_tables(page1)
    assert "Moderator: Welcome everyone." in flat1
    assert "Moderator: Please stay muted." in flat1
    assert "Moderator::" not in flat1
    assert last_speaker == "Moderator"

    # Carry forward speaker across pages and keep >=3-column tables intact
    pages = [
        {
            "text": (
                "| Sashidhar Jagdishan: | Deposit growth remains healthy across granular segments. "
                "We continue to focus on steady customer acquisition and strong liquidity buffers. |\n"
                "|---|---|\n"
                "| | Our branch productivity has improved steadily over recent quarters across cohorts. |\n"
            ),
            "metadata": {
                "company": "HDFCBANK",
                "fiscal_year": "FY26",
                "quarter": "Q3",
                "doc_type": "earnings_transcript",
                "source_file": "TEST_TRANSCRIPT.pdf",
                "page_num": 1,
            },
        },
        {
            "text": (
                "| | Continuing onto page two with additional commentary on credit quality and margins. |\n"
                "|---|---|\n\n"
                "## Summary Metrics\n\n"
                "| Metric | Q2 | Q3 |\n"
                "|---|---|---|\n"
                "| NIM | 3.3% | 3.4% |\n"
            ),
            "metadata": {
                "company": "HDFCBANK",
                "fiscal_year": "FY26",
                "quarter": "Q3",
                "doc_type": "earnings_transcript",
                "source_file": "TEST_TRANSCRIPT.pdf",
                "page_num": 2,
            },
        },
    ]
    parents, children = build_parent_child_chunks(pages, parent_words=900, child_words=260, min_page_words=5)
    assert len(parents) == 1
    assert parents[0].metadata.page_num == 1
    assert parents[0].metadata.page_end == 2
    assert "Sashidhar Jagdishan: Continuing onto page two" in parents[0].text
    assert "| Metric | Q2 | Q3 |" in parents[0].text
    assert children[0].metadata.page_num == 1
    assert children[0].metadata.page_end == 2


def test_chunk_ids_unique_when_table_headers_repeat():
    header = "| Particulars | Q3 FY26 | Q3 FY25 | 9M FY26 | 9M FY25 | Consolidated Financial Results Summary |\n|---|---|---|---|---|---|\n"
    rows1 = "\n".join(f"| Item A{i} | {i}.1 | {i}.2 | {i}.3 | {i}.4 | Note {i} |" for i in range(40))
    rows2 = "\n".join(f"| Item B{i} | {i+10}.1 | {i+10}.2 | {i+10}.3 | {i+10}.4 | Note {i} |" for i in range(40))
    pages = [
        {
            "text": f"## CONSOLIDATED RESULTS\n\n{header}{rows1}\n\n{header}{rows2}",
            "metadata": {
                "company": "ICICIBANK",
                "fiscal_year": "FY26",
                "quarter": "Q3",
                "doc_type": "financial_results",
                "source_file": "TEST_RESULTS.pdf",
                "page_num": 8,
            },
        }
    ]
    parents, children = build_parent_child_chunks(pages, parent_words=250, child_words=120, min_page_words=5)
    assert len(parents) >= 2
    assert len(children) >= 2
    assert len({c.chunk_id for c in children}) == len(children)
    assert len({p.parent_id for p in parents}) == len(parents)


def test_parsed_pages_chunk_ids_and_transcript_page_spans():
    parsed_path = Path("data/processed/parsed_pages.json")
    pages = json.loads(parsed_path.read_text(encoding="utf-8"))
    parents, children = build_parent_child_chunks(pages)

    assert len({p.parent_id for p in parents}) == len(parents)
    assert len({c.chunk_id for c in children}) == len(children)

    for p in parents:
        assert p.metadata.page_end is not None
        assert p.metadata.page_num <= p.metadata.page_end
        if p.metadata.doc_type == "earnings_transcript":
            assert "----" not in p.text
    for c in children:
        assert c.metadata.page_end is not None
        assert c.metadata.page_num <= c.metadata.page_end

    # Verify zero wrong start pages against actual marker segments in transcript stream
    units = _prepare_stream_units(pages, min_page_words=25)
    for unit in units:
        if unit["metadata"]["doc_type"] != "earnings_transcript":
            continue
        cur_p = unit["metadata"]["page_num"]
        p_blocks = _segment_markdown_blocks(unit["text"], max_block_words=900)
        for raw_p, _ in _pack_blocks(p_blocks, max_words=900, carry_last_prose_block=True):
            p_txt, p_start, p_end, p_next = _extract_page_and_strip(raw_p, cur_p)
            p_entry = cur_p
            cur_p = p_next
            if not p_txt:
                continue
            ms_p = list(_PAGE_MARKER_RE.finditer(raw_p))
            if ms_p and raw_p[: ms_p[0].start()].strip():
                assert p_start == p_entry
            elif ms_p:
                assert p_start >= int(ms_p[0].group(1))
            assert p_start <= p_end

            c_blocks = _segment_markdown_blocks(raw_p, max_block_words=200)
            cur_c = p_entry
            for raw_c, _ in _pack_blocks(c_blocks, max_words=200, carry_last_prose_block=True):
                c_txt, c_start, c_end, c_next = _extract_page_and_strip(raw_c, cur_c)
                c_entry = cur_c
                cur_c = c_next
                if not c_txt:
                    continue
                ms_c = list(_PAGE_MARKER_RE.finditer(raw_c))
                if ms_c and raw_c[: ms_c[0].start()].strip():
                    assert c_start == c_entry
                elif ms_c:
                    assert c_start >= int(ms_c[0].group(1))
                assert c_start <= c_end


def test_citation_formatting_normalization_and_ir_span_matching():
    assert format_page_span(5, None) == "Pg 5"
    assert format_page_span(5, 5) == "Pg 5"
    assert format_page_span(5, 6) == "Pg 5-6"

    raw = (
        "NIM was 3.35% 【HDFCBANK_Q3FY26_Presentation.pdf | Pg 3】 and "
        "management noted deposit growth (HDFCBANK_Q3FY26_Transcript.pdf | Pg 5 - 6) "
        "while assets were [source: ICICIBANK_Q3FY26_Financial_Results.pdf | Pg 9] "
        "(growth YoY)."
    )
    norm = normalize_citations(raw)
    assert "[HDFCBANK_Q3FY26_Presentation.pdf | Pg 3]" in norm
    assert "[HDFCBANK_Q3FY26_Transcript.pdf | Pg 5-6]" in norm
    assert "[ICICIBANK_Q3FY26_Financial_Results.pdf | Pg 9]" in norm
    assert "(growth YoY)" in norm

    assert _CITATION_RE.search("[HDFCBANK_Q3FY26_Transcript.pdf | Pg 5-6]")
    assert _CITATION_RE.search("(HDFCBANK_Q3FY26_Transcript.pdf | Pg 5-6)")
    assert _CITATION_RE.search("【HDFCBANK_Q3FY26_Presentation.pdf | Pg 3】")

    span_chunk = _to_span({"metadata": {"source_file": "T.pdf", "page_num": 5, "page_end": 7}})
    gold_in = _to_span({"source_file": "T.pdf", "page_num": 6})
    gold_out = _to_span({"source_file": "T.pdf", "page_num": 8})
    assert isinstance(span_chunk, SourceSpan)
    assert recall_at_k([span_chunk], {gold_in}, 5) == 1.0
    assert recall_at_k([span_chunk], {gold_out}, 5) == 0.0
    assert precision_at_k([span_chunk], {gold_in}, 5) == 0.2
    assert mrr([SourceSpan("Other.pdf", 1, 1), span_chunk], {gold_in}) == 0.5
    assert ndcg_at_k([span_chunk], {gold_in}, 10) == 1.0
    summary = compute_ir_summary([([span_chunk], {gold_in}, "indirect")])
    assert summary["overall"]["recall@5"] == 1.0
