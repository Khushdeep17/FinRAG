import base64
import io
import json
import os
import re
import time
from pathlib import Path
from typing import List, Optional

import pypdfium2 as pdfium
from dotenv import load_dotenv

load_dotenv()

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

_CHART_SYSTEM_PROMPT = """You are a precise financial chart-to-table extractor.
Look at this corporate presentation slide image and extract ALL numerical data from charts, graphs, bar plots, line plots, pie charts, or visual KPI boxes that may be missing from plain text extraction.
Rules:
1. Format extracted chart metrics as clean Markdown tables with exact series names, periods/quarters, and units (e.g., %, Rs bn, Rs cr).
2. Extract ONLY values clearly legible in the slide. Never guess or interpolate unreadable numbers.
3. If the slide contains no quantitative chart/KPI data (e.g. a cover page, agenda, or decorative photo), reply with exact text: NO_CHART_DATA"""


def is_chart_candidate(page: dict) -> bool:
    """
    Generic heuristic to detect slide pages likely containing visual charts/KPIs
    missed by text/table extraction (skips dense full-page tables and logo-only slides).
    """
    meta = page.get("metadata", {})
    text = page.get("text", "")
    if meta.get("chart_extracted"):
        return False
    if meta.get("doc_type") not in ("investor_presentation", "annual_report"):
        return False
    if "<!-- image -->" not in text:
        return False

    words = len(text.split())
    table_pipes = text.count("|")
    img_markers = text.count("<!-- image -->")

    # Skip giant already-extracted Markdown tables or dense prose pages
    if table_pipes >= 50 or words >= 200:
        return False
    # Multiple embedded images strongly signal charts/graphs (even alongside a small KPI table)
    if img_markers >= 2:
        return True
    # Single embedded image: select lightweight chart/KPI slides, skip logo-only bullet slides
    return 15 <= words < 80 and table_pipes < 25


def render_pdf_page_base64(pdf_path: Path, page_num: int, scale: float = 2.0) -> str:
    """Render a 1-indexed PDF page to base64-encoded PNG using pypdfium2."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        page = pdf[page_num - 1]
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil()
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    finally:
        pdf.close()


def extract_chart_markdown(
    pdf_path: Path,
    page_num: int,
    existing_text: str = "",
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    """Extract Markdown tables from a slide image using Groq Vision or Gemini Vision."""
    b64_png = render_pdf_page_base64(pdf_path, page_num)

    if provider is None:
        if os.getenv("GROQ_API_KEY"):
            provider = "groq"
        elif os.getenv("GEMINI_API_KEY"):
            provider = "gemini"
        else:
            raise EnvironmentError("Set GROQ_API_KEY or GEMINI_API_KEY for chart extraction.")

    user_text = (
        f"Existing text extracted from Page {page_num}:\n{existing_text[:600]}\n\n"
        "Extract any chart/graph/visual KPI numbers not already captured above."
    )

    if provider.lower() == "groq":
        from groq import Groq

        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        vision_model = model or os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
        resp = client.chat.completions.create(
            model=vision_model,
            temperature=0.0,
            max_tokens=500,
            messages=[
                {"role": "system", "content": _CHART_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                        },
                    ],
                },
            ],
        )
        out = (resp.choices[0].message.content or "").strip()
    elif provider.lower() == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        vision_model = model or os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash")
        img_bytes = base64.b64decode(b64_png)
        resp = client.models.generate_content(
            model=vision_model,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                f"{_CHART_SYSTEM_PROMPT}\n\n{user_text}",
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        out = (resp.text or "").strip()
    else:
        raise ValueError(f"Unsupported vision provider: {provider}")

    out = _THINK_TAG_RE.sub("", out).strip()
    if not out or "NO_CHART_DATA" in out:
        return ""
    return out


def enrich_pages_with_charts(
    parsed_pages: List[dict],
    raw_dir: Path = Path("data/raw"),
    max_pages: Optional[int] = None,
    delay_sec: Optional[float] = None,
    checkpoint_path: Optional[Path] = None,
    provider: Optional[str] = None,
) -> int:
    """
    Enrich chart-candidate pages in-place with Vision-extracted Markdown tables.
    Includes automatic 429 rate-limit backoff and frequent checkpointing.
    Returns count of pages enriched.
    """
    if delay_sec is None:
        use_groq = (provider == "groq") or (provider is None and bool(os.getenv("GROQ_API_KEY")))
        # Groq qwen3.8-27b has a 1,000 OTPM free-tier cap (~3-4 slides/min)
        delay_sec = 14.0 if use_groq else 1.5

    enriched_count = 0
    processed_candidates = 0
    stop_for_tpd = False

    try:
        for page in parsed_pages:
            if stop_for_tpd or not is_chart_candidate(page):
                if stop_for_tpd:
                    break
                continue
            if max_pages is not None and processed_candidates >= max_pages:
                break

            meta = page["metadata"]
            pdf_path = raw_dir / meta["source_file"]
            if not pdf_path.exists():
                continue

            processed_candidates += 1
            for attempt in range(4):
                try:
                    chart_md = extract_chart_markdown(
                        pdf_path, meta["page_num"], page["text"], provider=provider
                    )
                    meta["chart_extracted"] = True
                    if chart_md:
                        page["text"] = f"{page['text'].rstrip()}\n\n### Extracted Chart Data\n{chart_md}"
                        meta["is_table"] = True
                        enriched_count += 1
                        print(
                            f"[Chart] Enriched {meta['source_file']} Pg {meta['page_num']}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[Chart] No chart data on {meta['source_file']} Pg {meta['page_num']}",
                            flush=True,
                        )
                    break
                except Exception as exc:
                    err_str = str(exc)
                    err_lower = err_str.lower()
                    if "tokens per day" in err_lower or "tpd" in err_lower:
                        print(
                            f"[Chart] Daily TPD quota reached on {meta['source_file']} Pg {meta['page_num']}. "
                            "Progress saved — re-run later or use GEMINI_API_KEY to resume remaining slides.",
                            flush=True,
                        )
                        stop_for_tpd = True
                        break
                    if ("429" in err_str or "rate_limit" in err_lower) and attempt < 3:
                        wait_s = 20 + attempt * 15
                        print(
                            f"[Chart] Rate limited on {meta['source_file']} Pg {meta['page_num']}, retrying in {wait_s}s...",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue
                    print(
                        f"[Chart] Skipped {meta['source_file']} Pg {meta['page_num']}: {exc}",
                        flush=True,
                    )
                    break

            if stop_for_tpd:
                break
            if checkpoint_path is not None and processed_candidates % 5 == 0:
                checkpoint_path.write_text(
                    json.dumps(parsed_pages, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            if delay_sec > 0:
                time.sleep(delay_sec)
    finally:
        if checkpoint_path is not None:
            checkpoint_path.write_text(
                json.dumps(parsed_pages, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    return enriched_count
