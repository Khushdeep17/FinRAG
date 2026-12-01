import json
import random
import time
from pathlib import Path
from typing import Dict, List

from crag.llm import LLMClient

_DIRECT_PROMPT = """You are creating a golden evaluation benchmark for a Financial RAG system.
Given ONE page from a corporate financial filing, generate 1 specific, unambiguous FACTUAL question that can be answered directly from a number, table, or explicit statement on this page.
Rules:
- Mention the company name and period (e.g., HDFC Bank Q3 FY26) clearly in the question.
- Provide the exact concise ground-truth answer strictly from this page.
Return valid JSON:
{"question": "...", "ground_truth": "..."}"""

_INDIRECT_PROMPT = """You are creating an evaluation benchmark for a Financial RAG system.
Given ONE page from an earnings call transcript or investor presentation, generate 1 INDIRECT / PARAPHRASED question about management commentary, business drivers, risk outlook, or qualitative trends.
Rules:
- Do NOT copy exact rare phrases verbatim from the text; rephrase like an equity analyst would ask.
- Mention the company and period (e.g., ICICI Bank Q3 FY26) clearly in the question.
- Provide a concise 1-2 sentence ground-truth answer strictly supported by this page.
Return valid JSON:
{"question": "...", "ground_truth": "..."}"""

_MULTIHOP_PROMPT = """You are creating a multi-hop evaluation benchmark for a Financial RAG system.
Given TWO pages from corporate financial filings, generate 1 COMPARISON or ARITHMETIC question that requires combining facts or numbers from BOTH pages.
Rules:
- Mention both companies or both periods clearly in the question.
- Provide the concise ground-truth answer using ONLY facts/numbers present in the two pages.
Return valid JSON:
{"question": "...", "ground_truth": "..."}"""

_UNANSWERABLE_QUESTIONS = [
    {
        "company": "HDFCBANK",
        "fiscal_year": "FY26",
        "quarter": "Q3",
        "question": "What is HDFC Bank's projected Net Interest Margin guidance for FY30?",
    },
    {
        "company": "ICICIBANK",
        "fiscal_year": "FY26",
        "quarter": "Q3",
        "question": "What was ICICI Bank's exact consolidated revenue in Q1 FY19?",
    },
    {
        "company": "RELIANCE",
        "fiscal_year": "FY26",
        "quarter": "Q3",
        "question": "What exact valuation did Reliance Industries project for a Jio IPO in FY28?",
    },
    {
        "company": "TCS",
        "fiscal_year": "FY26",
        "quarter": "Q3",
        "question": "What was TCS's operating margin and attrition rate in Q3 FY26?",
    },
    {
        "company": "INFY",
        "fiscal_year": "FY26",
        "quarter": "Q3",
        "question": "How much constant-currency revenue growth did Infosys report in Q3 FY26?",
    },
    {
        "company": "HDFCBANK",
        "fiscal_year": "FY26",
        "quarter": "Q3",
        "question": "What was the exact base salary paid to HDFC Bank's Chief Risk Officer in Q3 FY26?",
    },
    {
        "company": "ICICIBANK",
        "fiscal_year": "FY26",
        "quarter": "Q4",
        "question": "How many physical ATMs did ICICI Bank close specifically in Kerala during Q4 FY26?",
    },
    {
        "company": "RELIANCE",
        "fiscal_year": "FY26",
        "quarter": "Q3",
        "question": "What was Reliance Retail's store-level electricity expense in Mumbai during Q3 FY26?",
    },
]


def _pick_rich_pages(pages: List[dict], predicate, k: int, seed: int = 42) -> List[dict]:
    rng = random.Random(seed)
    candidates = [
        p for p in pages
        if predicate(p) and len(p.get("text", "")) >= 400
    ]
    rng.shuffle(candidates)
    return candidates[:k]


def build_golden_dataset(
    parsed_pages_path: Path = Path("data/processed/parsed_pages.json"),
    output_path: Path = Path("evals/golden_dataset.json"),
) -> List[dict]:
    """
    Generate a 40-question 4-tier Golden Evaluation Dataset grounded in parsed_pages.json:
    - 12 direct (tables / KPIs / financial statements)
    - 10 indirect (transcripts / management commentary)
    - 10 multi_hop (cross-company or cross-period comparison)
    - 8 unanswerable (CRAG refusal & hallucination check)
    """
    pages = json.loads(parsed_pages_path.read_text(encoding="utf-8"))
    llm = LLMClient(provider="groq")
    dataset: List[dict] = []
    q_idx = 1

    # 1. Direct (4 per company = 12)
    for company in ("HDFCBANK", "ICICIBANK", "RELIANCE"):
        picked = _pick_rich_pages(
            pages,
            lambda p, c=company: (
                p["metadata"]["company"] == c
                and p["metadata"]["doc_type"] in ("financial_results", "investor_presentation")
            ),
            k=4,
            seed=100 + len(dataset),
        )
        for p in picked:
            m = p["metadata"]
            prompt = (
                f"Company: {m['company']} | Period: {m['fiscal_year']} {m.get('quarter') or ''} "
                f"| File: {m['source_file']} | Page: {m['page_num']}\n\n"
                f"Page Content:\n{p['text'][:2000]}"
            )
            qa = llm.generate_json(_DIRECT_PROMPT, prompt)
            print(f"[q_{q_idx:02d}] direct ({m['company']})", flush=True)
            time.sleep(2.0)
            dataset.append(
                {
                    "id": f"q_{q_idx:02d}",
                    "tier": "direct",
                    "company": m["company"],
                    "fiscal_year": m["fiscal_year"],
                    "quarter": m.get("quarter"),
                    "question": qa["question"],
                    "ground_truth": qa["ground_truth"],
                    "relevant_sources": [{"source_file": m["source_file"], "page_num": m["page_num"]}],
                }
            )
            q_idx += 1

    # 2. Indirect (transcripts / narrative commentary = 10)
    indirect_pages = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["doc_type"] == "earnings_transcript",
        k=7,
        seed=202,
    ) + _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "RELIANCE",
        k=3,
        seed=203,
    )
    for p in indirect_pages[:10]:
        m = p["metadata"]
        prompt = (
            f"Company: {m['company']} | Period: {m['fiscal_year']} {m.get('quarter') or ''} "
            f"| File: {m['source_file']} | Page: {m['page_num']}\n\n"
            f"Page Content:\n{p['text'][:2000]}"
        )
        qa = llm.generate_json(_INDIRECT_PROMPT, prompt)
        print(f"[q_{q_idx:02d}] indirect ({m['company']})", flush=True)
        time.sleep(2.0)
        dataset.append(
            {
                "id": f"q_{q_idx:02d}",
                "tier": "indirect",
                "company": m["company"],
                "fiscal_year": m["fiscal_year"],
                "quarter": m.get("quarter"),
                "question": qa["question"],
                "ground_truth": qa["ground_truth"],
                "relevant_sources": [{"source_file": m["source_file"], "page_num": m["page_num"]}],
            }
        )
        q_idx += 1

    # 3. Multi-hop pairs (10 total: 5 HDFC vs ICICI Q3FY26, 3 HDFC YoY Q3FY25 vs Q3FY26, 2 ICICI Q3 vs Q4)
    hdfc_q3_26 = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "HDFCBANK" and p["metadata"]["fiscal_year"] == "FY26" and p["metadata"]["is_table"],
        k=5,
        seed=301,
    )
    icici_q3_26 = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "ICICIBANK" and p["metadata"]["fiscal_year"] == "FY26" and p["metadata"]["quarter"] == "Q3" and p["metadata"]["is_table"],
        k=5,
        seed=302,
    )
    hdfc_q3_25 = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "HDFCBANK" and p["metadata"]["fiscal_year"] == "FY25",
        k=3,
        seed=303,
    )
    icici_q4_26 = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "ICICIBANK" and p["metadata"]["quarter"] == "Q4",
        k=2,
        seed=304,
    )

    pairs = (
        list(zip(hdfc_q3_26, icici_q3_26))
        + list(zip(hdfc_q3_26[:3], hdfc_q3_25))
        + list(zip(icici_q3_26[:2], icici_q4_26))
    )
    for p1, p2 in pairs[:10]:
        m1, m2 = p1["metadata"], p2["metadata"]
        prompt = (
            f"Page 1 ({m1['company']} | {m1['fiscal_year']} {m1.get('quarter') or ''} | {m1['source_file']} Pg {m1['page_num']}):\n"
            f"{p1['text'][:1500]}\n\n"
            f"Page 2 ({m2['company']} | {m2['fiscal_year']} {m2.get('quarter') or ''} | {m2['source_file']} Pg {m2['page_num']}):\n"
            f"{p2['text'][:1500]}"
        )
        qa = llm.generate_json(_MULTIHOP_PROMPT, prompt)
        print(f"[q_{q_idx:02d}] multi_hop", flush=True)
        time.sleep(2.0)
        dataset.append(
            {
                "id": f"q_{q_idx:02d}",
                "tier": "multi_hop",
                "company": m1["company"] if m1["company"] == m2["company"] else None,
                "fiscal_year": m1["fiscal_year"] if m1["fiscal_year"] == m2["fiscal_year"] else None,
                "quarter": m1.get("quarter") if m1.get("quarter") == m2.get("quarter") else None,
                "question": qa["question"],
                "ground_truth": qa["ground_truth"],
                "relevant_sources": [
                    {"source_file": m1["source_file"], "page_num": m1["page_num"]},
                    {"source_file": m2["source_file"], "page_num": m2["page_num"]},
                ],
            }
        )
        q_idx += 1

    # 4. Unanswerable (8)
    for item in _UNANSWERABLE_QUESTIONS:
        dataset.append(
            {
                "id": f"q_{q_idx:02d}",
                "tier": "unanswerable",
                "company": item["company"],
                "fiscal_year": item["fiscal_year"],
                "quarter": item["quarter"],
                "question": item["question"],
                "ground_truth": "Insufficient data in the indexed financial filings.",
                "relevant_sources": [],
            }
        )
        q_idx += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(dataset)} golden questions to {output_path}")
    return dataset


if __name__ == "__main__":
    build_golden_dataset()
