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
Given TWO pages from corporate financial filings, generate 1 genuine COMPARISON or ARITHMETIC question about a shared financial metric or business trend (such as NIM, deposits, advances, NPA, revenue, PAT, or guidance) that requires combining BOTH pages.
Rules:
- Mention both companies or both periods clearly in the question.
- Never invent trivial questions about dates, page numbers, or ranks; focus strictly on financial/business metrics.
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


def _is_disclaimer_page(text: str) -> bool:
    lower = text.lower()
    if any(
        marker in lower
        for marker in (
            "safe harbour",
            "safe harbor",
            "forward-looking statements",
            "forwardlooking statements",
            "nothing has come to our attention",
            "independent auditor's review report",
            "independent auditors' review report",
        )
    ):
        return True
    return False


def _pick_rich_pages(pages: List[dict], predicate, k: int, seed: int = 42) -> List[dict]:
    rng = random.Random(seed)
    candidates = [
        p for p in pages
        if predicate(p) and len(p.get("text", "")) >= 400 and not _is_disclaimer_page(p.get("text", ""))
    ]
    rng.shuffle(candidates)
    return candidates[:k]


def _pick_matched_pairs(pages_a: List[dict], pages_b: List[dict], k: int) -> List[tuple]:
    """Pair pages that share common financial keywords so multi-hop comparisons are genuine."""
    topics = ("margin", "deposit", "advances", "npa", "profit", "income", "casa", "capital", "credit", "ratio")
    pairs = []
    used_b = set()
    for pa in pages_a:
        ta = pa["text"].lower()
        best = None
        best_overlap = 0
        for idx_b, pb in enumerate(pages_b):
            if idx_b in used_b:
                continue
            tb = pb["text"].lower()
            overlap = sum(1 for t in topics if t in ta and t in tb)
            if overlap > best_overlap:
                best_overlap = overlap
                best = (idx_b, pb)
        if best and best_overlap >= 1:
            used_b.add(best[0])
            pairs.append((pa, best[1]))
        if len(pairs) >= k:
            break
    return pairs


def _generate_qa(llm: LLMClient, fallback_llm: LLMClient, sys_p: str, usr_p: str) -> dict | None:
    for client in (llm, fallback_llm):
        try:
            qa = client.generate_json(sys_p, usr_p)
            if isinstance(qa, dict) and qa.get("question") and qa.get("ground_truth"):
                return qa
        except Exception:
            continue
    return None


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
    llm = LLMClient(provider="groq", fast=True)
    fallback_llm = LLMClient(provider="groq", fast=False)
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
            k=6,
            seed=100 + len(dataset),
        )
        added = 0
        for p in picked:
            if added >= 4:
                break
            m = p["metadata"]
            prompt = (
                f"Company: {m['company']} | Period: {m['fiscal_year']} {m.get('quarter') or ''} "
                f"| File: {m['source_file']} | Page: {m['page_num']}\n\n"
                f"Page Content:\n{p['text'][:2000]}"
            )
            qa = _generate_qa(llm, fallback_llm, _DIRECT_PROMPT, prompt)
            if not qa:
                continue
            print(f"[q_{q_idx:02d}] direct ({m['company']})", flush=True)
            time.sleep(1.5)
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
            added += 1

    # 2. Indirect (transcripts / narrative commentary = 10)
    indirect_pages = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["doc_type"] == "earnings_transcript",
        k=10,
        seed=202,
    ) + _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "RELIANCE",
        k=5,
        seed=203,
    )
    added = 0
    for p in indirect_pages:
        if added >= 10:
            break
        m = p["metadata"]
        prompt = (
            f"Company: {m['company']} | Period: {m['fiscal_year']} {m.get('quarter') or ''} "
            f"| File: {m['source_file']} | Page: {m['page_num']}\n\n"
            f"Page Content:\n{p['text'][:2000]}"
        )
        qa = _generate_qa(llm, fallback_llm, _INDIRECT_PROMPT, prompt)
        if not qa:
            continue
        print(f"[q_{q_idx:02d}] indirect ({m['company']})", flush=True)
        time.sleep(1.5)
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
        added += 1

    # 3. Multi-hop pairs (10 total: topically matched across banks / periods)
    hdfc_q3_26 = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "HDFCBANK" and p["metadata"]["fiscal_year"] == "FY26",
        k=30,
        seed=301,
    )
    icici_q3_26 = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "ICICIBANK" and p["metadata"]["fiscal_year"] == "FY26" and p["metadata"]["quarter"] == "Q3",
        k=30,
        seed=302,
    )
    hdfc_q3_25 = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "HDFCBANK" and p["metadata"]["fiscal_year"] == "FY25",
        k=20,
        seed=303,
    )
    icici_q4_26 = _pick_rich_pages(
        pages,
        lambda p: p["metadata"]["company"] == "ICICIBANK" and p["metadata"]["quarter"] == "Q4",
        k=20,
        seed=304,
    )

    pairs = (
        _pick_matched_pairs(hdfc_q3_26, icici_q3_26, 6)
        + _pick_matched_pairs(hdfc_q3_26, hdfc_q3_25, 4)
        + _pick_matched_pairs(icici_q3_26, icici_q4_26, 3)
    )
    added = 0
    for p1, p2 in pairs:
        if added >= 10:
            break
        m1, m2 = p1["metadata"], p2["metadata"]
        prompt = (
            f"Page 1 ({m1['company']} | {m1['fiscal_year']} {m1.get('quarter') or ''} | {m1['source_file']} Pg {m1['page_num']}):\n"
            f"{p1['text'][:1500]}\n\n"
            f"Page 2 ({m2['company']} | {m2['fiscal_year']} {m2.get('quarter') or ''} | {m2['source_file']} Pg {m2['page_num']}):\n"
            f"{p2['text'][:1500]}"
        )
        qa = _generate_qa(llm, fallback_llm, _MULTIHOP_PROMPT, prompt)
        if not qa:
            continue
        print(f"[q_{q_idx:02d}] multi_hop", flush=True)
        time.sleep(1.5)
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
        added += 1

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
