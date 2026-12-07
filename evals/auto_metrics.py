import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from evals.ir_metrics import SourceSpan, _to_span

_ANSWER_CITATION_RE = re.compile(
    r"[\[【\(]\s*(?:source\s*:\s*)?([^\]\[【】\(\)\|]+?)\s*\|\s*Pg\.?\s*(\d+)(?:\s*[-–]\s*(\d+))?\s*[\]】\)]",
    re.IGNORECASE,
)


def extract_answer_citations(answer: str) -> List[SourceSpan]:
    """Extract normalized SourceSpan citations from generated answer text."""
    spans: List[SourceSpan] = []
    for match in _ANSWER_CITATION_RE.finditer(answer or ""):
        src, p1, p2 = match.groups()
        start = int(p1)
        end = int(p2) if p2 is not None else start
        spans.append(
            SourceSpan(
                source_file=src.strip(),
                page_start=start,
                page_end=max(start, end),
            )
        )
    return spans


def _spans_overlap(a: SourceSpan, b: SourceSpan) -> bool:
    if a.source_file != b.source_file:
        return False
    return a.page_start <= b.page_end and b.page_start <= a.page_end


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _load_gold_sources(dataset_path: Optional[Path]) -> Dict[str, List[SourceSpan]]:
    if dataset_path is None or not dataset_path.exists():
        return {}
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    out: Dict[str, List[SourceSpan]] = {}
    for item in raw:
        qid = str(item.get("id") or item.get("question", ""))
        spans = [_to_span(s) for s in item.get("relevant_sources", [])]
        out[qid] = [s for s in spans if isinstance(s, SourceSpan)]
    return out


def compute_auto_metrics(
    records: List[Dict[str, Any]],
    dataset_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Compute deterministic financial RAG metrics (no LLM tokens):
    - citation_presence, citation_source_hit (vs gold relevant_sources)
    - citation_consistency (cited spans supported by verified_chunks contexts_meta)
    - refusal_accuracy (unanswerable) & false_refusal_rate (answerable)
    - calculator usage & errors, CRAG retry rate, latency p50/p95, token usage
    """
    gold_by_id = _load_gold_sources(dataset_path)

    per_question: List[Dict[str, Any]] = []
    by_tier: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for idx, rec in enumerate(records, start=1):
        qid = str(rec.get("id") or f"q_{idx:02d}")
        tier = str(rec.get("tier", "direct"))
        answer = rec.get("answer", "")
        refused = bool(rec.get("refused"))
        cited_spans = extract_answer_citations(answer)

        raw_gold = rec.get("relevant_sources")
        if raw_gold:
            gold_spans = [s for s in (_to_span(g) for g in raw_gold) if isinstance(s, SourceSpan)]
        else:
            gold_spans = gold_by_id.get(qid) or gold_by_id.get(rec.get("question", ""), [])

        ctx_spans = [
            s
            for s in (_to_span(cm) for cm in (rec.get("contexts_meta") or []))
            if isinstance(s, SourceSpan)
        ]

        has_citation = bool(cited_spans) and not refused
        if tier == "unanswerable":
            citation_source_hit = None
            citation_consistency = None
        else:
            citation_source_hit = (
                bool(cited_spans)
                and not refused
                and any(_spans_overlap(c, g) for c in cited_spans for g in gold_spans)
                if gold_spans
                else None
            )
            if not cited_spans or refused:
                citation_consistency = 0.0
            elif ctx_spans:
                supported = sum(
                    1 for c in cited_spans if any(_spans_overlap(c, ctx) for ctx in ctx_spans)
                )
                citation_consistency = round(supported / len(cited_spans), 4)
            else:
                citation_consistency = 0.0

        calcs = rec.get("calculations") or []
        used_calc = bool(calcs)
        calc_errors = sum(1 for c in calcs if "error" in c)

        tel = rec.get("telemetry") or {}
        lat_ms = float(tel.get("total_ms", 0.0) or 0.0)
        tokens = int(tel.get("total_tokens", 0) or 0)
        retries = int(rec.get("retries_used", 0) or 0)

        item_summary = {
            "id": qid,
            "tier": tier,
            "refused": refused,
            "has_citation": has_citation,
            "cited_count": len(cited_spans),
            "citation_source_hit": citation_source_hit,
            "citation_consistency": citation_consistency,
            "used_calculator": used_calc,
            "calc_errors": calc_errors,
            "retries_used": retries,
            "latency_ms": lat_ms,
            "tokens": tokens,
        }
        per_question.append(item_summary)
        by_tier[tier].append(item_summary)

    answerable_items = [x for x in per_question if x["tier"] != "unanswerable"]
    unanswerable_items = [x for x in per_question if x["tier"] == "unanswerable"]

    def _ratio(numer: int, denom: int) -> Optional[float]:
        return round(numer / denom, 4) if denom > 0 else None

    source_hit_items = [x for x in answerable_items if x["citation_source_hit"] is not None]
    consist_vals = [x["citation_consistency"] for x in answerable_items if x["citation_consistency"] is not None]
    latencies = [x["latency_ms"] for x in per_question if x["latency_ms"] > 0]
    total_tokens = sum(x["tokens"] for x in per_question)

    overall = {
        "total_count": len(per_question),
        "answerable_count": len(answerable_items),
        "unanswerable_count": len(unanswerable_items),
        "citation_presence": _ratio(sum(1 for x in answerable_items if x["has_citation"]), len(answerable_items)) or 0.0,
        "citation_source_hit": _ratio(
            sum(1 for x in source_hit_items if x["citation_source_hit"]),
            len(source_hit_items),
        )
        or 0.0,
        "citation_consistency": round(sum(consist_vals) / len(consist_vals), 4) if consist_vals else 0.0,
        "refusal_accuracy": _ratio(sum(1 for x in unanswerable_items if x["refused"]), len(unanswerable_items)),
        "false_refusal_rate": _ratio(sum(1 for x in answerable_items if x["refused"]), len(answerable_items)) or 0.0,
        "calc_usage_rate": _ratio(sum(1 for x in answerable_items if x["used_calculator"]), len(answerable_items)) or 0.0,
        "calc_error_count": sum(x["calc_errors"] for x in per_question),
        "retry_trigger_rate": _ratio(sum(1 for x in per_question if x["retries_used"] > 0), len(per_question)) or 0.0,
        "avg_retries": round(sum(x["retries_used"] for x in per_question) / max(1, len(per_question)), 4),
        "p50_latency_ms": round(_percentile(latencies, 50), 1),
        "p95_latency_ms": round(_percentile(latencies, 95), 1),
        "total_tokens": total_tokens,
        "avg_tokens": round(total_tokens / max(1, len(per_question)), 1),
    }

    tier_breakdown: Dict[str, Dict[str, Any]] = {}
    for tk, items in sorted(by_tier.items()):
        t_src = [x for x in items if x["citation_source_hit"] is not None]
        t_con = [x["citation_consistency"] for x in items if x["citation_consistency"] is not None]
        tier_breakdown[tk] = {
            "count": len(items),
            "refusal_rate": round(sum(1 for x in items if x["refused"]) / len(items), 4),
            "citation_presence": round(sum(1 for x in items if x["has_citation"]) / len(items), 4),
            "citation_source_hit": round(sum(1 for x in t_src if x["citation_source_hit"]) / len(t_src), 4)
            if t_src
            else None,
            "citation_consistency": round(sum(t_con) / len(t_con), 4) if t_con else None,
            "avg_retries": round(sum(x["retries_used"] for x in items) / len(items), 4),
        }

    report = {
        "overall": overall,
        "by_tier": tier_breakdown,
        "per_question": per_question,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
