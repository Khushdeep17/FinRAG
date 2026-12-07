import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from crag.pipeline import FinCRAGPipeline
from evals.ir_metrics import build_eval_provenance, select_dataset_subset

_CITATION_RE = re.compile(
    r"[\[【\(][^\]\[【】\(\)\|]+\|\s*Pg\.?\s*\d+(?:\s*[-–]\s*\d+)?[\]】\)]",
    re.IGNORECASE,
)


def _record_key(item: Dict[str, Any], fallback_idx: int) -> str:
    return str(item.get("id") or f"idx_{fallback_idx:03d}::{item.get('question', '')[:40]}")


def _compute_capture_summary(
    dataset: List[Dict[str, Any]],
    records_by_key: Dict[str, Dict[str, Any]],
    elapsed_sec: float,
    provenance: Dict[str, Any],
) -> Dict[str, Any]:
    ordered_records = [
        records_by_key[_record_key(item, idx)]
        for idx, item in enumerate(dataset, start=1)
        if _record_key(item, idx) in records_by_key
    ]

    answerable = [r for r in ordered_records if r.get("tier") != "unanswerable"]
    unanswerable = [r for r in ordered_records if r.get("tier") == "unanswerable"]

    cited_count = sum(1 for r in answerable if r.get("has_citation") and not r.get("refused"))
    refused_correctly = sum(1 for r in unanswerable if r.get("refused"))
    total_retries = sum(int(r.get("retries_used", 0)) for r in ordered_records)
    total_tokens = sum(int((r.get("telemetry") or {}).get("total_tokens", 0)) for r in ordered_records)
    latencies = [float((r.get("telemetry") or {}).get("total_ms", 0.0)) for r in ordered_records if (r.get("telemetry") or {}).get("total_ms")]

    return {
        "total_queries": len(ordered_records),
        "expected_queries": len(dataset),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "citation_coverage": round(cited_count / max(1, len(answerable)), 4) if answerable else 0.0,
        "refusal_accuracy": round(refused_correctly / max(1, len(unanswerable)), 4) if unanswerable else None,
        "avg_retries": round(total_retries / max(1, len(ordered_records)), 4) if ordered_records else 0.0,
        "grader_failures": sum(1 for r in ordered_records if r.get("grader_failed")),
        "router_failures": sum(1 for r in ordered_records if r.get("router_failed")),
        "rewriter_failures": sum(1 for r in ordered_records if r.get("rewriter_failed")),
        "total_tokens": total_tokens,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "elapsed_sec": round(elapsed_sec, 2),
        "provenance": provenance,
        "records": ordered_records,
    }


def evaluate_crag_guardrails(
    pipeline: FinCRAGPipeline,
    dataset_path: Path,
    limit_per_tier: int | None = None,
    output_path: Path | None = None,
    resume: bool = True,
    delay_sec: float = 0.5,
) -> Dict[str, Any]:
    """
    Run FinCRAGPipeline over a golden dataset, saving incrementally after each query
    so interrupted runs can resume cleanly without re-spending LLM/Cohere quota.
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = select_dataset_subset(json.load(f), limit_per_tier)

    retriever = getattr(pipeline, "retriever", None)
    reranker = getattr(retriever, "reranker", None) if retriever is not None else None
    reranker_backend = getattr(reranker, "backend_label", "off") if reranker is not None else "off"
    provenance = build_eval_provenance(
        artifacts_dir=getattr(retriever, "artifacts_dir", "./data/processed") if retriever is not None else "./data/processed",
        embedding_model=getattr(retriever, "embedding_model", None) if retriever is not None else None,
        reranker_backend=reranker_backend,
        llm_model=getattr(getattr(pipeline, "llm", None), "model", None),
        fast_llm_model=getattr(getattr(pipeline, "fast_llm", None), "model", None),
    )

    records_by_key: Dict[str, Dict[str, Any]] = {}
    if resume and output_path is not None and output_path.exists():
        try:
            prior = json.loads(output_path.read_text(encoding="utf-8"))
            for p_idx, rec in enumerate(prior.get("records", []), start=1):
                if not rec.get("error"):
                    records_by_key[_record_key(rec, p_idx)] = rec
        except Exception:
            records_by_key = {}

    t0 = time.time()

    def _flush() -> Dict[str, Any]:
        payload = _compute_capture_summary(dataset, records_by_key, time.time() - t0, provenance)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    for idx, item in enumerate(dataset, start=1):
        key = _record_key(item, idx)
        q_id = item.get("id", f"q_{idx:02d}")
        tier = item.get("tier", "direct")
        if key in records_by_key:
            prev = records_by_key[key]
            print(
                f"[{idx}/{len(dataset)}] {q_id} ({tier}) | resumed from checkpoint "
                f"(refused={prev.get('refused')}, cited={prev.get('has_citation')})",
                flush=True,
            )
            continue

        try:
            resp = pipeline.run(item["question"], use_cache=False)
        except Exception as exc:
            _flush()
            raise RuntimeError(
                f"Capture stopped at [{idx}/{len(dataset)}] {q_id}: {exc}. "
                "Earlier results were saved; re-run the same command to resume."
            ) from exc

        has_citation = bool(_CITATION_RE.search(resp.answer))
        tel = getattr(resp, "telemetry", None) or {}
        tok = tel.get("tokens", {}) if isinstance(tel, dict) else {}
        chunks = getattr(resp, "verified_chunks", []) or []
        contexts_meta = []
        for c in chunks:
            meta = c.get("metadata", c)
            contexts_meta.append(
                {
                    "source_file": meta.get("source_file", ""),
                    "page_num": meta.get("page_num"),
                    "page_end": meta.get("page_end"),
                    "company": meta.get("company", ""),
                    "reranker_used": c.get("reranker_used"),
                }
            )

        rec = {
            "id": q_id,
            "tier": tier,
            "company": item.get("company"),
            "fiscal_year": item.get("fiscal_year"),
            "quarter": item.get("quarter"),
            "question": item["question"],
            "answer": resp.answer,
            "citations": list(getattr(resp, "citations", []) or []),
            "contexts": [c.get("text", "") for c in chunks],
            "contexts_meta": contexts_meta,
            "ground_truth": item.get("ground_truth", ""),
            "relevant_sources": item.get("relevant_sources", []),
            "refused": bool(resp.refused),
            "has_citation": has_citation,
            "retries_used": int(resp.retries_used),
            "grader_failed": bool(resp.grader_failed),
            "router_failed": bool(resp.router_failed),
            "rewriter_failed": bool(resp.rewriter_failed),
            "calculations": list(getattr(resp, "calculations", []) or []),
            "telemetry": {
                "total_ms": tel.get("total_ms", 0.0),
                "total_tokens": tok.get("total_tokens", 0),
                "stages_ms": tel.get("stages_ms", {}),
            },
        }
        records_by_key[key] = rec
        _flush()

        print(
            f"[{idx}/{len(dataset)}] {q_id} ({tier}) | refused={rec['refused']} | "
            f"cited={has_citation} | retries={rec['retries_used']} | chunks={len(chunks)} | "
            f"tokens={rec['telemetry']['total_tokens']} | {rec['telemetry']['total_ms']:.0f}ms",
            flush=True,
        )
        if idx < len(dataset) and delay_sec > 0:
            time.sleep(delay_sec)

    return _flush()


def _aggregate_score_tiers(
    scored_items: List[Dict[str, Any]],
    metric_keys: List[str],
) -> Dict[str, Any]:
    by_tier: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in scored_items:
        by_tier[str(item.get("tier", "direct"))].append(item)

    def _avg_subset(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"count": len(subset)}
        for k in metric_keys:
            vals = [float(x[k]) for x in subset if x.get(k) is not None]
            out[f"avg_{k}"] = round(sum(vals) / len(vals), 4) if vals else None
        return out

    summary = {"overall": _avg_subset(scored_items)}
    for tier_name in sorted(by_tier):
        summary[f"tier:{tier_name}"] = _avg_subset(by_tier[tier_name])
    return summary


def run_llm_judge(
    records: List[Dict[str, Any]],
    output_path: Path | None = None,
    judge_model: str | None = None,
    provider: str = "groq",
    delay_sec: float = 1.5,
    resume: bool = True,
    judge_llm: Any = None,
) -> Dict[str, Any]:
    """
    Cross-family Groq LLM-as-Judge (default: qwen/qwen3.8-27b so it differs from
    gpt-oss-120b generator) scoring Faithfulness, Completeness, Accuracy (1-5),
    and hallucination_flag with per-query checkpointing.
    """
    from crag.llm import LLMClient

    answerable = [r for r in records if r.get("tier") != "unanswerable"]
    if not answerable:
        return {"judged_count": 0, "results": []}

    resolved_model = judge_model or os.getenv("GROQ_JUDGE_MODEL", "qwen/qwen3.8-27b")
    judge = judge_llm or LLMClient(provider=provider, model=resolved_model, fast=False)
    active_model = getattr(judge, "model", resolved_model)

    judge_prompt = """You are an impartial senior financial analyst evaluating a RAG system over NSE corporate filings.
Compare the Generated Answer against the Gold Ground Truth and Retrieved Contexts.
Score each dimension from 1 to 5 (integers):
- faithfulness (1-5): Does every number, date, and claim in the answer come ONLY from Retrieved Contexts without hallucination? (If refused cleanly without fabricating numbers, faithfulness=5.)
- completeness (1-5): Did the answer cover all parts/entities/periods asked in the Question?
- accuracy (1-5): Do the figures and conclusions match the Gold Ground Truth factually? (Minor rounding or standalone vs consolidated nuance when clearly stated is still high.)
Also set:
- hallucination_flag (boolean): true if the answer invents facts/numbers absent from Retrieved Contexts, else false.
- reasoning (string): one concise sentence explaining the score.
Return ONLY valid JSON:
{"faithfulness": 5, "completeness": 5, "accuracy": 5, "hallucination_flag": false, "reasoning": "..."}"""

    prior_by_key: Dict[str, Dict[str, Any]] = {}
    if resume and output_path is not None and output_path.exists():
        try:
            prior = json.loads(output_path.read_text(encoding="utf-8"))
            for p_idx, item in enumerate(prior.get("results", []), start=1):
                if item.get("faithfulness") is not None:
                    prior_by_key[_record_key(item, p_idx)] = item
        except Exception:
            prior_by_key = {}

    def _clamp_1_5(val: Any) -> Optional[float]:
        try:
            num = float(val)
            return max(1.0, min(5.0, num))
        except (TypeError, ValueError):
            return None

    def _flush() -> Dict[str, Any]:
        ordered = [
            prior_by_key[_record_key(r, i)]
            for i, r in enumerate(answerable, start=1)
            if _record_key(r, i) in prior_by_key
        ]
        agg = _aggregate_score_tiers(ordered, ["faithfulness", "completeness", "accuracy"])
        hall_count = sum(1 for x in ordered if x.get("hallucination_flag"))
        overall = agg.get("overall", {})
        payload = {
            "judge_model": active_model,
            "judged_count": len(ordered),
            "expected_count": len(answerable),
            "avg_faithfulness": overall.get("avg_faithfulness"),
            "avg_completeness": overall.get("avg_completeness"),
            "avg_accuracy": overall.get("avg_accuracy"),
            "hallucination_count": hall_count,
            "hallucination_rate": round(hall_count / len(ordered), 4) if ordered else 0.0,
            "summary": agg,
            "results": ordered,
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    for idx, r in enumerate(answerable, start=1):
        key = _record_key(r, idx)
        q_id = r.get("id", f"q_{idx:02d}")
        tier = r.get("tier", "direct")
        if key in prior_by_key:
            prev = prior_by_key[key]
            print(
                f"  [Judge {idx}/{len(answerable)}] {q_id} ({tier}) | resumed "
                f"(F={prev.get('faithfulness')} C={prev.get('completeness')} A={prev.get('accuracy')})",
                flush=True,
            )
            continue

        ctx_preview = "\n---\n".join(c[:1500] for c in r.get("contexts", [])[:4])[:4500]
        usr = (
            f"Question: {r['question']}\n"
            f"Gold Ground Truth: {r['ground_truth']}\n"
            f"Generated Answer: {r['answer']}\n\n"
            f"Retrieved Contexts:\n{ctx_preview or '(none retrieved)'}"
        )
        try:
            res = judge.generate_json(judge_prompt, usr)
        except Exception as exc:
            _flush()
            raise RuntimeError(
                f"LLM Judge stopped at [{idx}/{len(answerable)}] {q_id}: {exc}. "
                "Earlier grades were saved; re-run to resume."
            ) from exc

        entry = {
            "id": q_id,
            "tier": tier,
            "question": r["question"],
            "refused": bool(r.get("refused")),
            "faithfulness": _clamp_1_5(res.get("faithfulness")),
            "completeness": _clamp_1_5(res.get("completeness")),
            "accuracy": _clamp_1_5(res.get("accuracy")),
            "hallucination_flag": bool(res.get("hallucination_flag", False)),
            "reasoning": str(res.get("reasoning", "")).strip(),
        }
        prior_by_key[key] = entry
        _flush()
        print(
            f"  [Judge {idx}/{len(answerable)}] {q_id} ({tier}) | "
            f"F={entry['faithfulness']} C={entry['completeness']} A={entry['accuracy']} | "
            f"hall={entry['hallucination_flag']}",
            flush=True,
        )
        if idx < len(answerable) and delay_sec > 0:
            time.sleep(delay_sec)

    return _flush()


def format_generation_tables(
    capture: Optional[Dict[str, Any]] = None,
    auto: Optional[Dict[str, Any]] = None,
    judge: Optional[Dict[str, Any]] = None,
) -> str:
    """Render concise terminal tables across Capture, Deterministic Auto, and LLM Judge."""
    sections: List[str] = []

    if capture:
        sections.append(
            "\n=== E2E CRAG Capture Summary ===\n"
            f"  Queries: {capture.get('total_queries', 0)}/{capture.get('expected_queries', 0)} | "
            f"Citation Coverage: {capture.get('citation_coverage', 0.0):.2%} | "
            f"Refusal Acc: {capture.get('refusal_accuracy') if capture.get('refusal_accuracy') is not None else 'N/A'} | "
            f"Avg Retries: {capture.get('avg_retries', 0.0):.2f}\n"
            f"  Tokens: {capture.get('total_tokens', 0):,} | "
            f"Avg Latency: {capture.get('avg_latency_ms', 0.0):.0f}ms | "
            f"Failures (G/R/Rw): {capture.get('grader_failures', 0)}/{capture.get('router_failures', 0)}/{capture.get('rewriter_failures', 0)}"
        )

    if auto:
        ov = auto.get("overall", {})
        lines = [
            "\n=== Deterministic Financial Auto-Metrics ===",
            f"  Answerable N={ov.get('answerable_count', 0)} | Unanswerable N={ov.get('unanswerable_count', 0)}",
            f"  Citation Presence   : {ov.get('citation_presence', 0.0):.2%}",
            f"  Citation Source Hit : {ov.get('citation_source_hit', 0.0):.2%}",
            f"  Citation Consistency: {ov.get('citation_consistency', 0.0):.2%}",
            f"  Refusal Accuracy    : {ov.get('refusal_accuracy') if ov.get('refusal_accuracy') is not None else 'N/A'} "
            f"(False Refusals: {ov.get('false_refusal_rate', 0.0):.2%})",
            f"  Calculator Usage    : {ov.get('calc_usage_rate', 0.0):.2%} (Errors: {ov.get('calc_error_count', 0)})",
            f"  Latency p50 / p95   : {ov.get('p50_latency_ms', 0.0):.0f}ms / {ov.get('p95_latency_ms', 0.0):.0f}ms",
        ]

        def _pct(val: Any) -> str:
            return f"{val:.2%}" if val is not None else "N/A"

        for tk, tv in sorted((auto.get("by_tier") or {}).items()):
            lines.append(
                f"  tier:{tk:<13} n={tv.get('count', 0):<3} "
                f"cite_hit={_pct(tv.get('citation_source_hit'))} "
                f"consist={_pct(tv.get('citation_consistency'))} "
                f"retries={tv.get('avg_retries', 0.0):.2f}"
            )
        sections.append("\n".join(lines))

    if judge:
        lines = [
            f"\n=== LLM-as-Judge Summary ({judge.get('judge_model', '')} · N={judge.get('judged_count', 0)}/{judge.get('expected_count', 0)}) ===",
            f"  Faithfulness: {judge.get('avg_faithfulness')} / 5  | "
            f"Completeness: {judge.get('avg_completeness')} / 5  | "
            f"Accuracy: {judge.get('avg_accuracy')} / 5  | "
            f"Hallucinations: {judge.get('hallucination_count', 0)} ({judge.get('hallucination_rate', 0.0):.1%})",
        ]
        for tk, tv in sorted((judge.get("summary") or {}).items()):
            if tk.startswith("tier:"):
                lines.append(
                    f"  {tk:<16} n={tv.get('count', 0):<3} "
                    f"F={tv.get('avg_faithfulness')} C={tv.get('avg_completeness')} A={tv.get('avg_accuracy')}"
                )
        sections.append("\n".join(lines))

    return "\n".join(sections)
