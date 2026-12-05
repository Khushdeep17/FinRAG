import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from crag.pipeline import FinCRAGPipeline
from evals.ir_metrics import build_eval_provenance, select_dataset_subset

_CITATION_RE = re.compile(
    r"[\[【\(][^\]\[【】\(\)\|]+\|\s*Pg\.?\s*\d+(?:\s*[-–]\s*\d+)?[\]】\)]",
    re.IGNORECASE,
)


def evaluate_crag_guardrails(
    pipeline: FinCRAGPipeline,
    dataset_path: Path,
    limit_per_tier: int | None = None,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    """
    Run FinCRAGPipeline over a golden dataset and measure:
    - Citation coverage on answerable queries
    - Refusal accuracy on unanswerable queries
    - Average rewrite retries
    Also saves predictions for RAGAS evaluation.
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = select_dataset_subset(json.load(f), limit_per_tier)

    t0 = time.time()

    records: List[Dict[str, Any]] = []
    answerable_total = 0
    cited_count = 0
    unanswerable_total = 0
    refused_correctly = 0
    total_retries = 0
    grader_failures = 0
    router_failures = 0
    rewriter_failures = 0

    for idx, item in enumerate(dataset, start=1):
        resp = pipeline.run(item["question"], use_cache=False)
        tier = item.get("tier", "direct")
        has_citation = bool(_CITATION_RE.search(resp.answer))
        total_retries += resp.retries_used
        if resp.grader_failed:
            grader_failures += 1
        if resp.router_failed:
            router_failures += 1
        if resp.rewriter_failed:
            rewriter_failures += 1
        print(
            f"[{idx}/{len(dataset)}] {tier} | refused={resp.refused} | cited={has_citation} | retries={resp.retries_used}",
            flush=True,
        )
        time.sleep(0.5)

        if tier == "unanswerable":
            unanswerable_total += 1
            if resp.refused:
                refused_correctly += 1
        else:
            answerable_total += 1
            if has_citation and not resp.refused:
                cited_count += 1

        records.append(
            {
                "question": item["question"],
                "answer": resp.answer,
                "contexts": [c.get("text", "") for c in resp.verified_chunks],
                "ground_truth": item.get("ground_truth", ""),
                "tier": tier,
                "refused": resp.refused,
                "has_citation": has_citation,
                "retries_used": resp.retries_used,
                "grader_failed": resp.grader_failed,
                "router_failed": resp.router_failed,
                "rewriter_failed": resp.rewriter_failed,
                "calculations": resp.calculations,
            }
        )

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

    metrics = {
        "total_queries": len(dataset),
        "citation_coverage": round(cited_count / max(1, answerable_total), 4),
        "refusal_accuracy": round(refused_correctly / max(1, unanswerable_total), 4)
        if unanswerable_total
        else None,
        "avg_retries": round(total_retries / max(1, len(dataset)), 4),
        "grader_failures": grader_failures,
        "router_failures": router_failures,
        "rewriter_failures": rewriter_failures,
        "elapsed_sec": round(time.time() - t0, 2),
        "provenance": provenance,
        "records": records,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def run_llm_judge(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Lightweight Groq-native LLM-as-Judge evaluation (1-5 scale) for Faithfulness,
    Completeness, and Factual Accuracy — works without OpenAI API keys.
    """
    from crag.llm import LLMClient

    judge = LLMClient(provider="groq", fast=True)
    answerable = [r for r in records if r.get("tier") != "unanswerable"]
    if not answerable:
        return {}

    judge_prompt = """You are an impartial financial RAG evaluator.
Score the generated answer against the ground truth and retrieved contexts on a 1 to 5 integer scale:
- faithfulness (1-5): Does the answer rely ONLY on retrieved context without hallucinating facts/numbers?
- completeness (1-5): Did it answer all parts of the question?
- accuracy (1-5): Does it match the ground truth figures/facts?
Return valid JSON:
{"faithfulness": 5, "completeness": 5, "accuracy": 5}"""

    scores = {"faithfulness": [], "completeness": [], "accuracy": []}
    for idx, r in enumerate(answerable, start=1):
        ctx_preview = "\n---\n".join(c[:1000] for c in r.get("contexts", [])[:3])
        usr = (
            f"Question: {r['question']}\n"
            f"Ground Truth: {r['ground_truth']}\n"
            f"Generated Answer: {r['answer']}\n\n"
            f"Retrieved Contexts:\n{ctx_preview}"
        )
        try:
            res = judge.generate_json(judge_prompt, usr)
            for k in scores:
                if k in res:
                    scores[k].append(float(res[k]))
        except Exception:
            continue
        time.sleep(0.5)

    return {
        f"avg_{k}": round(sum(v) / len(v), 2) if v else None
        for k, v in scores.items()
    } | {"judged_count": len(scores["faithfulness"])}


def run_ragas_benchmark(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluate answerable CRAG outputs using RAGAS metrics:
    ContextPrecision, ContextRecall, Faithfulness, AnswerRelevancy.
    Requires OPENAI_API_KEY or a LangChain-wrapped LLM/Embeddings configured for RAGAS.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    answerable = [r for r in records if r.get("tier") != "unanswerable" and r.get("contexts")]
    if not answerable:
        return {"error": "No answerable records with contexts available for RAGAS."}

    hf_dataset = Dataset.from_dict(
        {
            "question": [r["question"] for r in answerable],
            "answer": [r["answer"] for r in answerable],
            "contexts": [r["contexts"] for r in answerable],
            "ground_truth": [r["ground_truth"] for r in answerable],
        }
    )

    result = evaluate(
        hf_dataset,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
    )
    return dict(result)
