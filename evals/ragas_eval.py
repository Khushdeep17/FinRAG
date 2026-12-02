import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from crag.pipeline import FinCRAGPipeline

_CITATION_RE = re.compile(r"[\[【][^\]\[【】]+\|\s*Pg\s*\d+[\]】]", re.IGNORECASE)


def evaluate_crag_guardrails(
    pipeline: FinCRAGPipeline,
    dataset_path: Path,
) -> Dict[str, Any]:
    """
    Run FinCRAGPipeline over a golden dataset and measure:
    - Citation coverage on answerable queries
    - Refusal accuracy on unanswerable queries
    - Average rewrite retries
    Also saves predictions for RAGAS evaluation.
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    records: List[Dict[str, Any]] = []
    answerable_total = 0
    cited_count = 0
    unanswerable_total = 0
    refused_correctly = 0
    total_retries = 0

    for idx, item in enumerate(dataset, start=1):
        resp = pipeline.run(item["question"])
        tier = item.get("tier", "direct")
        has_citation = bool(_CITATION_RE.search(resp.answer))
        total_retries += resp.retries_used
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
                "calculations": resp.calculations,
            }
        )

    metrics = {
        "total_queries": len(dataset),
        "citation_coverage": round(cited_count / max(1, answerable_total), 4),
        "refusal_accuracy": round(refused_correctly / max(1, unanswerable_total), 4)
        if unanswerable_total
        else None,
        "avg_retries": round(total_retries / max(1, len(dataset)), 4),
        "records": records,
    }
    return metrics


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
