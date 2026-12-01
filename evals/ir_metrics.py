import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple



def _source_key(item: dict) -> str:
    """Normalize a retrieved chunk or ground-truth source to 'source_file::page_num'."""
    meta = item.get("metadata", item)
    return f"{meta.get('source_file', '')}::{meta.get('page_num', '')}"


def recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / k


def mrr(retrieved: List[str], relevant: Set[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    seen: Set[str] = set()
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant and doc_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(doc_id)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def compute_ir_summary(
    records: List[Tuple[List[str], Set[str], str]],
    ks: Iterable[int] = (5, 10),
) -> Dict[str, dict]:
    """
    Compute overall and tier-wise IR metrics.
    Each record is (retrieved_source_keys, relevant_source_keys, tier).
    """
    answerable = [r for r in records if r[1]]
    if not answerable:
        return {}

    def _agg(subset: List[Tuple[List[str], Set[str], str]]) -> dict:
        n = len(subset)
        out = {
            "count": n,
            "mrr": round(sum(mrr(ret, rel) for ret, rel, _ in subset) / n, 4),
            "ndcg@10": round(sum(ndcg_at_k(ret, rel, 10) for ret, rel, _ in subset) / n, 4),
        }
        for k in ks:
            out[f"recall@{k}"] = round(sum(recall_at_k(ret, rel, k) for ret, rel, _ in subset) / n, 4)
            out[f"precision@{k}"] = round(sum(precision_at_k(ret, rel, k) for ret, rel, _ in subset) / n, 4)
        return out

    summary: Dict[str, dict] = {"overall": _agg(answerable)}
    tiers = sorted({tier for _, _, tier in answerable})
    for tier in tiers:
        tier_subset = [r for r in answerable if r[2] == tier]
        if tier_subset:
            summary[f"tier:{tier}"] = _agg(tier_subset)
    return summary


def run_retrieval_ablation(
    dataset_path: Path,
    qdrant_path: str = "./qdrant_storage",
    artifacts_dir: str = "./data/processed",
) -> Dict[str, dict]:
    """
    Benchmark Dense vs Sparse vs Hybrid vs Hybrid + Cross-Encoder Reranker
    on the golden dataset.
    """
    from retrieval.pipeline import FinRAGRetriever

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    retriever = FinRAGRetriever(
        qdrant_path=qdrant_path,
        artifacts_dir=artifacts_dir,
        use_reranker=True,
    )
    reranker_backup = retriever.reranker

    configs = [
        ("dense", "dense", False),
        ("sparse", "sparse", False),
        ("hybrid_rrf", "hybrid", False),
        ("hybrid_rerank", "hybrid", True),
    ]

    ablation_results: Dict[str, dict] = {}
    for label, mode, use_rerank in configs:
        retriever.reranker = reranker_backup if use_rerank else None
        records: List[Tuple[List[str], Set[str], str]] = []

        for item in dataset:
            rel_keys = {_source_key(s) for s in item.get("relevant_sources", [])}
            if not rel_keys:
                continue

            hits = retriever.retrieve(
                query=item["question"],
                top_k_candidates=25,
                top_n=10,
                company=item.get("company"),
                fiscal_year=item.get("fiscal_year"),
                quarter=item.get("quarter"),
                mode=mode,
            )
            ret_keys = [_source_key(h) for h in hits]
            records.append((ret_keys, rel_keys, item.get("tier", "direct")))

        ablation_results[label] = compute_ir_summary(records)

    retriever.reranker = reranker_backup
    return ablation_results
