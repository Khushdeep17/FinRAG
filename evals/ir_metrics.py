import json
import math
import os
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple, Union


def select_dataset_subset(dataset: List[dict], limit_per_tier: int | None) -> List[dict]:
    """Select up to limit_per_tier records per tier while preserving order."""
    if limit_per_tier is None:
        return dataset
    counts: Dict[str, int] = defaultdict(int)
    selected: List[dict] = []
    for item in dataset:
        tier = str(item.get("tier", "direct"))
        if counts[tier] < limit_per_tier:
            selected.append(item)
            counts[tier] += 1
    return selected


def build_eval_provenance(
    artifacts_dir: str | Path = "./data/processed",
    embedding_model: str | None = None,
    reranker_backend: str | None = None,
    llm_model: str | None = None,
    fast_llm_model: str | None = None,
) -> Dict[str, Any]:
    """Capture git commit, index manifest hash, active models, reranker backend, and UTC timestamp."""
    try:
        git_commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        git_commit = "unknown"
        dirty = False

    manifest_path = Path(artifacts_dir) / "index_manifest.json"
    chunk_ids_hash = ""
    if manifest_path.exists():
        try:
            chunk_ids_hash = json.loads(manifest_path.read_text(encoding="utf-8")).get("chunk_ids_hash", "")
        except Exception:
            chunk_ids_hash = ""

    return {
        "git_commit": git_commit,
        "git_dirty": dirty,
        "chunk_ids_hash": chunk_ids_hash,
        "embedding_model": embedding_model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        "llm_model": llm_model,
        "fast_llm_model": fast_llm_model,
        "reranker_backend": reranker_backend,
        "date": datetime.now(timezone.utc).isoformat(),
    }


@dataclass(frozen=True)
class SourceSpan:
    source_file: str
    page_start: int
    page_end: int


SourceRef = Union[str, SourceSpan]


def _to_span(item: Union[dict, SourceSpan, str]) -> SourceRef:
    """Normalize a retrieved chunk or ground-truth source to a SourceSpan or legacy key."""
    if isinstance(item, (str, SourceSpan)):
        return item
    meta = item.get("metadata", item)
    source_file = str(meta.get("source_file", ""))
    raw_start = meta.get("page_num")
    raw_end = meta.get("page_end")
    try:
        start = int(raw_start)
        end = int(raw_end) if raw_end is not None else start
        return SourceSpan(source_file=source_file, page_start=start, page_end=max(start, end))
    except (TypeError, ValueError):
        return f"{source_file}::{raw_start or ''}"


def _is_hit(retrieved_item: SourceRef, gold_item: SourceRef) -> bool:
    if isinstance(retrieved_item, SourceSpan) and isinstance(gold_item, SourceSpan):
        return (
            retrieved_item.source_file == gold_item.source_file
            and retrieved_item.page_start <= gold_item.page_start <= retrieved_item.page_end
        )
    return retrieved_item == gold_item


def recall_at_k(retrieved: Sequence[SourceRef], relevant: Iterable[SourceRef], k: int) -> float:
    rel_list = list(relevant)
    if not rel_list:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for g in rel_list if any(_is_hit(r, g) for r in top_k))
    return hits / len(rel_list)


def precision_at_k(retrieved: Sequence[SourceRef], relevant: Iterable[SourceRef], k: int) -> float:
    rel_list = list(relevant)
    if k <= 0 or not rel_list:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for r in top_k if any(_is_hit(r, g) for g in rel_list))
    return hits / k


def mrr(retrieved: Sequence[SourceRef], relevant: Iterable[SourceRef]) -> float:
    rel_list = list(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if any(_is_hit(doc_id, g) for g in rel_list):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[SourceRef], relevant: Iterable[SourceRef], k: int) -> float:
    rel_list = list(relevant)
    if not rel_list:
        return 0.0
    dcg = 0.0
    covered_indices: Set[int] = set()
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        newly_covered = [
            idx for idx, g in enumerate(rel_list)
            if idx not in covered_indices and _is_hit(doc_id, g)
        ]
        if newly_covered:
            dcg += 1.0 / math.log2(rank + 1)
            covered_indices.update(newly_covered)

    ideal_hits = min(len(rel_list), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def compute_ir_summary(
    records: List[Tuple[Sequence[SourceRef], Iterable[SourceRef], str]],
    ks: Iterable[int] = (5, 10),
) -> Dict[str, dict]:
    """
    Compute overall and tier-wise IR metrics.
    Each record is (retrieved_sources, relevant_sources, tier).
    """
    normalized = [(list(ret), list(rel), tier) for ret, rel, tier in records]
    answerable = [r for r in normalized if r[1]]
    if not answerable:
        return {}

    def _agg(subset: List[Tuple[List[SourceRef], List[SourceRef], str]]) -> dict:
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


def format_ir_table(ablation_results: Dict[str, Any]) -> str:
    """Format retrieval ablation summary as a readable terminal comparison table."""
    mode_order = ("dense", "sparse", "hybrid_rrf", "hybrid_rerank")
    lines = [
        "\n=== Retrieval Evaluation Summary (Answerable Queries) ===",
        f"{'Mode':<16} {'N':>4} {'R@5':>8} {'R@10':>8} {'P@5':>8} {'MRR':>8} {'NDCG@10':>9} {'Time':>8}",
        "-" * 75,
    ]
    for mode_key in mode_order:
        entry = ablation_results.get(mode_key)
        if not isinstance(entry, dict) or "overall" not in entry:
            continue
        ov = entry["overall"]
        lines.append(
            f"{mode_key:<16} {ov.get('count', 0):>4} "
            f"{ov.get('recall@5', 0.0):>8.4f} {ov.get('recall@10', 0.0):>8.4f} "
            f"{ov.get('precision@5', 0.0):>8.4f} {ov.get('mrr', 0.0):>8.4f} "
            f"{ov.get('ndcg@10', 0.0):>9.4f} {entry.get('elapsed_sec', 0.0):>7.2f}s"
        )

    best_key = "hybrid_rerank" if "hybrid_rerank" in ablation_results else (
        "hybrid_rrf" if "hybrid_rrf" in ablation_results else None
    )
    if best_key and isinstance(ablation_results.get(best_key), dict):
        lines.append(f"\n--- {best_key} Tier Breakdown ---")
        for tier_key in sorted(k for k in ablation_results[best_key] if k.startswith("tier:")):
            tv = ablation_results[best_key][tier_key]
            lines.append(
                f"  {tier_key:<16} n={tv.get('count', 0):<3} "
                f"R@5={tv.get('recall@5', 0.0):.4f}  R@10={tv.get('recall@10', 0.0):.4f}  "
                f"MRR={tv.get('mrr', 0.0):.4f}  NDCG@10={tv.get('ndcg@10', 0.0):.4f}"
            )
    return "\n".join(lines)


def run_retrieval_ablation(
    dataset_path: Path,
    qdrant_path: str | None = None,
    artifacts_dir: str = "./data/processed",
    top_k_candidates: int = 25,
    include_reranker: bool = True,
    reranker_model: str | None = None,
    prefer_cohere: bool = False,
    allow_reranker_fallback: bool = False,
    cohere_min_interval_sec: float | None = None,
    modes: Sequence[str] | None = None,
    resume: bool = True,
    limit_per_tier: int | None = None,
    output_path: Path | None = None,
) -> Dict[str, dict]:
    """
    Benchmark Dense vs Sparse vs Hybrid vs Hybrid + Cross-Encoder Reranker
    on the golden dataset (oracle metadata filters from the dataset), saving
    results incrementally after each mode so interrupted runs resume cleanly.
    """
    import time
    from retrieval.pipeline import FinRAGRetriever

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = select_dataset_subset(json.load(f), limit_per_tier)

    all_configs = [
        ("dense", "dense", False),
        ("sparse", "sparse", False),
        ("hybrid_rrf", "hybrid", False),
    ]
    if include_reranker:
        all_configs.append(("hybrid_rerank", "hybrid", True))

    if modes is not None:
        selected = set(modes)
        configs = [cfg for cfg in all_configs if cfg[0] in selected]
    else:
        configs = all_configs

    ablation_results: Dict[str, Any] = {}
    if resume and output_path is not None and output_path.exists():
        try:
            prior = json.loads(output_path.read_text(encoding="utf-8"))
            if isinstance(prior, dict):
                ablation_results = prior
        except Exception:
            ablation_results = {}

    prior_prov = ablation_results.get("provenance") or {}
    used_embedding_model: str | None = prior_prov.get("embedding_model")
    used_reranker_backend: str = prior_prov.get("reranker_backend") or "off"

    answerable_items = [d for d in dataset if d.get("relevant_sources")]
    print(
        f"[Retrieval Eval] {len(answerable_items)} answerable queries "
        f"(out of {len(dataset)} total) | reranker_prefer_cohere={prefer_cohere}",
        flush=True,
    )

    def _save_progress() -> None:
        ablation_results["provenance"] = build_eval_provenance(
            artifacts_dir=artifacts_dir,
            embedding_model=used_embedding_model,
            reranker_backend=used_reranker_backend,
        )
        if output_path is None:
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(ablation_results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    for label, mode, use_rerank in configs:
        prior_entry = ablation_results.get(label)
        if (
            resume
            and isinstance(prior_entry, dict)
            and (prior_entry.get("overall") or {}).get("count") == len(answerable_items)
        ):
            print(
                f"[{label}] loaded from checkpoint -> "
                f"Recall@5={prior_entry.get('overall', {}).get('recall@5')}",
                flush=True,
            )
            continue

        t0 = time.time()
        retriever_kwargs: Dict[str, Any] = {
            "qdrant_path": qdrant_path,
            "artifacts_dir": artifacts_dir,
            "reranker_model": reranker_model,
            "use_reranker": use_rerank,
            "reranker_prefer_cohere": prefer_cohere,
            "reranker_allow_fallback": allow_reranker_fallback,
        }
        if use_rerank and cohere_min_interval_sec is not None:
            retriever_kwargs["cohere_min_interval_sec"] = cohere_min_interval_sec

        retriever = FinRAGRetriever(**retriever_kwargs)
        used_embedding_model = getattr(retriever, "embedding_model", used_embedding_model)
        if use_rerank and getattr(retriever, "reranker", None) is not None:
            used_reranker_backend = getattr(retriever.reranker, "backend_label", used_reranker_backend)
        records: List[Tuple[List[SourceRef], Set[SourceRef], str]] = []
        try:
            for idx, item in enumerate(answerable_items, start=1):
                rel_keys = {_to_span(s) for s in item.get("relevant_sources", [])}
                hits = retriever.retrieve(
                    query=item["question"],
                    top_k_candidates=top_k_candidates,
                    top_n=10,
                    company=item.get("company"),
                    fiscal_year=item.get("fiscal_year"),
                    quarter=item.get("quarter"),
                    mode=mode,
                )
                ret_keys = [_to_span(h) for h in hits]
                records.append((ret_keys, rel_keys, item.get("tier", "direct")))
                if idx == len(answerable_items) or idx % 8 == 0 or use_rerank:
                    r5 = recall_at_k(ret_keys, rel_keys, 5)
                    q_id = item.get("id", f"q_{idx:02d}")
                    print(
                        f"  [{label} {idx}/{len(answerable_items)}] {q_id} ({item.get('tier', 'direct')}) "
                        f"R@5={r5:.2f}",
                        flush=True,
                    )
        finally:
            retriever.store.client.close()

        summary = compute_ir_summary(records)
        summary["elapsed_sec"] = round(time.time() - t0, 2)
        ablation_results[label] = summary
        _save_progress()
        print(
            f"[{label}] done in {summary['elapsed_sec']}s -> "
            f"R@5={summary.get('overall', {}).get('recall@5')} | "
            f"R@10={summary.get('overall', {}).get('recall@10')} | "
            f"MRR={summary.get('overall', {}).get('mrr')}",
            flush=True,
        )

    _save_progress()
    return ablation_results
