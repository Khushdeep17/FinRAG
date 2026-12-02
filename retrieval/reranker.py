import os
from typing import Dict, List

import torch
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """
    Reranks hybrid search candidates (top-25) using a Cross-Encoder (default BAAI/bge-reranker-v2-m3)
    and resolves child chunks back to deduplicated parent contexts.
    """

    def __init__(self, model_name: str | None = None, device: str | None = None):
        model_name = model_name or os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self,
        query: str,
        candidates: List[dict],
        parent_store: Dict[str, dict] | None = None,
        top_n: int = 5,
    ) -> List[dict]:
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)

        scored = []
        for candidate, score in zip(candidates, scores):
            item = dict(candidate)
            item["rerank_score"] = float(score)
            scored.append(item)

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)

        if parent_store is None:
            return scored[:top_n]

        # Expand child hits to unique parent chunks while preserving top rerank order
        seen_parents = set()
        expanded: List[dict] = []
        for item in scored:
            pid = item.get("parent_id")
            if pid and pid in parent_store and pid not in seen_parents:
                seen_parents.add(pid)
                parent_record = parent_store[pid]
                expanded.append(
                    {
                        "parent_id": pid,
                        "chunk_id": item.get("chunk_id"),
                        "text": parent_record["text"],
                        "child_text": item["text"],
                        "rerank_score": item["rerank_score"],
                        "rrf_score": item.get("rrf_score", 0.0),
                        "metadata": parent_record["metadata"],
                    }
                )
            elif not pid or pid not in parent_store:
                expanded.append(item)

            if len(expanded) >= top_n:
                break

        return expanded
