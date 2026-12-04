import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

from crag.telemetry import stage_timer
from ingestion.metadata import ChildChunk, ParentChunk
from retrieval.embedder import BGEEmbedder, BM25SparseVectorizer
from retrieval.reranker import SmartReranker
from retrieval.vector_store import QdrantHybridStore, load_parent_store, save_parent_store


class FinRAGRetriever:
    """End-to-end indexing and hybrid + reranking retrieval pipeline."""

    def __init__(
        self,
        qdrant_path: str | None = None,
        collection_name: str | None = None,
        artifacts_dir: str = "./data/processed",
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        use_dense: bool = True,
        use_reranker: bool = True,
    ):
        qdrant_path = qdrant_path or os.getenv("QDRANT_PATH", "./qdrant_indexes/bge_base_en_v1_5")
        collection_name = collection_name or os.getenv("QDRANT_COLLECTION", "finrag_filings")
        self.qdrant_path = qdrant_path
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
        self.artifacts_dir = Path(artifacts_dir)
        self.sparse_path = self.artifacts_dir / "bm25_sparse.json"
        self.parent_store_path = self.artifacts_dir / "parent_store.json"

        self.embedder = BGEEmbedder(model_name=embedding_model) if use_dense else None
        dense_dim = (
            getattr(
                self.embedder.model,
                "get_embedding_dimension",
                self.embedder.model.get_sentence_embedding_dimension,
            )()
            if self.embedder is not None
            else 768
        )
        self.store = QdrantHybridStore(
            collection_name=collection_name,
            path=qdrant_path,
            dense_dim=dense_dim,
        )
        self.sparse = (
            BM25SparseVectorizer.load(self.sparse_path)
            if self.sparse_path.exists()
            else BM25SparseVectorizer()
        )
        self.parent_store: Dict[str, dict] = (
            load_parent_store(self.parent_store_path)
            if self.parent_store_path.exists()
            else {}
        )
        self.reranker = SmartReranker(local_model=reranker_model) if use_reranker else None
        self._search_lock = threading.Lock()

    def index(self, parents: List[ParentChunk], children: List[ChildChunk], recreate: bool = False) -> None:
        """Fit BM25 sparse vectorizer, embed children with dense model, and upsert into Qdrant."""
        if self.embedder is None:
            raise ValueError("Cannot index without dense embedder (set use_dense=True).")
        texts = [c.text for c in children]
        if recreate or not self.sparse.vocab:
            self.sparse.fit(texts)
            self.sparse.save(self.sparse_path)

        dense_vecs = self.embedder.encode_passages(texts)
        sparse_vecs = [self.sparse.transform_document(t) for t in texts]

        self.store.ensure_collection(recreate=recreate)
        self.store.upsert_children(children, dense_vecs, sparse_vecs)

        if recreate:
            self.parent_store = {p.parent_id: p.model_dump() for p in parents}
        else:
            for p in parents:
                self.parent_store[p.parent_id] = p.model_dump()

        merged_parents = [ParentChunk(**v) for v in self.parent_store.values()]
        save_parent_store(merged_parents, self.parent_store_path)

    def retrieve(
        self,
        query: str,
        top_k_candidates: int = 25,
        top_n: int = 5,
        company: Optional[str] = None,
        fiscal_year: Optional[str] = None,
        quarter: Optional[str] = None,
        doc_type: Optional[str] = None,
        mode: str = "hybrid",
    ) -> List[dict]:
        """Execute metadata-filtered retrieval (dense/sparse/hybrid) with optional cross-encoder reranking."""
        with stage_timer("retrieval"):
            with self._search_lock:
                if self.embedder is None:
                    mode = "sparse"
                    q_dense = []
                else:
                    q_dense = self.embedder.encode_query(query)
                q_sparse = self.sparse.transform_query(query)

                candidates = self.store.hybrid_search(
                    query_dense=q_dense,
                    query_sparse=q_sparse,
                    top_k=top_k_candidates,
                    company=company,
                    fiscal_year=fiscal_year,
                    quarter=quarter,
                    doc_type=doc_type,
                    mode=mode,
                )

        if self.reranker is not None:
            with stage_timer("reranking"):
                return self.reranker.rerank(
                    query=query,
                    candidates=candidates,
                    parent_store=self.parent_store or None,
                    top_n=top_n,
                )

        if not self.parent_store:
            return candidates[:top_n]

        seen_parents = set()
        expanded: List[dict] = []
        for item in candidates:
            pid = item.get("parent_id")
            if pid and pid in self.parent_store and pid not in seen_parents:
                seen_parents.add(pid)
                parent_record = self.parent_store[pid]
                expanded.append(
                    {
                        "parent_id": pid,
                        "chunk_id": item.get("chunk_id"),
                        "text": parent_record["text"],
                        "child_text": item["text"],
                        "rrf_score": item.get("rrf_score", 0.0),
                        "metadata": parent_record["metadata"],
                    }
                )
            elif not pid or pid not in self.parent_store:
                expanded.append(item)

            if len(expanded) >= top_n:
                break

        return expanded
