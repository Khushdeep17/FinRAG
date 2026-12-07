import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from qdrant_client import QdrantClient, models

from ingestion.metadata import ChildChunk, ParentChunk


class QdrantHybridStore:
    """
    Qdrant hybrid vector store combining dense semantic vectors (BAAI/bge-base-en-v1.5)
    and sparse lexical vectors (BM25) with metadata filtering and RRF fusion.
    """

    def __init__(
        self,
        collection_name: str = "finrag_filings",
        path: Optional[str] = "./qdrant_storage",
        url: Optional[str] = None,
        dense_dim: int = 768,
    ):
        self.collection_name = collection_name
        self.dense_dim = dense_dim
        if url:
            self.client = QdrantClient(url=url)
        else:
            self.client = QdrantClient(path=path, force_disable_check_same_thread=True)

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        modifier=models.Modifier.NONE,
                    )
                },
            )

    def upsert_children(
        self,
        children: List[ChildChunk],
        dense_vectors: List[List[float]],
        sparse_vectors: List[Tuple[List[int], List[float]]],
        batch_size: int = 64,
    ) -> None:
        self.ensure_collection(recreate=False)

        points: List[models.PointStruct] = []
        for child, d_vec, (s_idx, s_val) in zip(children, dense_vectors, sparse_vectors):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, child.chunk_id))
            payload = {
                "chunk_id": child.chunk_id,
                "parent_id": child.parent_id,
                "text": child.text,
                **child.metadata.model_dump(),
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": d_vec,
                        "sparse": models.SparseVector(indices=s_idx, values=s_val),
                    },
                    payload=payload,
                )
            )

        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )

    @staticmethod
    def build_filter(
        company: Optional[str] = None,
        fiscal_year: Optional[str] = None,
        quarter: Optional[str] = None,
        doc_type: Optional[str] = None,
    ) -> Optional[models.Filter]:
        conditions = []
        if company:
            conditions.append(
                models.FieldCondition(key="company", match=models.MatchValue(value=company.upper()))
            )
        if fiscal_year:
            conditions.append(
                models.FieldCondition(key="fiscal_year", match=models.MatchValue(value=fiscal_year.upper()))
            )
        if quarter:
            conditions.append(
                models.FieldCondition(key="quarter", match=models.MatchValue(value=quarter.upper()))
            )
        if doc_type:
            conditions.append(
                models.FieldCondition(key="doc_type", match=models.MatchValue(value=doc_type))
            )
        return models.Filter(must=conditions) if conditions else None

    def hybrid_search(
        self,
        query_dense: List[float],
        query_sparse: Tuple[List[int], List[float]],
        top_k: int = 25,
        company: Optional[str] = None,
        fiscal_year: Optional[str] = None,
        quarter: Optional[str] = None,
        doc_type: Optional[str] = None,
        mode: str = "hybrid",
    ) -> List[dict]:
        """
        Run retrieval over Qdrant with optional metadata filtering.
        mode: 'hybrid' (dense + sparse via RRF), 'dense', or 'sparse'.
        """
        query_filter = self.build_filter(
            company=company,
            fiscal_year=fiscal_year,
            quarter=quarter,
            doc_type=doc_type,
        )
        s_idx, s_val = query_sparse

        if mode == "dense":
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_dense,
                using="dense",
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        elif mode == "sparse":
            if not s_idx:
                return []
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=models.SparseVector(indices=s_idx, values=s_val),
                using="sparse",
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        else:
            prefetch = [
                models.Prefetch(
                    query=query_dense,
                    using="dense",
                    limit=top_k * 2,
                    filter=query_filter,
                )
            ]
            if s_idx:
                prefetch.append(
                    models.Prefetch(
                        query=models.SparseVector(indices=s_idx, values=s_val),
                        using="sparse",
                        limit=top_k * 2,
                        filter=query_filter,
                    )
                )

            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )

        results: List[dict] = []
        for pt in response.points:
            payload = dict(pt.payload or {})
            payload["rrf_score"] = float(pt.score)
            results.append(payload)
        return results


def save_parent_store(parents: List[ParentChunk], path: Path) -> None:
    """Persist parent_id -> ParentChunk lookup JSON for Parent-Document expansion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    store = {p.parent_id: p.model_dump() for p in parents}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)


def load_parent_store(path: Path) -> Dict[str, dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
