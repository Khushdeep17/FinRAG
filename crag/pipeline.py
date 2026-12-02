from typing import Any, Dict, List
from pydantic import BaseModel

from crag.generator import generate_grounded_answer
from crag.grader import grade_chunks, rewrite_query
from crag.llm import LLMClient
from crag.router import SubQuery, route_and_decompose
from retrieval.pipeline import FinRAGRetriever


class CRAGResponse(BaseModel):
    query: str
    answer: str
    citations: List[str]
    sub_queries: List[SubQuery]
    calculations: List[Dict[str, Any]]
    retries_used: int
    refused: bool
    verified_chunks: List[dict]


class FinCRAGPipeline:
    """
    Corrective RAG (CRAG) orchestrator:
    Route/Decompose -> Hybrid Search + Rerank -> Grade Relevance -> (Rewrite & Retry) -> Grounded Generate + Math Tool.
    """

    def __init__(
        self,
        retriever: FinRAGRetriever,
        llm: LLMClient | None = None,
        fast_llm: LLMClient | None = None,
        max_rewrites: int = 1,
        top_k_candidates: int = 25,
        top_n_per_subquery: int = 3,
    ):
        self.retriever = retriever
        self.llm = llm or LLMClient(fast=False)
        self.fast_llm = fast_llm or LLMClient(fast=True)
        self.max_rewrites = max_rewrites
        self.top_k_candidates = top_k_candidates
        self.top_n_per_subquery = top_n_per_subquery

    def _retrieve_and_grade(self, sub_query: SubQuery) -> tuple[List[dict], int]:
        current_query = sub_query.search_query
        retries = 0

        for attempt in range(self.max_rewrites + 1):
            hits = self.retriever.retrieve(
                query=current_query,
                top_k_candidates=self.top_k_candidates,
                top_n=self.top_n_per_subquery,
                company=sub_query.company,
                fiscal_year=sub_query.fiscal_year,
                quarter=sub_query.quarter,
                doc_type=sub_query.doc_type,
            )
            if not hits:
                return [], retries

            relevant, _ = grade_chunks(current_query, hits, self.fast_llm)
            if relevant:
                return relevant, retries

            if attempt < self.max_rewrites:
                current_query = rewrite_query(current_query, self.fast_llm)
                retries += 1

        return [], retries

    def run(self, query: str) -> CRAGResponse:
        routed = route_and_decompose(query, self.fast_llm)

        verified_chunks: List[dict] = []
        seen_ids = set()
        total_retries = 0

        for sq in routed.sub_queries:
            rel_chunks, retries = self._retrieve_and_grade(sq)
            total_retries += retries
            for chunk in rel_chunks:
                uid = chunk.get("parent_id") or chunk.get("chunk_id")
                if uid and uid in seen_ids:
                    continue
                if uid:
                    seen_ids.add(uid)
                verified_chunks.append(chunk)

        gen_out = generate_grounded_answer(
            query=query,
            verified_chunks=verified_chunks,
            llm=self.llm,
            requires_calculation=routed.requires_calculation,
            math_llm=self.fast_llm,
        )

        return CRAGResponse(
            query=query,
            answer=gen_out["answer"],
            citations=gen_out["citations"],
            sub_queries=routed.sub_queries,
            calculations=gen_out["calculations"],
            retries_used=total_retries,
            refused=gen_out["refused"],
            verified_chunks=verified_chunks,
        )
