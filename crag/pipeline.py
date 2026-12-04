import contextvars
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List
from pydantic import BaseModel, Field

from crag.cache import QueryCache
from crag.generator import generate_grounded_answer
from crag.grader import grade_chunks, rewrite_query
from crag.llm import LLMClient
from crag.router import SubQuery, route_and_decompose
from crag.telemetry import stage_timer, trace_scope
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
    cache_hit: bool = False
    telemetry: Dict[str, Any] = Field(default_factory=dict)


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
        cache: QueryCache | None = None,
        max_rewrites: int = 1,
        top_k_candidates: int = 20,
        top_n_per_subquery: int = 4,
    ):
        self.retriever = retriever
        self.llm = llm or LLMClient(fast=False)
        self.fast_llm = fast_llm or LLMClient(fast=True)
        self.cache = cache if cache is not None else QueryCache()
        self.max_rewrites = max_rewrites
        self.top_k_candidates = top_k_candidates
        self.top_n_per_subquery = top_n_per_subquery

    def _cache_config(self) -> Dict[str, Any]:
        reranker = self.retriever.reranker
        reranker_mode = "off"
        if reranker is not None:
            reranker_mode = (
                "smart_cohere"
                if getattr(reranker, "prefer_cohere", False)
                else f"local:{getattr(reranker, 'local_model', getattr(reranker, 'model_name', 'default'))}"
            )
        return {
            "qdrant_path": getattr(self.retriever, "qdrant_path", ""),
            "embedding_model": getattr(self.retriever, "embedding_model", ""),
            "use_dense": self.retriever.embedder is not None,
            "reranker": reranker_mode,
            "top_k": self.top_k_candidates,
            "top_n": self.top_n_per_subquery,
            "max_rewrites": self.max_rewrites,
        }

    def _retrieve_and_grade(self, sub_query: SubQuery) -> tuple[List[dict], int]:
        current_query = sub_query.search_query
        company = sub_query.company
        fiscal_year = sub_query.fiscal_year
        quarter = sub_query.quarter
        doc_type = sub_query.doc_type
        retries = 0

        for attempt in range(self.max_rewrites + 1):
            hits = self.retriever.retrieve(
                query=current_query,
                top_k_candidates=self.top_k_candidates,
                top_n=self.top_n_per_subquery,
                company=company,
                fiscal_year=fiscal_year,
                quarter=quarter,
                doc_type=doc_type,
            )

            # If narrow period/doc filters yielded 0 hits, relax them while keeping company filter
            if not hits and any(v is not None for v in (fiscal_year, quarter, doc_type)):
                fiscal_year, quarter, doc_type = None, None, None
                hits = self.retriever.retrieve(
                    query=current_query,
                    top_k_candidates=self.top_k_candidates,
                    top_n=self.top_n_per_subquery,
                    company=company,
                )

            if not hits:
                return [], retries

            with stage_timer("grading"):
                relevant, _ = grade_chunks(current_query, hits, self.fast_llm)
            if relevant:
                return relevant, retries

            if attempt < self.max_rewrites:
                with stage_timer("rewriting"):
                    current_query = rewrite_query(current_query, self.fast_llm)
                # Relax period/doc filters on corrective retry so partial/annual tables aren't missed
                quarter = None
                doc_type = None
                retries += 1

        return [], retries

    def run(self, query: str, use_cache: bool = True) -> CRAGResponse:
        t0 = time.perf_counter()
        cache_key = QueryCache.build_key(query, self._cache_config()) if use_cache else ""

        if use_cache and self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                lookup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                orig_tokens = cached.get("telemetry", {}).get("tokens", {}).get("total_tokens", 0)
                cached["cache_hit"] = True
                cached["telemetry"] = {
                    "total_ms": lookup_ms,
                    "stages_ms": {"cache_lookup": lookup_ms},
                    "tokens": {
                        "total_prompt_tokens": 0,
                        "total_completion_tokens": 0,
                        "total_tokens": 0,
                        "saved_tokens": orig_tokens,
                        "by_model": {},
                    },
                    "llm_calls": [],
                }
                return CRAGResponse(**cached)

        with trace_scope() as trace:
            with stage_timer("routing"):
                routed = route_and_decompose(query, self.fast_llm)

            verified_chunks: List[dict] = []
            seen_ids = set()
            total_retries = 0

            if len(routed.sub_queries) > 1:
                with ThreadPoolExecutor(max_workers=min(4, len(routed.sub_queries))) as pool:
                    futures = [
                        pool.submit(contextvars.copy_context().run, self._retrieve_and_grade, sq)
                        for sq in routed.sub_queries
                    ]
                    sub_results = [f.result() for f in futures]
            else:
                sub_results = [self._retrieve_and_grade(sq) for sq in routed.sub_queries]

            for rel_chunks, retries in sub_results:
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

        total_ms = (time.perf_counter() - t0) * 1000.0
        response = CRAGResponse(
            query=query,
            answer=gen_out["answer"],
            citations=gen_out["citations"],
            sub_queries=routed.sub_queries,
            calculations=gen_out["calculations"],
            retries_used=total_retries,
            refused=gen_out["refused"],
            verified_chunks=verified_chunks,
            cache_hit=False,
            telemetry=trace.to_dict(total_ms),
        )
        if use_cache and self.cache is not None:
            self.cache.set(cache_key, response.model_dump())
        return response
