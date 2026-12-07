import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from crag.pipeline import FinCRAGPipeline
from retrieval.pipeline import FinRAGRetriever
from retrieval.reranker import SmartReranker

_STATE: Dict[str, Any] = {
    "retriever": None,
    "reranker": None,
    "pipeline": None,
    "lock": threading.Lock(),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = FinRAGRetriever(use_reranker=False)
    _STATE["retriever"] = retriever
    _STATE["pipeline"] = FinCRAGPipeline(retriever=retriever)
    yield
    if _STATE["retriever"] is not None:
        _STATE["retriever"].store.client.close()


app = FastAPI(
    title="FinRAG API",
    description="Corrective & Hybrid Financial RAG backend over NSE corporate filings.",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Financial question to answer")
    use_reranker: bool = Field(False, description="Enable Cross-Encoder reranking (slower on CPU)")
    use_cache: bool = Field(True, description="Reuse cached responses for identical config + query")
    top_k_candidates: int = Field(15, ge=5, le=50)
    top_n_per_subquery: int = Field(3, ge=1, le=8)
    max_rewrites: int = Field(1, ge=0, le=2)


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: List[str]
    sub_queries: List[dict]
    calculations: List[Dict[str, Any]]
    retries_used: int
    refused: bool
    cache_hit: bool = False
    verified_chunks: List[dict]
    telemetry: Dict[str, Any] = Field(default_factory=dict)
    latency_sec: float


@app.get("/health")
def health() -> Dict[str, Any]:
    retriever: Optional[FinRAGRetriever] = _STATE["retriever"]
    if retriever is None:
        return {"status": "initializing"}
    if not retriever.store.client.collection_exists(retriever.store.collection_name):
        return {
            "status": "empty",
            "collection": retriever.store.collection_name,
            "indexed_chunks": 0,
            "parent_chunks": len(retriever.parent_store),
        }
    count = retriever.store.client.count(retriever.store.collection_name).count
    return {
        "status": "ok",
        "collection": retriever.store.collection_name,
        "indexed_chunks": count,
        "parent_chunks": len(retriever.parent_store),
    }


@app.post("/query", response_model=QueryResponse)
def run_query(req: QueryRequest) -> QueryResponse:
    retriever: Optional[FinRAGRetriever] = _STATE["retriever"]
    pipeline: Optional[FinCRAGPipeline] = _STATE["pipeline"]
    if retriever is None or pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline is still initializing.")

    with _STATE["lock"]:
        if req.use_reranker:
            if _STATE["reranker"] is None:
                _STATE["reranker"] = SmartReranker()
            retriever.reranker = _STATE["reranker"]
        else:
            retriever.reranker = None

        pipeline.top_k_candidates = req.top_k_candidates
        pipeline.top_n_per_subquery = req.top_n_per_subquery
        pipeline.max_rewrites = req.max_rewrites

        t0 = time.time()
        resp = pipeline.run(req.question, use_cache=req.use_cache)
        latency = round(time.time() - t0, 2)

    return QueryResponse(
        query=resp.query,
        answer=resp.answer,
        citations=resp.citations,
        sub_queries=[sq.model_dump() for sq in resp.sub_queries],
        calculations=resp.calculations,
        retries_used=resp.retries_used,
        refused=resp.refused,
        cache_hit=resp.cache_hit,
        verified_chunks=resp.verified_chunks,
        telemetry=resp.telemetry,
        latency_sec=latency,
    )


@app.post("/cache/clear")
def clear_cache() -> Dict[str, Any]:
    pipeline: Optional[FinCRAGPipeline] = _STATE["pipeline"]
    if pipeline is None or pipeline.cache is None:
        return {"cleared": 0}
    return {"cleared": pipeline.cache.clear()}
