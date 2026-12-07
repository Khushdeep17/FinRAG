import hashlib
import time
import uuid
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from crag.cache import QueryCache
from crag.generator import (
    _GENERATOR_SYSTEM_PROMPT,
    _MATH_PLAN_SYSTEM_PROMPT,
    generate_grounded_answer,
)
from crag.grader import (
    _GRADER_SYSTEM_PROMPT,
    _REWRITE_SYSTEM_PROMPT,
    grade_chunks,
    rewrite_query,
)
from crag.llm import LLMClient
from crag.router import _ROUTER_SYSTEM_PROMPT, SubQuery, route_and_decompose
from crag.telemetry import stage_timer, trace_scope
from retrieval.pipeline import FinRAGRetriever

PROMPT_VERSION = "v3:" + hashlib.sha256(
    "\n---\n".join(
        [
            _ROUTER_SYSTEM_PROMPT,
            _GRADER_SYSTEM_PROMPT,
            _REWRITE_SYSTEM_PROMPT,
            _GENERATOR_SYSTEM_PROMPT,
            _MATH_PLAN_SYSTEM_PROMPT,
        ]
    ).encode("utf-8")
).hexdigest()[:8]


def _merge_branch_results(
    existing: Optional[List[Dict[str, Any]]],
    update: Any,
) -> List[Dict[str, Any]]:
    """Accumulate parallel sub-query branch outputs and reset when explicitly cleared."""
    if update is None:
        return []
    return list(existing or []) + list(update)


class SubQueryCRAGState(TypedDict):
    """State for an isolated per-sub-query retrieve -> grade -> rewrite CRAG loop."""

    order: int
    current_query: str
    company: Optional[str]
    fiscal_year: Optional[str]
    quarter: Optional[str]
    doc_type: Optional[str]
    target_fiscal_year: Optional[str]
    target_quarter: Optional[str]
    attempt: int
    max_rewrites: int
    top_k_candidates: int
    top_n_per_subquery: int
    hits: List[dict]
    relevant_chunks: List[dict]
    retries_used: int
    branch_results: Annotated[List[Dict[str, Any]], _merge_branch_results]


class SubQueryCRAGOutput(TypedDict):
    """Scoped subgraph output so parallel Send() branches only write to branch_results."""

    branch_results: Annotated[List[Dict[str, Any]], _merge_branch_results]


class CRAGState(TypedDict):
    """Top-level LangGraph state for routing, parallel retrieval, aggregation, and generation."""

    query: str
    top_k_candidates: int
    top_n_per_subquery: int
    max_rewrites: int
    sub_queries: List[Dict[str, Any]]
    requires_calculation: bool
    branch_results: Annotated[Optional[List[Dict[str, Any]]], _merge_branch_results]
    verified_chunks: List[dict]
    retries_used: int
    answer: str
    citations: List[str]
    calculations: List[Dict[str, Any]]
    refused: bool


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
    grader_failed: bool = False
    router_failed: bool = False
    rewriter_failed: bool = False
    telemetry: Dict[str, Any] = Field(default_factory=dict)


class FinCRAGPipeline:
    """
    LangGraph-orchestrated Corrective RAG (CRAG) pipeline:
    Route/Decompose -> Parallel Send(Retrieve -> Grade -> Rewrite/Retry) -> Aggregate -> Generate or Refuse.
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
        checkpointer: Any | None = None,
    ):
        self.retriever = retriever
        self.llm = llm or LLMClient(fast=False)
        self.fast_llm = fast_llm or LLMClient(fast=True)
        self.cache = cache if cache is not None else QueryCache()
        self.max_rewrites = max_rewrites
        self.top_k_candidates = top_k_candidates
        self.top_n_per_subquery = top_n_per_subquery
        self.checkpointer = checkpointer

        self.subquery_graph = self._build_subquery_graph()
        self.graph = self._build_main_graph()

    def _build_subquery_graph(self):
        """Build the cyclic retrieve -> grade -> rewrite subgraph for a single SubQuery."""

        def retrieve_node(state: SubQueryCRAGState) -> Dict[str, Any]:
            fiscal_year = state["fiscal_year"]
            quarter = state["quarter"]
            doc_type = state["doc_type"]
            hits = self.retriever.retrieve(
                query=state["current_query"],
                top_k_candidates=state["top_k_candidates"],
                top_n=state["top_n_per_subquery"],
                company=state["company"],
                fiscal_year=fiscal_year,
                quarter=quarter,
                doc_type=doc_type,
            )

            # If narrow period/doc filters yielded 0 hits, relax them while keeping company filter
            if not hits and any(v is not None for v in (fiscal_year, quarter, doc_type)):
                fiscal_year, quarter, doc_type = None, None, None
                hits = self.retriever.retrieve(
                    query=state["current_query"],
                    top_k_candidates=state["top_k_candidates"],
                    top_n=state["top_n_per_subquery"],
                    company=state["company"],
                )

            return {
                "hits": hits,
                "fiscal_year": fiscal_year,
                "quarter": quarter,
                "doc_type": doc_type,
            }

        def after_retrieve(state: SubQueryCRAGState) -> str:
            return "grade" if state.get("hits") else "finalize"

        def grade_node(state: SubQueryCRAGState) -> Dict[str, Any]:
            scope_parts = [
                part
                for part in (
                    state.get("company"),
                    state.get("target_fiscal_year"),
                    state.get("target_quarter"),
                )
                if part
            ]
            grade_query = (
                f"{state['current_query']} (Target: {' '.join(scope_parts)})"
                if scope_parts
                else state["current_query"]
            )
            with stage_timer("grading"):
                relevant, _ = grade_chunks(grade_query, state["hits"], self.fast_llm)
            return {"relevant_chunks": relevant}

        def after_grade(state: SubQueryCRAGState) -> str:
            if state.get("relevant_chunks"):
                return "finalize"
            if state["attempt"] < state["max_rewrites"]:
                return "rewrite"
            return "finalize"

        def rewrite_node(state: SubQueryCRAGState) -> Dict[str, Any]:
            with stage_timer("rewriting"):
                rewritten = rewrite_query(state["current_query"], self.fast_llm)
            # Relax period/doc filters on corrective retry so partial/annual tables aren't missed
            return {
                "current_query": rewritten,
                "quarter": None,
                "doc_type": None,
                "attempt": state["attempt"] + 1,
                "retries_used": state["retries_used"] + 1,
            }

        def finalize_node(state: SubQueryCRAGState) -> Dict[str, Any]:
            return {
                "branch_results": [
                    {
                        "order": state["order"],
                        "chunks": state.get("relevant_chunks", []),
                        "retries": state.get("retries_used", 0),
                    }
                ]
            }

        sg = StateGraph(SubQueryCRAGState, output_schema=SubQueryCRAGOutput)
        sg.add_node("retrieve", retrieve_node)
        sg.add_node("grade", grade_node)
        sg.add_node("rewrite", rewrite_node)
        sg.add_node("finalize", finalize_node)

        sg.add_edge(START, "retrieve")
        sg.add_conditional_edges("retrieve", after_retrieve, {"grade": "grade", "finalize": "finalize"})
        sg.add_conditional_edges("grade", after_grade, {"finalize": "finalize", "rewrite": "rewrite"})
        sg.add_edge("rewrite", "retrieve")
        sg.add_edge("finalize", END)
        return sg.compile()

    def _build_main_graph(self):
        """Build the top-level LangGraph CRAG orchestrator with Send() fan-out."""

        def route_node(state: CRAGState) -> Dict[str, Any]:
            with stage_timer("routing"):
                routed = route_and_decompose(state["query"], self.fast_llm)
            return {
                # Store plain dicts so checkpointers serialize without unregistered-type warnings
                "sub_queries": [sq.model_dump() for sq in routed.sub_queries],
                "requires_calculation": routed.requires_calculation,
                "branch_results": None,
            }

        def dispatch_subqueries(state: CRAGState):
            sub_queries = state.get("sub_queries") or []
            if not sub_queries:
                return "aggregate"
            return [
                Send(
                    "run_subquery",
                    {
                        "order": idx,
                        "current_query": sq["search_query"],
                        "company": sq.get("company"),
                        "fiscal_year": sq.get("fiscal_year"),
                        "quarter": sq.get("quarter"),
                        "doc_type": sq.get("doc_type"),
                        "target_fiscal_year": sq.get("fiscal_year"),
                        "target_quarter": sq.get("quarter"),
                        "attempt": 0,
                        "max_rewrites": state["max_rewrites"],
                        "top_k_candidates": state["top_k_candidates"],
                        "top_n_per_subquery": state["top_n_per_subquery"],
                        "hits": [],
                        "relevant_chunks": [],
                        "retries_used": 0,
                        "branch_results": [],
                    },
                )
                for idx, sq in enumerate(sub_queries)
            ]

        def aggregate_node(state: CRAGState) -> Dict[str, Any]:
            ordered_branches = sorted(state.get("branch_results") or [], key=lambda b: b["order"])
            verified_chunks: List[dict] = []
            seen_ids = set()
            total_retries = 0

            for branch in ordered_branches:
                total_retries += int(branch.get("retries", 0))
                for chunk in branch.get("chunks", []):
                    uid = chunk.get("parent_id") or chunk.get("chunk_id")
                    if uid and uid in seen_ids:
                        continue
                    if uid:
                        seen_ids.add(uid)
                    verified_chunks.append(chunk)

            return {
                "verified_chunks": verified_chunks,
                "retries_used": total_retries,
            }

        def after_aggregate(state: CRAGState) -> str:
            return "generate" if state.get("verified_chunks") else "refuse"

        def generate_node(state: CRAGState) -> Dict[str, Any]:
            gen_out = generate_grounded_answer(
                query=state["query"],
                verified_chunks=state["verified_chunks"],
                llm=self.llm,
                requires_calculation=state["requires_calculation"],
                math_llm=self.fast_llm,
            )
            return {
                "answer": gen_out["answer"],
                "citations": gen_out["citations"],
                "calculations": gen_out["calculations"],
                "refused": gen_out["refused"],
            }

        def refuse_node(state: CRAGState) -> Dict[str, Any]:
            gen_out = generate_grounded_answer(
                query=state["query"],
                verified_chunks=[],
                llm=self.llm,
                requires_calculation=False,
                math_llm=self.fast_llm,
            )
            return {
                "answer": gen_out["answer"],
                "citations": gen_out["citations"],
                "calculations": gen_out["calculations"],
                "refused": gen_out["refused"],
            }

        mg = StateGraph(CRAGState)
        mg.add_node("route", route_node)
        mg.add_node("run_subquery", self.subquery_graph)
        mg.add_node("aggregate", aggregate_node)
        mg.add_node("generate", generate_node)
        mg.add_node("refuse", refuse_node)

        mg.add_edge(START, "route")
        mg.add_conditional_edges("route", dispatch_subqueries, ["run_subquery", "aggregate"])
        mg.add_edge("run_subquery", "aggregate")
        mg.add_conditional_edges("aggregate", after_aggregate, {"generate": "generate", "refuse": "refuse"})
        mg.add_edge("generate", END)
        mg.add_edge("refuse", END)
        return mg.compile(checkpointer=self.checkpointer)

    def get_graph_mermaid(self, xray: bool = True) -> str:
        """Return Mermaid flowchart definition for the compiled CRAG StateGraph."""
        return self.graph.get_graph(xray=xray).draw_mermaid()

    def _cache_config(self) -> Dict[str, Any]:
        reranker = self.retriever.reranker
        reranker_mode = "off"
        if reranker is not None:
            reranker_mode = getattr(
                reranker,
                "backend_label",
                f"local:{getattr(reranker, 'local_model', getattr(reranker, 'model_name', 'default'))}",
            )
        manifest = getattr(self.retriever, "index_manifest", None) or {}
        return {
            "qdrant_path": getattr(self.retriever, "qdrant_path", ""),
            "embedding_model": getattr(self.retriever, "embedding_model", ""),
            "index_fingerprint": manifest.get("chunk_ids_hash", ""),
            "use_dense": self.retriever.embedder is not None,
            "reranker": reranker_mode,
            "llm_provider": getattr(self.llm, "provider", ""),
            "llm_model": getattr(self.llm, "model", ""),
            "fast_llm_provider": getattr(self.fast_llm, "provider", ""),
            "fast_llm_model": getattr(self.fast_llm, "model", ""),
            "prompt_version": PROMPT_VERSION,
            "top_k": self.top_k_candidates,
            "top_n": self.top_n_per_subquery,
            "max_rewrites": self.max_rewrites,
        }

    def run(
        self,
        query: str,
        use_cache: bool = True,
        thread_id: Optional[str] = None,
    ) -> CRAGResponse:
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

        initial_state: CRAGState = {
            "query": query,
            "top_k_candidates": self.top_k_candidates,
            "top_n_per_subquery": self.top_n_per_subquery,
            "max_rewrites": self.max_rewrites,
            "sub_queries": [],
            "requires_calculation": False,
            # Clear any prior checkpointed branch_results immediately at graph entry
            "branch_results": None,
            "verified_chunks": [],
            "retries_used": 0,
            "answer": "",
            "citations": [],
            "calculations": [],
            "refused": False,
        }
        invoke_config: Dict[str, Any] = {}
        if self.checkpointer is not None:
            invoke_config["configurable"] = {"thread_id": thread_id or str(uuid.uuid4())}

        with trace_scope() as trace:
            final_state = self.graph.invoke(initial_state, config=invoke_config or None)

        total_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = trace.to_dict(total_ms)
        grader_failed = bool(telemetry.get("grader_failed", False))
        router_failed = bool(telemetry.get("router_failed", False))
        rewriter_failed = bool(telemetry.get("rewriter_failed", False))

        verified_chunks = final_state.get("verified_chunks", [])
        expected_reranker = self._cache_config()["reranker"]
        reranker_fell_back = any(
            c.get("reranker_used") and c.get("reranker_used") != expected_reranker
            for c in verified_chunks
        )
        degraded = grader_failed or router_failed or rewriter_failed or reranker_fell_back

        sub_queries = [
            sq if isinstance(sq, SubQuery) else SubQuery(**sq)
            for sq in final_state.get("sub_queries", [])
        ]

        response = CRAGResponse(
            query=query,
            answer=final_state["answer"],
            citations=final_state["citations"],
            sub_queries=sub_queries,
            calculations=final_state["calculations"],
            retries_used=int(final_state["retries_used"]),
            refused=bool(final_state["refused"]),
            verified_chunks=verified_chunks,
            cache_hit=False,
            grader_failed=grader_failed,
            router_failed=router_failed,
            rewriter_failed=rewriter_failed,
            telemetry=telemetry,
        )
        if use_cache and self.cache is not None and not response.refused and not degraded:
            self.cache.set(cache_key, response.model_dump())
        return response
