import threading
import time
from typing import Any, Dict, List

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from crag.cache import QueryCache
from crag.pipeline import FinCRAGPipeline
from crag.router import SubQuery
from crag.telemetry import record_llm_usage


class _StubLLM:
    def __init__(self, model: str, handler):
        self.provider = "groq"
        self.model = model
        self._handler = handler

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        record_llm_usage(
            model=self.model,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            latency_ms=1.0,
        )
        return self._handler("json", system_prompt, user_prompt)

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        record_llm_usage(
            model=self.model,
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
            latency_ms=2.0,
        )
        return self._handler("text", system_prompt, user_prompt)


class _StubRetriever:
    def __init__(self, retrieve_fn):
        self.qdrant_path = "./qdrant_indexes/bge_base_en_v1_5"
        self.embedding_model = "BAAI/bge-base-en-v1.5"
        self.embedder = object()
        self.reranker = None
        self.index_manifest = {"chunk_ids_hash": "test_hash"}
        self._retrieve_fn = retrieve_fn

    def retrieve(self, **kwargs) -> List[dict]:
        return self._retrieve_fn(**kwargs)


def test_langgraph_rewrite_cycle_filter_relaxation_and_mermaid(tmp_path):
    retrieve_calls: List[Dict[str, Any]] = []

    def _retrieve(**kwargs):
        retrieve_calls.append(kwargs)
        q = kwargs["query"]
        # First pass with narrow quarter/doc_type returns empty -> triggers filter relaxation
        if kwargs.get("quarter") == "Q3" and kwargs.get("doc_type") == "earnings_transcript":
            return []
        if "sharper" in q:
            return [
                {
                    "parent_id": "p_rel",
                    "chunk_id": "c_rel",
                    "text": "NIM was 3.35% with 50 out of 100 ratio.",
                    "child_text": "NIM was 3.35%.",
                    "metadata": {"source_file": "HDFC.pdf", "page_num": 3, "company": "HDFCBANK"},
                }
            ]
        return [
            {
                "parent_id": "p_irrel",
                "chunk_id": "c_irrel",
                "text": "Unrelated table of contents.",
                "child_text": "Table of contents.",
                "metadata": {"source_file": "HDFC.pdf", "page_num": 1, "company": "HDFCBANK"},
            }
        ]

    def _llm_handler(kind: str, sys_p: str, usr_p: str):
        s_low = sys_p.lower()
        if "router" in s_low:
            return {
                "sub_queries": [
                    {
                        "search_query": "HDFC NIM",
                        "company": "HDFCBANK",
                        "fiscal_year": "FY26",
                        "quarter": "Q3",
                        "doc_type": "earnings_transcript",
                    }
                ],
                "requires_calculation": True,
            }
        if "relevance grader" in s_low:
            return {"relevant_indices": [0] if "3.35%" in usr_p else []}
        if "query rewriter" in s_low:
            return {"rewritten_query": "HDFC sharper NIM 3.35%"}
        if "financial data extraction" in s_low:
            return {"calculations": [{"label": "Ratio", "expression": "margin(50, 100)"}]}
        return "HDFC NIM is 3.35% [HDFC.pdf | Pg 3]."

    pipeline = FinCRAGPipeline(
        retriever=_StubRetriever(_retrieve),
        llm=_StubLLM("main-model", _llm_handler),
        fast_llm=_StubLLM("fast-model", _llm_handler),
        cache=QueryCache(cache_path=tmp_path / "cache.json"),
        max_rewrites=1,
    )

    mermaid = pipeline.get_graph_mermaid(xray=True)
    for node_name in ("route", "retrieve", "grade", "rewrite", "finalize", "aggregate", "generate", "refuse"):
        assert node_name in mermaid

    resp = pipeline.run("What was HDFC NIM and ratio?", use_cache=False)
    assert resp.refused is False
    assert resp.retries_used == 1
    assert len(resp.verified_chunks) == 1
    assert resp.verified_chunks[0]["parent_id"] == "p_rel"
    assert resp.calculations == [{"label": "Ratio", "expression": "margin(50, 100)", "value": 50.0}]
    assert "[HDFC.pdf | Pg 3]" in resp.answer

    # Initial narrow call + relaxed fallback + rewritten retry = 3 retrieve calls
    assert len(retrieve_calls) == 3
    assert retrieve_calls[1]["company"] == "HDFCBANK"
    assert retrieve_calls[1].get("quarter") is None
    assert retrieve_calls[1].get("fiscal_year") is None
    assert retrieve_calls[1].get("doc_type") is None
    assert retrieve_calls[2]["query"] == "HDFC sharper NIM 3.35%"

    stages = resp.telemetry["stages_ms"]
    for stage in ("routing", "grading", "rewriting", "math_extraction", "calculator", "generation"):
        assert stage in stages


def test_langgraph_zero_hits_routes_to_refuse_without_generation(tmp_path):
    gen_text_calls = 0

    def _llm_handler(kind: str, sys_p: str, usr_p: str):
        nonlocal gen_text_calls
        if kind == "text":
            gen_text_calls += 1
            return "Should never run"
        if "router" in sys_p.lower():
            return {"sub_queries": [{"search_query": "FY30 guidance"}], "requires_calculation": False}
        raise AssertionError(f"Unexpected JSON call: {sys_p}")

    pipeline = FinCRAGPipeline(
        retriever=_StubRetriever(lambda **_: []),
        llm=_StubLLM("main-model", _llm_handler),
        fast_llm=_StubLLM("fast-model", _llm_handler),
        cache=QueryCache(cache_path=tmp_path / "cache.json"),
        max_rewrites=2,
    )

    resp = pipeline.run("What is FY30 NIM guidance?", use_cache=False)
    assert resp.refused is True
    assert resp.retries_used == 0
    assert resp.verified_chunks == []
    assert gen_text_calls == 0
    assert "insufficient data in the indexed financial filings" in resp.answer.lower()


def test_langgraph_parallel_send_deterministic_order_dedup_and_telemetry(tmp_path):
    thread_ids = []

    def _retrieve(**kwargs):
        thread_ids.append(threading.get_ident())
        company = kwargs.get("company")
        if company == "HDFCBANK":
            time.sleep(0.15)  # Slower first sub-query must still appear first after aggregation
            return [
                {"parent_id": "p_shared", "chunk_id": "c_s1", "text": "Shared benchmark", "metadata": {"source_file": "S.pdf", "page_num": 1}},
                {"parent_id": "p_hdfc", "chunk_id": "c_h1", "text": "HDFC CET1 17.4%", "metadata": {"source_file": "H.pdf", "page_num": 3}},
            ]
        time.sleep(0.01)
        return [
            {"parent_id": "p_shared", "chunk_id": "c_s2", "text": "Shared benchmark", "metadata": {"source_file": "S.pdf", "page_num": 1}},
            {"parent_id": "p_icici", "chunk_id": "c_i1", "text": "ICICI CET1 16.46%", "metadata": {"source_file": "I.pdf", "page_num": 5}},
        ]

    def _llm_handler(kind: str, sys_p: str, usr_p: str):
        s_low = sys_p.lower()
        if "router" in s_low:
            return {
                "sub_queries": [
                    {"search_query": "HDFC CET1", "company": "HDFCBANK"},
                    {"search_query": "ICICI CET1", "company": "ICICIBANK"},
                ],
                "requires_calculation": False,
            }
        if "relevance grader" in s_low:
            return {"relevant_indices": [0, 1]}
        return "HDFC 17.4% [H.pdf | Pg 3] vs ICICI 16.46% [I.pdf | Pg 5]."

    pipeline = FinCRAGPipeline(
        retriever=_StubRetriever(_retrieve),
        llm=_StubLLM("main-model", _llm_handler),
        fast_llm=_StubLLM("fast-model", _llm_handler),
        cache=QueryCache(cache_path=tmp_path / "cache.json"),
    )

    resp = pipeline.run("Compare HDFC and ICICI CET1", use_cache=False)
    assert len(set(thread_ids)) == 2
    assert [c["parent_id"] for c in resp.verified_chunks] == ["p_shared", "p_hdfc", "p_icici"]
    # 1 route (15 tok) + 2 grade calls (15 tok each) + 1 generate (30 tok) = 75 tokens
    assert resp.telemetry["tokens"]["total_tokens"] == 75
    assert len(resp.telemetry["llm_calls"]) == 4
    stages_seen = [c["stage"] for c in resp.telemetry["llm_calls"]]
    assert stages_seen[0] == "routing"
    assert stages_seen.count("grading") == 2
    assert stages_seen[-1] == "generation"


def test_langgraph_checkpointer_reset_and_dynamic_max_rewrites(tmp_path, caplog):
    def _retrieve(**kwargs):
        q = kwargs["query"]
        if "fixed" in q:
            return [{"parent_id": "p_ok", "chunk_id": "c_ok", "text": "PAT Rs 100 cr.", "metadata": {"source_file": "R.pdf", "page_num": 2}}]
        return [{"parent_id": "p_bad", "chunk_id": "c_bad", "text": "Irrelevant text.", "metadata": {"source_file": "R.pdf", "page_num": 1}}]

    def _llm_handler(kind: str, sys_p: str, usr_p: str):
        s_low = sys_p.lower()
        if "router" in s_low:
            return {"sub_queries": [{"search_query": "initial query"}], "requires_calculation": False}
        if "relevance grader" in s_low:
            return {"relevant_indices": [0] if "PAT Rs 100 cr" in usr_p else []}
        if "query rewriter" in s_low:
            return {"rewritten_query": "fixed PAT query"}
        return "PAT is Rs 100 cr [R.pdf | Pg 2]."

    # Enforce strict msgpack serialization so unregistered classes in state would fail
    strict_checkpointer = MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=None))
    pipeline = FinCRAGPipeline(
        retriever=_StubRetriever(_retrieve),
        llm=_StubLLM("main-model", _llm_handler),
        fast_llm=_StubLLM("fast-model", _llm_handler),
        cache=QueryCache(cache_path=tmp_path / "cache.json"),
        max_rewrites=0,
        checkpointer=strict_checkpointer,
    )

    # Turn 1 with max_rewrites=0 -> refuses with 0 retries
    resp1 = pipeline.run("Turn 1 question", use_cache=False, thread_id="session-1")
    assert resp1.refused is True
    assert resp1.retries_used == 0
    assert all(isinstance(sq, SubQuery) for sq in resp1.sub_queries)

    # Mutate max_rewrites dynamically (as api/server.py does) on the same thread_id
    pipeline.max_rewrites = 1
    resp2 = pipeline.run("Turn 2 question", use_cache=False, thread_id="session-1")
    assert resp2.refused is False
    assert resp2.retries_used == 1
    assert [c["parent_id"] for c in resp2.verified_chunks] == ["p_ok"]
    assert all(isinstance(sq, SubQuery) for sq in resp2.sub_queries)

    # Checkpoint state stores plain dicts cleanly and clears prior turn branch_results
    snapshot = pipeline.graph.get_state({"configurable": {"thread_id": "session-1"}})
    assert all(isinstance(sq, dict) for sq in snapshot.values["sub_queries"])
    assert len(snapshot.values["branch_results"]) == 1
    assert "unregistered type" not in caplog.text.lower()


def test_langgraph_grader_preserves_target_period_after_filter_relaxation(tmp_path):
    grader_prompts: List[str] = []
    gen_text_calls = 0

    def _retrieve(**kwargs):
        # Narrow FY30 query hits 0 docs -> filter relaxation returns historical FY26 doc
        if kwargs.get("fiscal_year") == "FY30":
            return []
        return [
            {
                "parent_id": "p_fy26",
                "chunk_id": "c_fy26",
                "text": "Q3 FY26 NIM was 3.35%.",
                "child_text": "Q3 FY26 NIM was 3.35%.",
                "metadata": {"source_file": "HDFC.pdf", "page_num": 3, "company": "HDFCBANK"},
            }
        ]

    def _llm_handler(kind: str, sys_p: str, usr_p: str):
        nonlocal gen_text_calls
        s_low = sys_p.lower()
        if kind == "text":
            gen_text_calls += 1
            return "Should refuse via refuse_node"
        if "router" in s_low:
            return {
                "sub_queries": [
                    {
                        "search_query": "Net Interest Margin guidance",
                        "company": "HDFCBANK",
                        "fiscal_year": "FY30",
                        "quarter": None,
                        "doc_type": None,
                    }
                ],
                "requires_calculation": False,
            }
        if "relevance grader" in s_low:
            grader_prompts.append(usr_p)
            return {"relevant_indices": [] if "Target: HDFCBANK FY30" in usr_p else [0]}
        if "query rewriter" in s_low:
            return {"rewritten_query": "FY30 NIM projection"}
        raise AssertionError(f"Unexpected call: {sys_p}")

    pipeline = FinCRAGPipeline(
        retriever=_StubRetriever(_retrieve),
        llm=_StubLLM("main-model", _llm_handler),
        fast_llm=_StubLLM("fast-model", _llm_handler),
        cache=QueryCache(cache_path=tmp_path / "cache.json"),
        max_rewrites=1,
    )

    resp = pipeline.run("What is HDFC Bank projected NIM for FY30?", use_cache=False)
    assert len(grader_prompts) == 2
    assert all("Target: HDFCBANK FY30" in p for p in grader_prompts)
    assert resp.retries_used == 1
    assert resp.refused is True
    assert gen_text_calls == 0
