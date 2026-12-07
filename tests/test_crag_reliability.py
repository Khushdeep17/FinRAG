import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

import crag.llm as crag_llm
import evals.ir_metrics as ir_metrics
import retrieval.reranker as reranker_mod
from crag.cache import QueryCache
from crag.grader import grade_chunks, rewrite_query
from crag.pipeline import FinCRAGPipeline
from crag.router import route_and_decompose
from crag.telemetry import trace_scope
from evals.generation_eval import evaluate_crag_guardrails


class _StubLLM:
    def __init__(self, provider="groq", model="stub-model", fn=None):
        self.provider = provider
        self.model = model
        self._fn = fn

    def generate_json(self, system_prompt: str, user_prompt: str):
        if self._fn is not None:
            return self._fn("json", system_prompt, user_prompt)
        raise RuntimeError("boom")

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        if self._fn is not None:
            return self._fn("text", system_prompt, user_prompt)
        return "Grounded answer [A.pdf | Pg 1]"


def test_grader_uses_child_text_and_records_failure_flags():
    long_parent = ("filler parent prefix " * 50) + "Target NIM is 3.35%."
    child_text = "[HDFCBANK | FY26 Q3 | investor_presentation | A.pdf Pg 3]\nTarget NIM is 3.35%."
    seen_prompts = []

    def _capture(kind, sys_p, usr_p):
        seen_prompts.append(usr_p)
        return {"relevant_indices": [0]}

    llm = _StubLLM(fn=_capture)
    with trace_scope() as trace:
        rel, irrel = grade_chunks(
            "What is NIM?",
            [{"text": long_parent, "child_text": child_text, "metadata": {"source_file": "A.pdf", "page_num": 3}}],
            llm,
        )
        assert len(rel) == 1 and len(irrel) == 0
        assert "Target NIM is 3.35%." in seen_prompts[0]
        assert not trace.flags["grader_failed"]

    # On failure, fail-open marks relevant and sets grader_failed / router_failed / rewriter_failed
    broken_llm = _StubLLM(fn=None)
    with trace_scope() as trace:
        rel, _ = grade_chunks("Q", [{"text": "p", "child_text": "c", "metadata": {"source_file": "A.pdf", "page_num": 1}}], broken_llm)
        routed = route_and_decompose("Q", broken_llm)
        rewritten = rewrite_query("Q", broken_llm)
        snap = trace.to_dict(10.0)
        assert len(rel) == 1
        assert rel[0]["grade_reason"] == "Grader fallback (error)"
        assert routed.sub_queries[0].search_query == "Q"
        assert rewritten == "Q"
        assert snap["grader_failed"] is True
        assert snap["router_failed"] is True
        assert snap["rewriter_failed"] is True


def test_llm_client_retries_429_with_backoff(monkeypatch):
    sleeps = []
    monkeypatch.setattr(crag_llm.time, "sleep", lambda s: sleeps.append(s))

    attempts = {"count": 0}

    class _FakeCompletions:
        def create(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] <= 3:
                err = RuntimeError("Error code: 429 - rate_limit_exceeded")
                err.status_code = 429
                raise err
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

    client = crag_llm.LLMClient.__new__(crag_llm.LLMClient)
    client.provider = "groq"
    client.model = "openai/gpt-oss-20b"
    client.temperature = 0.0
    client.max_retries = 3
    client.retry_backoff = 0.5
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    res = client.generate_json("sys", "usr")
    assert res == {"ok": True}
    assert attempts["count"] == 4
    assert sleeps == [0.5, 1.0, 2.0]

    # Exhausting >3 retries raises instead of looping or falling back to generate_text
    attempts["count"] = 0
    sleeps.clear()

    class _Always429:
        def create(self, **kwargs):
            attempts["count"] += 1
            err = RuntimeError("429 too many requests")
            err.status_code = 429
            raise err

    client.client = SimpleNamespace(chat=SimpleNamespace(completions=_Always429()))
    with pytest.raises(RuntimeError, match="429"):
        client.generate_json("sys", "usr")
    assert attempts["count"] == 4


def test_reranker_pinning_lock_and_cache_label(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "dummy-key")
    init_calls = []

    class _FakeLocal:
        def __init__(self, model_name=None):
            init_calls.append(model_name)
            self.model_name = model_name or "BAAI/bge-reranker-v2-m3"

        def rerank(self, query, candidates, parent_store=None, top_n=5):
            return [dict(c, rerank_score=0.9, reranker_used=f"local:{self.model_name}") for c in candidates[:top_n]]

    class _FailingCohere:
        def __init__(self, model_name=None):
            self.model_name = model_name or "rerank-v3.5"

        @property
        def backend_label(self):
            return f"cohere:{self.model_name}"

        def rerank(self, **kwargs):
            raise RuntimeError("Cohere 429")

    monkeypatch.setattr(reranker_mod, "CohereReranker", _FailingCohere)
    monkeypatch.setattr(reranker_mod, "CrossEncoderReranker", _FakeLocal)

    pinned = reranker_mod.SmartReranker(prefer_cohere=True, allow_fallback=False)
    assert pinned.backend_label == "cohere:rerank-v3.5"
    with pytest.raises(RuntimeError, match="Cohere 429"):
        pinned.rerank("q", [{"text": "doc"}])

    # Without COHERE_API_KEY, cache label accurately reports local:... instead of smart_cohere
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    local_only = reranker_mod.SmartReranker(prefer_cohere=True, allow_fallback=False)
    assert local_only.backend_label.startswith("local:")

    # Concurrent _get_local() only initializes CrossEncoderReranker once
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: local_only._get_local(), range(8)))
    assert len(set(id(r) for r in results)) == 1
    assert len(init_calls) == 1


def test_cache_key_includes_fingerprint_and_skips_refused_or_degraded(tmp_path):
    class _FakeRetriever:
        def __init__(self, manifest_hash="hash_v1", reranker=None):
            self.qdrant_path = "./qdrant_indexes/bge_base_en_v1_5"
            self.embedding_model = "BAAI/bge-base-en-v1.5"
            self.embedder = object()
            self.reranker = reranker
            self.index_manifest = {"chunk_ids_hash": manifest_hash}

        def retrieve(self, **kwargs):
            return [{"parent_id": "p1", "chunk_id": "c1", "text": "Revenue was 100.", "child_text": "Revenue was 100.", "metadata": {"source_file": "A.pdf", "page_num": 1}}]

    cache = QueryCache(cache_path=tmp_path / "cache.json")
    llm_ok = _StubLLM(
        model="model-a",
        fn=lambda kind, s, u: (
            {"sub_queries": [{"search_query": "revenue"}], "requires_calculation": False}
            if "router" in s.lower()
            else {"relevant_indices": [0]}
            if kind == "json"
            else "Revenue was 100 [A.pdf | Pg 1]."
        ),
    )

    pipe_a = FinCRAGPipeline(retriever=_FakeRetriever("hash_v1"), llm=llm_ok, fast_llm=llm_ok, cache=cache)
    pipe_b = FinCRAGPipeline(retriever=_FakeRetriever("hash_v2"), llm=llm_ok, fast_llm=llm_ok, cache=cache)
    pipe_m2 = FinCRAGPipeline(
        retriever=_FakeRetriever("hash_v1"),
        llm=_StubLLM(model="model-b", fn=llm_ok._fn),
        fast_llm=llm_ok,
        cache=cache,
    )

    cfg_a = pipe_a._cache_config()
    assert cfg_a["index_fingerprint"] == "hash_v1"
    assert cfg_a["llm_model"] == "model-a"
    assert cfg_a["prompt_version"]
    assert QueryCache.build_key("q", cfg_a) != QueryCache.build_key("q", pipe_b._cache_config())
    assert QueryCache.build_key("q", cfg_a) != QueryCache.build_key("q", pipe_m2._cache_config())

    # Degraded (grader_failed) response is NOT cached
    grader_fail_llm = _StubLLM(
        model="model-a",
        fn=lambda kind, s, u: (
            {"sub_queries": [{"search_query": "revenue"}], "requires_calculation": False}
            if "router" in s.lower()
            else {"bad": "json"}
            if kind == "json"
            else "Revenue was 100 [A.pdf | Pg 1]."
        ),
    )
    pipe_deg = FinCRAGPipeline(retriever=_FakeRetriever("hash_v1"), llm=grader_fail_llm, fast_llm=grader_fail_llm, cache=cache)
    resp_deg = pipe_deg.run("What was revenue?", use_cache=True)
    assert resp_deg.grader_failed is True
    assert cache.size() == 0

    # Refused response is NOT cached
    refuse_llm = _StubLLM(
        model="model-a",
        fn=lambda kind, s, u: (
            {"sub_queries": [{"search_query": "revenue"}], "requires_calculation": False}
            if "router" in s.lower()
            else {"relevant_indices": [0]}
            if kind == "json"
            else "Insufficient data in the indexed financial filings to answer this reliably."
        ),
    )
    pipe_ref = FinCRAGPipeline(retriever=_FakeRetriever("hash_v1"), llm=refuse_llm, fast_llm=refuse_llm, cache=cache)
    resp_ref = pipe_ref.run("Unanswerable?", use_cache=True)
    assert resp_ref.refused is True
    assert cache.size() == 0

    # Healthy grounded response IS cached
    resp_ok = pipe_a.run("What was revenue?", use_cache=True)
    assert resp_ok.refused is False and resp_ok.grader_failed is False
    assert cache.size() == 1


def test_eval_bypasses_cache_and_uses_isolated_retrievers(tmp_path, monkeypatch):
    # Verify evaluate_crag_guardrails forces use_cache=False
    seen_use_cache = []

    class _FakePipe:
        def run(self, q, use_cache=True):
            seen_use_cache.append(use_cache)
            return SimpleNamespace(
                answer="Answer [A.pdf | Pg 1]",
                refused=False,
                retries_used=0,
                grader_failed=False,
                router_failed=False,
                rewriter_failed=False,
                verified_chunks=[],
                calculations=[],
            )

    ds_path = tmp_path / "ds.json"
    ds_path.write_text(
        json.dumps(
            [
                {
                    "id": "q_01",
                    "tier": "direct",
                    "question": "Q?",
                    "ground_truth": "A",
                    "relevant_sources": [{"source_file": "A.pdf", "page_num": 1}],
                }
            ]
        ),
        encoding="utf-8",
    )
    metrics = evaluate_crag_guardrails(_FakePipe(), ds_path)
    assert seen_use_cache == [False]
    assert metrics["grader_failures"] == 0

    # Verify run_retrieval_ablation creates isolated retriever instances with allow_fallback=False
    created = []

    class _FakeRet:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.store = SimpleNamespace(client=SimpleNamespace(close=lambda: None))

        def retrieve(self, **kwargs):
            return [{"metadata": {"source_file": "A.pdf", "page_num": 1, "page_end": 1}}]

    import retrieval.pipeline as rp
    monkeypatch.setattr(rp, "FinRAGRetriever", _FakeRet)

    res = ir_metrics.run_retrieval_ablation(ds_path, include_reranker=True)
    assert len(created) == 4
    assert all(c["reranker_allow_fallback"] is False for c in created)
    assert [c["use_reranker"] for c in created] == [False, False, False, True]
    assert set(res.keys()) == {"dense", "sparse", "hybrid_rrf", "hybrid_rerank", "provenance"}


def test_golden_dataset_has_no_na_or_disclaimer_questions():
    gd = json.loads(Path("evals/golden_dataset.json").read_text(encoding="utf-8"))
    assert len(gd) == 40
    for item in gd:
        assert item["question"].strip().upper() != "N/A"
        assert item["ground_truth"].strip().upper() != "N/A"
        assert "safe harbour" not in item["ground_truth"].lower()
