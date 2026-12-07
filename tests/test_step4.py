import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import evals.ir_metrics as ir_metrics
import retrieval.pipeline as retrieval_pipeline
from app import (
    _format_calc_card_html,
    _format_citation_pills_html,
    _format_source_header_html,
)
from crag.generator import _MATH_PLAN_SYSTEM_PROMPT
from evals.generation_eval import evaluate_crag_guardrails
from tools.calculator import safe_calculate


def test_calculator_commas_and_arg_spacing():
    assert safe_calculate("pct_change(100,150)") == 50.0
    assert safe_calculate("margin(250,500)") == 50.0
    assert safe_calculate("pct_change(1,000, 1,500)") == 50.0
    assert safe_calculate("pct_change(59000, 64000)") == 8.4746
    assert safe_calculate("1,234.5 + 100") == 1334.5

    with pytest.raises(SyntaxError):
        safe_calculate("62%")
    with pytest.raises(ValueError, match="base value is 0"):
        safe_calculate("pct_change(0, 100)")

    assert "no thousands separators in numbers" in _MATH_PLAN_SYSTEM_PROMPT
    assert "separate function arguments with ', '" in _MATH_PLAN_SYSTEM_PROMPT


def test_app_html_escaping():
    calc_html = _format_calc_card_html(
        {"label": "<script>alert(1)</script>", "expression": "1 < 2", "value": "<b>x</b>"}
    )
    assert "<script>" not in calc_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in calc_html
    assert "&lt;b&gt;x&lt;/b&gt;" in calc_html

    pills_html = _format_citation_pills_html(['[<img src=x onerror=alert(1)> | Pg 1]'])
    assert "<img" not in pills_html
    assert "&lt;img src=x onerror=alert(1)&gt;" in pills_html

    header_html = _format_source_header_html(
        1,
        {"company": "A&B<x>", "source_file": "f<1>.pdf", "fiscal_year": "FY26", "quarter": "Q3", "doc_type": "t"},
        "Pg 1-2",
        "RRF: 0.5",
    )
    assert "<x>" not in header_html
    assert "A&amp;B&lt;x&gt;" in header_html
    assert "f&lt;1&gt;.pdf" in header_html


def test_eval_provenance_and_local_reranker_default(tmp_path, monkeypatch):
    art_dir = tmp_path / "processed"
    art_dir.mkdir(parents=True)
    (art_dir / "index_manifest.json").write_text(
        json.dumps({"chunk_count": 634, "parent_count": 281, "chunk_ids_hash": "abc123hash"}),
        encoding="utf-8",
    )

    ds_path = tmp_path / "ds.json"
    ds_path.write_text(
        json.dumps(
            [
                {
                    "id": "q_01",
                    "tier": "direct",
                    "question": "Q1",
                    "ground_truth": "A1",
                    "relevant_sources": [{"source_file": "A.pdf", "page_num": 1}],
                },
                {
                    "id": "q_02",
                    "tier": "direct",
                    "question": "Q2",
                    "ground_truth": "A2",
                    "relevant_sources": [{"source_file": "A.pdf", "page_num": 2}],
                },
                {
                    "id": "q_03",
                    "tier": "direct",
                    "question": "Q3",
                    "ground_truth": "A3",
                    "relevant_sources": [{"source_file": "A.pdf", "page_num": 3}],
                },
            ]
        ),
        encoding="utf-8",
    )

    seen_kwargs = []

    class _FakeRet:
        def __init__(self, **kwargs):
            seen_kwargs.append(kwargs)
            self.embedding_model = kwargs.get("embedding_model") or "BAAI/bge-base-en-v1.5"
            self.artifacts_dir = kwargs.get("artifacts_dir", str(art_dir))
            self.reranker = (
                SimpleNamespace(backend_label="local:BAAI/bge-reranker-v2-m3")
                if kwargs.get("use_reranker")
                else None
            )
            self.store = SimpleNamespace(client=SimpleNamespace(close=lambda: None))

        def retrieve(self, **kwargs):
            return [{"metadata": {"source_file": "A.pdf", "page_num": 1, "page_end": 1}}]

    monkeypatch.setattr(retrieval_pipeline, "FinRAGRetriever", _FakeRet)

    abl_out = tmp_path / "ablation.json"
    res = ir_metrics.run_retrieval_ablation(
        ds_path,
        artifacts_dir=str(art_dir),
        include_reranker=True,
        limit_per_tier=2,
        output_path=abl_out,
    )
    assert res["dense"]["overall"]["count"] == 2
    assert all(k["reranker_prefer_cohere"] is False for k in seen_kwargs)
    assert all(k["reranker_allow_fallback"] is False for k in seen_kwargs)

    saved_abl = json.loads(abl_out.read_text(encoding="utf-8"))
    prov = saved_abl["provenance"]
    assert prov["chunk_ids_hash"] == "abc123hash"
    assert prov["embedding_model"] == "BAAI/bge-base-en-v1.5"
    assert prov["reranker_backend"] == "local:BAAI/bge-reranker-v2-m3"
    assert prov["git_commit"]
    assert prov["date"]

    fake_pipe = SimpleNamespace(
        retriever=_FakeRet(artifacts_dir=str(art_dir), use_reranker=True),
        llm=SimpleNamespace(model="openai/gpt-oss-120b"),
        fast_llm=SimpleNamespace(model="openai/gpt-oss-20b"),
        run=lambda q, use_cache=True: SimpleNamespace(
            answer="Answer [A.pdf | Pg 1]",
            refused=False,
            retries_used=0,
            grader_failed=False,
            router_failed=False,
            rewriter_failed=False,
            verified_chunks=[],
            calculations=[],
        ),
    )
    crag_out = tmp_path / "crag.json"
    crag_res = evaluate_crag_guardrails(fake_pipe, ds_path, limit_per_tier=2, output_path=crag_out)
    assert crag_res["total_queries"] == 2
    saved_crag = json.loads(crag_out.read_text(encoding="utf-8"))
    assert saved_crag["provenance"]["llm_model"] == "openai/gpt-oss-120b"
    assert saved_crag["provenance"]["fast_llm_model"] == "openai/gpt-oss-20b"
    assert saved_crag["provenance"]["reranker_backend"] == "local:BAAI/bge-reranker-v2-m3"
    assert saved_crag["provenance"]["chunk_ids_hash"] == "abc123hash"


def test_golden_dataset_q28_and_q31_notes():
    gd = json.loads(Path("evals/golden_dataset.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in gd}
    assert "standalone" in by_id["q_31"]["question"].lower()
    assert by_id["q_31"]["ground_truth"] == "38"
    assert "VLM" in by_id["q_31"].get("note", "")
    assert "VLM" in by_id["q_28"].get("note", "")


def test_api_server_health_empty_and_query_flow(monkeypatch):
    from fastapi.testclient import TestClient

    import api.server as srv

    state_flags = {"exists": False}

    class _FakeClient:
        def collection_exists(self, name):
            return state_flags["exists"]

        def count(self, name):
            return SimpleNamespace(count=634)

        def close(self):
            pass

    class _FakeRet:
        reranker = None
        parent_store = {"p1": {}}
        store = SimpleNamespace(collection_name="finrag_filings", client=_FakeClient())

    class _FakePipe:
        def __init__(self, retriever):
            self.retriever = retriever
            self.top_k_candidates = 15
            self.top_n_per_subquery = 3
            self.max_rewrites = 1
            self.cache = SimpleNamespace(clear=lambda: 2)

        def run(self, q, use_cache=True):
            return SimpleNamespace(
                query=q,
                answer="HDFC Bank CET-1 was 17.4% [HDFC.pdf | Pg 3].",
                citations=["[HDFC.pdf | Pg 3]"],
                sub_queries=[],
                calculations=[],
                retries_used=0,
                refused=False,
                cache_hit=False,
                verified_chunks=[],
                telemetry={"total_ms": 120.0},
            )

    monkeypatch.setattr(srv, "FinRAGRetriever", lambda use_reranker=False: _FakeRet())
    monkeypatch.setattr(srv, "FinCRAGPipeline", _FakePipe)

    with TestClient(srv.app) as client:
        r_empty = client.get("/health")
        assert r_empty.status_code == 200
        assert r_empty.json()["status"] == "empty"

        state_flags["exists"] = True
        r_ok = client.get("/health")
        assert r_ok.status_code == 200
        assert r_ok.json()["indexed_chunks"] == 634

        r_q = client.post("/query", json={"question": "What was CET-1?", "use_reranker": False})
        assert r_q.status_code == 200
        assert "17.4%" in r_q.json()["answer"]

        r_clr = client.post("/cache/clear")
        assert r_clr.status_code == 200
        assert r_clr.json() == {"cleared": 2}


def test_streamlit_app_renders_cleanly_without_collection(monkeypatch):
    from streamlit.testing.v1 import AppTest

    class _EmptyRet:
        qdrant_path = "./qdrant_indexes/bge_base_en_v1_5"
        reranker = None
        parent_store = {}
        store = SimpleNamespace(
            collection_name="finrag_filings",
            client=SimpleNamespace(collection_exists=lambda name: False),
        )

    monkeypatch.setattr(retrieval_pipeline, "FinRAGRetriever", lambda **kwargs: _EmptyRet())
    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()
    assert not at.exception
    assert any("0 indexed chunks" in e.value for e in at.error)
