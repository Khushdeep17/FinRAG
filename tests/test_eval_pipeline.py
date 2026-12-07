import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest

import crag.llm as crag_llm
import evals.ir_metrics as ir_metrics
import retrieval.reranker as reranker_mod
from evals.auto_metrics import compute_auto_metrics
from evals.generation_eval import (
    evaluate_crag_guardrails,
    format_generation_tables,
    run_llm_judge,
)
from evals.manual_grades import format_manual_summary, run_interactive_manual_grading


def test_extract_json_block_strips_think_tags():
    raw = '<think>Consider {"draft": 1} before answering</think>\n```json\n{"faithfulness": 5, "ok": true}\n```'
    assert crag_llm._extract_json_block(raw) == {"faithfulness": 5, "ok": True}


def test_cohere_reranker_429_retry_and_thread_pacing(monkeypatch):
    sleeps = []
    mono_state = {"t": 100.0}

    def fake_sleep(sec):
        sleeps.append(round(sec, 2))
        mono_state["t"] += sec

    monkeypatch.setattr(reranker_mod.time, "sleep", fake_sleep)
    monkeypatch.setattr(reranker_mod.time, "monotonic", lambda: mono_state["t"])

    calls = {"n": 0}
    req = httpx.Request("POST", "https://api.cohere.com/v2/rerank")

    def fake_post(url, headers=None, json=None, timeout=15.0):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "4"}, request=req)
        return httpx.Response(
            200,
            json={"results": [{"index": 0, "relevance_score": 0.91}]},
            request=req,
        )

    monkeypatch.setattr(reranker_mod.httpx, "post", fake_post)

    rr = reranker_mod.CohereReranker(api_key="dummy", min_interval_sec=2.0, max_retries=2, retry_backoff=1.0)
    out = rr.rerank("NIM", [{"text": "NIM 3.35%", "parent_id": "p1"}], parent_store=None, top_n=1)
    assert calls["n"] == 2
    assert out[0]["rerank_score"] == 0.91
    assert any(s >= 4.0 for s in sleeps)

    # Concurrent calls must reserve staggered time slots spaced by min_interval_sec
    sleeps.clear()
    mono_state["t"] = 200.0
    rr_par = reranker_mod.CohereReranker(api_key="dummy", min_interval_sec=5.0, max_retries=0)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(
            pool.map(
                lambda _: rr_par.rerank("Q", [{"text": "doc"}], parent_store=None, top_n=1),
                range(3),
            )
        )
    # After 1st immediate call, 2nd & 3rd threads sleep >= 5s total stagger
    assert len(sleeps) >= 2
    assert sum(sleeps) >= 10.0


def test_retrieval_ablation_resumes_and_formats_table(tmp_path, monkeypatch):
    ds_path = tmp_path / "ds.json"
    ds_path.write_text(
        json.dumps(
            [
                {
                    "id": "q_01",
                    "tier": "direct",
                    "question": "Q1",
                    "ground_truth": "A1",
                    "relevant_sources": [{"source_file": "A.pdf", "page_num": 2}],
                },
                {
                    "id": "q_02",
                    "tier": "unanswerable",
                    "question": "Q_un",
                    "ground_truth": "N/A",
                    "relevant_sources": [],
                },
            ]
        ),
        encoding="utf-8",
    )

    retrieved_modes = []

    class _FakeRet:
        def __init__(self, **kwargs):
            self.embedding_model = "BAAI/bge-base-en-v1.5"
            self.reranker = SimpleNamespace(backend_label="cohere:rerank-v3.5") if kwargs.get("use_reranker") else None
            self.store = SimpleNamespace(client=SimpleNamespace(close=lambda: None))

        def retrieve(self, **kwargs):
            retrieved_modes.append((kwargs["mode"], self.reranker is not None))
            return [{"metadata": {"source_file": "A.pdf", "page_num": 1, "page_end": 3}}]

    import retrieval.pipeline as rp
    monkeypatch.setattr(rp, "FinRAGRetriever", _FakeRet)

    out_path = tmp_path / "abl.json"
    part1 = ir_metrics.run_retrieval_ablation(
        ds_path,
        include_reranker=False,
        modes=["dense", "sparse"],
        resume=True,
        output_path=out_path,
    )
    assert set(part1.keys()) == {"dense", "sparse", "provenance"}
    assert len(retrieved_modes) == 2

    retrieved_modes.clear()
    part2 = ir_metrics.run_retrieval_ablation(
        ds_path,
        include_reranker=True,
        prefer_cohere=True,
        cohere_min_interval_sec=6.5,
        resume=True,
        output_path=out_path,
    )
    # Resumed dense & sparse without re-running; ran only hybrid_rrf and hybrid_rerank
    assert retrieved_modes == [("hybrid", False), ("hybrid", True)]
    assert part2["provenance"]["reranker_backend"] == "cohere:rerank-v3.5"
    table = ir_metrics.format_ir_table(part2)
    assert "hybrid_rerank" in table
    assert "1.0000" in table


def test_capture_auto_judge_and_manual_resume(tmp_path):
    ds_path = tmp_path / "ds.json"
    ds_path.write_text(
        json.dumps(
            [
                {
                    "id": "q_01",
                    "tier": "direct",
                    "question": "What was NIM?",
                    "ground_truth": "3.35%",
                    "relevant_sources": [{"source_file": "HDFC.pdf", "page_num": 3}],
                },
                {
                    "id": "q_02",
                    "tier": "multi_hop",
                    "question": "Compare NIMs?",
                    "ground_truth": "3.35% vs 4.30%",
                    "relevant_sources": [{"source_file": "ICICI.pdf", "page_num": 12}],
                },
                {
                    "id": "q_03",
                    "tier": "unanswerable",
                    "question": "FY35 target?",
                    "ground_truth": "Insufficient data",
                    "relevant_sources": [],
                },
            ]
        ),
        encoding="utf-8",
    )

    fail_once = {"done": False}
    seen_calls = []

    class _FakePipe:
        retriever = SimpleNamespace(
            embedding_model="BAAI/bge-base-en-v1.5",
            artifacts_dir=str(tmp_path),
            reranker=SimpleNamespace(backend_label="cohere:rerank-v3.5"),
        )
        llm = SimpleNamespace(model="openai/gpt-oss-120b")
        fast_llm = SimpleNamespace(model="openai/gpt-oss-20b")

        def run(self, q, use_cache=True):
            seen_calls.append(q)
            if "Compare" in q and not fail_once["done"]:
                fail_once["done"] = True
                raise RuntimeError("Simulated 429 rate limit")
            if "FY35" in q:
                return SimpleNamespace(
                    answer="Insufficient data in the indexed financial filings.",
                    citations=[],
                    refused=True,
                    retries_used=1,
                    grader_failed=False,
                    router_failed=False,
                    rewriter_failed=False,
                    verified_chunks=[],
                    calculations=[],
                    telemetry={"total_ms": 900.0, "tokens": {"total_tokens": 500}, "stages_ms": {}},
                )
            if "Compare" in q:
                return SimpleNamespace(
                    answer="HDFC 3.35% [HDFC.pdf | Pg 3] vs ICICI 4.30% [ICICI.pdf | Pg 99].",
                    citations=["[HDFC.pdf | Pg 3]", "[ICICI.pdf | Pg 99]"],
                    refused=False,
                    retries_used=0,
                    grader_failed=False,
                    router_failed=False,
                    rewriter_failed=False,
                    verified_chunks=[
                        {
                            "text": "ICICI NIM 4.30%",
                            "reranker_used": "cohere:rerank-v3.5",
                            "metadata": {"source_file": "ICICI.pdf", "page_num": 12, "page_end": 13, "company": "ICICIBANK"},
                        }
                    ],
                    calculations=[{"label": "Diff", "expression": "4.30 - 3.35", "value": 0.95}],
                    telemetry={"total_ms": 1500.0, "tokens": {"total_tokens": 1200}, "stages_ms": {}},
                )
            return SimpleNamespace(
                answer="HDFC NIM was 3.35% [HDFC.pdf | Pg 3].",
                citations=["[HDFC.pdf | Pg 3]"],
                refused=False,
                retries_used=0,
                grader_failed=False,
                router_failed=False,
                rewriter_failed=False,
                verified_chunks=[
                    {
                        "text": "HDFC NIM 3.35%",
                        "reranker_used": "cohere:rerank-v3.5",
                        "metadata": {"source_file": "HDFC.pdf", "page_num": 3, "page_end": 3, "company": "HDFCBANK"},
                    }
                ],
                calculations=[],
                telemetry={"total_ms": 800.0, "tokens": {"total_tokens": 600}, "stages_ms": {}},
            )

    crag_out = tmp_path / "crag_results.json"
    with pytest.raises(RuntimeError, match="re-run the same command to resume"):
        evaluate_crag_guardrails(_FakePipe(), ds_path, output_path=crag_out, resume=True, delay_sec=0.0)

    # q_01 was already flushed to disk before failure
    partial = json.loads(crag_out.read_text(encoding="utf-8"))
    assert len(partial["records"]) == 1
    assert partial["records"][0]["id"] == "q_01"

    # Resume runs only q_02 and q_03 without re-running q_01
    seen_calls.clear()
    captured = evaluate_crag_guardrails(_FakePipe(), ds_path, output_path=crag_out, resume=True, delay_sec=0.0)
    assert seen_calls == ["Compare NIMs?", "FY35 target?"]
    assert captured["total_queries"] == 3
    assert captured["refusal_accuracy"] == 1.0

    # Auto-metrics checks citation_source_hit and catches hallucinated Pg 99 on q_02
    auto_out = tmp_path / "auto_metrics_results.json"
    auto = compute_auto_metrics(captured["records"], dataset_path=ds_path, output_path=auto_out)
    assert auto["overall"]["citation_presence"] == 1.0
    assert auto["overall"]["citation_source_hit"] == 0.5  # q_01 hit Pg 3, q_02 gold was ICICI Pg 12 not HDFC Pg 3 / Pg 99
    assert auto["overall"]["citation_consistency"] == 0.5  # q_01=1.0, q_02=0.0 (Pg 3 & Pg 99 absent from q_02 contexts) -> 0.5
    assert auto["overall"]["refusal_accuracy"] == 1.0
    assert auto["overall"]["calc_usage_rate"] == 0.5

    # LLM Judge checkpoint resume
    judge_calls = []

    class _MockJudge:
        model = "qwen/qwen3.8-27b"

        def generate_json(self, sys_p, usr_p):
            judge_calls.append(usr_p)
            if len(judge_calls) == 2 and not any("Compare" in p and len(judge_calls) > 2 for p in judge_calls):
                if "Compare NIMs?" in usr_p and len(judge_calls) == 2:
                    raise RuntimeError("transient judge fail")
            return {"faithfulness": 5, "completeness": 5, "accuracy": 5 if "What was NIM?" in usr_p else 3, "hallucination_flag": False, "reasoning": "Good."}

    judge_out = tmp_path / "llm_judge_results.json"
    with pytest.raises(RuntimeError, match="LLM Judge stopped"):
        run_llm_judge(captured["records"], output_path=judge_out, delay_sec=0.0, resume=True, judge_llm=_MockJudge())

    judge_res = run_llm_judge(captured["records"], output_path=judge_out, delay_sec=0.0, resume=True, judge_llm=_MockJudge())
    assert judge_res["judged_count"] == 2
    assert judge_res["avg_faithfulness"] == 5.0

    tables = format_generation_tables(capture=captured, auto=auto, judge=judge_res)
    assert "Deterministic Financial Auto-Metrics" in tables
    assert "qwen/qwen3.8-27b" in tables
    assert "RAGAS" not in tables

    ret_out = tmp_path / "retrieval_ablation_results.json"
    ret_out.write_text(
        json.dumps(
            {
                "provenance": {"reranker_backend": "cohere:rerank-v3.5"},
                "hybrid_rerank": {
                    "overall": {"count": 2, "mrr": 0.85, "recall@10": 1.0},
                    "tier:direct": {"count": 1, "mrr": 1.0},
                    "elapsed_sec": 1.2,
                },
            }
        ),
        encoding="utf-8",
    )

    # Interactive manual grading: grade q_01 -> '2', quit -> 'q', resume -> grade q_02='1', q_03='2'
    grades_out = tmp_path / "manual_grades.json"
    report_out = tmp_path / "generation_eval_report.json"
    inputs_1 = iter(["2", "q"])
    run_interactive_manual_grading(
        capture_path=crag_out,
        grades_path=grades_out,
        auto_path=auto_out,
        judge_path=judge_out,
        retrieval_path=ret_out,
        report_path=report_out,
        resume=True,
        input_fn=lambda _: next(inputs_1),
    )
    inputs_2 = iter(["1", "2"])
    final_report = run_interactive_manual_grading(
        capture_path=crag_out,
        grades_path=grades_out,
        auto_path=auto_out,
        judge_path=judge_out,
        retrieval_path=ret_out,
        report_path=report_out,
        resume=True,
        input_fn=lambda _: next(inputs_2),
    )
    assert final_report["human"]["graded_count"] == 3
    assert final_report["human"]["judge_human_pearson_r"] == 1.0
    assert final_report["retrieval"]["modes"]["hybrid_rerank"]["mrr"] == 0.85
    assert final_report["auto_metrics"]["overall"]["citation_presence"] == 1.0
    assert final_report["llm_judge"]["avg_faithfulness"] == 5.0
    assert final_report["capture_summary"]["total_queries"] == 3
    assert "ragas" not in final_report
    assert "Human vs LLM-Judge Accuracy Correlation" in format_manual_summary(final_report)
