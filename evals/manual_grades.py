import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def _pearson_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = sum((x - mx) ** 2 for x in xs) ** 0.5
    den_y = sum((y - my) ** 2 for y in ys) ** 0.5
    if den_x == 0 or den_y == 0:
        return None
    return round(num / (den_x * den_y), 4)


def run_interactive_manual_grading(
    capture_path: Path,
    grades_path: Path = Path("evals/manual_grades.json"),
    auto_path: Optional[Path] = Path("evals/auto_metrics_results.json"),
    judge_path: Optional[Path] = Path("evals/llm_judge_results.json"),
    retrieval_path: Optional[Path] = Path("evals/retrieval_ablation_results.json"),
    report_path: Optional[Path] = Path("evals/generation_eval_report.json"),
    resume: bool = True,
    input_fn: Callable[[str], str] = input,
) -> Dict[str, Any]:
    """
    Interactive CLI for manual human spot-check grading (0 / 1 / 2) on captured CRAG
    answers, merging retrieval ablation, auto_metrics, LLM-as-Judge, and Human-vs-Judge correlation.
    """
    if not capture_path.exists():
        raise FileNotFoundError(
            f"Capture file not found: {capture_path}. Run `python main.py eval --stage capture` first."
        )

    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = capture.get("records", [])

    grades: Dict[str, int] = {}
    if resume and grades_path.exists():
        try:
            prior = json.loads(grades_path.read_text(encoding="utf-8"))
            if isinstance(prior, dict):
                grades = {str(k): int(v) for k, v in prior.items() if v in (0, 1, 2)}
        except Exception:
            grades = {}

    judge_map: Dict[str, Dict[str, Any]] = {}
    if judge_path and judge_path.exists():
        j_data = json.loads(judge_path.read_text(encoding="utf-8"))
        judge_map = {str(r.get("id")): r for r in j_data.get("results", [])}

    print("\n" + "=" * 72)
    print("  FINRAG MANUAL HUMAN GRADING (0 = Wrong | 1 = Partial | 2 = Correct)")
    print("  Commands: [0/1/2] grade | [s] skip | [q] save & quit")
    print("=" * 72)

    for idx, rec in enumerate(records, start=1):
        qid = str(rec.get("id") or f"q_{idx:02d}")
        tier = str(rec.get("tier", "direct"))
        if qid in grades:
            print(f"[{idx:02d}/{len(records)}] {qid} ({tier}) already graded: {grades[qid]}")
            continue

        print(f"\n{'-' * 72}")
        print(
            f"[{idx:02d}/{len(records)}] {qid} | TIER: {tier} | "
            f"Refused: {rec.get('refused')} | Retries: {rec.get('retries_used', 0)}"
        )
        print(f"QUESTION     : {rec.get('question')}")
        print(f"GROUND TRUTH : {rec.get('ground_truth')}")
        if rec.get("relevant_sources"):
            srcs = ", ".join(
                f"{s.get('source_file')}:p{s.get('page_num')}" for s in rec["relevant_sources"]
            )
            print(f"GOLD SOURCES : {srcs}")
        if rec.get("contexts_meta"):
            ctx_s = ", ".join(
                f"{c.get('source_file')}:p{c.get('page_num')}" for c in rec["contexts_meta"]
            )
            print(f"RETRIEVED    : {ctx_s}")
        if rec.get("calculations"):
            print(f"CALCULATIONS : {rec['calculations']}")
        if qid in judge_map:
            jr = judge_map[qid]
            print(
                f"LLM JUDGE    : F={jr.get('faithfulness')} C={jr.get('completeness')} "
                f"A={jr.get('accuracy')} | {jr.get('reasoning', '')}"
            )
        print(f"\nGENERATED ANSWER:\n{rec.get('answer', '')}\n{'-' * 72}")

        quit_requested = False
        while True:
            raw = input_fn(f"Grade {qid} [0/1/2/s/q]: ").strip().lower()
            if raw == "q":
                quit_requested = True
                break
            if raw == "s" or raw == "":
                break
            if raw in ("0", "1", "2"):
                grades[qid] = int(raw)
                grades_path.parent.mkdir(parents=True, exist_ok=True)
                grades_path.write_text(json.dumps(grades, indent=2), encoding="utf-8")
                break
            print("Enter 0, 1, 2, s (skip), or q (quit).")

        if quit_requested:
            print("Saved progress and exited manual grading.")
            break

    grades_path.parent.mkdir(parents=True, exist_ok=True)
    grades_path.write_text(json.dumps(grades, indent=2), encoding="utf-8")

    # Compute combined report
    by_tier: Dict[str, List[int]] = defaultdict(list)
    rec_by_id = {str(r.get("id") or f"q_{i:02d}"): r for i, r in enumerate(records, start=1)}
    human_vals: List[float] = []
    judge_vals: List[float] = []

    all_scores: List[int] = []
    for qid, score in grades.items():
        all_scores.append(score)
        tier = str((rec_by_id.get(qid) or {}).get("tier", "direct"))
        by_tier[tier].append(score)
        if qid in judge_map and judge_map[qid].get("accuracy") is not None:
            human_vals.append(float(score))
            judge_vals.append(float(judge_map[qid]["accuracy"]))

    def _agg(vals: List[int]) -> Dict[str, Any]:
        if not vals:
            return {"count": 0, "pct_score": None, "full_correct_rate": None}
        return {
            "count": len(vals),
            "counts_0_1_2": [vals.count(0), vals.count(1), vals.count(2)],
            "avg_score_out_of_2": round(sum(vals) / len(vals), 4),
            "pct_score": round(100.0 * sum(vals) / (2.0 * len(vals)), 2),
            "full_correct_rate": round(vals.count(2) / len(vals), 4),
        }

    human_summary = {
        "graded_count": len(all_scores),
        "total_records": len(records),
        "overall": _agg(all_scores),
        "by_tier": {tk: _agg(vs) for tk, vs in sorted(by_tier.items())},
        "judge_human_pearson_r": _pearson_corr(human_vals, judge_vals),
    }

    combined: Dict[str, Any] = {
        "provenance": capture.get("provenance", {}),
        "capture_summary": {
            k: capture.get(k)
            for k in (
                "total_queries",
                "expected_queries",
                "answerable_count",
                "unanswerable_count",
                "citation_coverage",
                "refusal_accuracy",
                "avg_retries",
                "grader_failures",
                "router_failures",
                "rewriter_failures",
                "total_tokens",
                "avg_latency_ms",
                "elapsed_sec",
            )
            if k in capture
        },
        "human": human_summary,
    }
    if retrieval_path and retrieval_path.exists():
        ret_data = json.loads(retrieval_path.read_text(encoding="utf-8"))
        modes_summary: Dict[str, Any] = {}
        for mode_name, mode_val in ret_data.items():
            if mode_name == "provenance" or not isinstance(mode_val, dict):
                continue
            ov = dict(mode_val.get("overall") or {})
            if mode_val.get("elapsed_sec") is not None:
                ov["elapsed_sec"] = mode_val["elapsed_sec"]
            modes_summary[mode_name] = ov
        combined["retrieval"] = {
            "reranker_backend": (ret_data.get("provenance") or {}).get("reranker_backend"),
            "modes": modes_summary,
            "hybrid_rerank_by_tier": {
                k: v
                for k, v in (ret_data.get("hybrid_rerank") or {}).items()
                if k.startswith("tier:")
            },
        }
    if auto_path and auto_path.exists():
        auto_data = json.loads(auto_path.read_text(encoding="utf-8"))
        combined["auto_metrics"] = {
            "overall": auto_data.get("overall"),
            "by_tier": auto_data.get("by_tier"),
        }
    if judge_path and judge_path.exists():
        j = json.loads(judge_path.read_text(encoding="utf-8"))
        combined["llm_judge"] = {
            "judge_model": j.get("judge_model"),
            "judged_count": j.get("judged_count"),
            "expected_count": j.get("expected_count"),
            "avg_faithfulness": j.get("avg_faithfulness"),
            "avg_completeness": j.get("avg_completeness"),
            "avg_accuracy": j.get("avg_accuracy"),
            "hallucination_count": j.get("hallucination_count"),
            "hallucination_rate": j.get("hallucination_rate"),
            "by_tier": {
                k: v
                for k, v in (j.get("summary") or {}).items()
                if k.startswith("tier:")
            },
        }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")

    return combined


def format_manual_summary(report: Dict[str, Any]) -> str:
    """Render concise terminal summary of human grading and combined report."""
    h = report.get("human", {})
    ov = h.get("overall", {})
    lines = [
        "\n=== Human Manual Grading Summary ===",
        f"  Graded: {h.get('graded_count', 0)}/{h.get('total_records', 0)} | "
        f"Score: {ov.get('pct_score')}% (avg {ov.get('avg_score_out_of_2')}/2.0) | "
        f"Full-Correct Rate: {ov.get('full_correct_rate')} | [0/1/2]: {ov.get('counts_0_1_2')}",
    ]
    if h.get("judge_human_pearson_r") is not None:
        lines.append(f"  Human vs LLM-Judge Accuracy Correlation (r): {h['judge_human_pearson_r']}")
    for tk, tv in sorted((h.get("by_tier") or {}).items()):
        lines.append(
            f"  tier:{tk:<13} n={tv.get('count', 0):<3} "
            f"score={tv.get('pct_score')}%  [0/1/2]={tv.get('counts_0_1_2')}"
        )
    return "\n".join(lines)
