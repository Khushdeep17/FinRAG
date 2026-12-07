import argparse
import json
from pathlib import Path

from crag.pipeline import FinCRAGPipeline
from evals.auto_metrics import compute_auto_metrics
from evals.ir_metrics import format_ir_table, run_retrieval_ablation
from evals.manual_grades import format_manual_summary, run_interactive_manual_grading
from evals.generation_eval import (
    evaluate_crag_guardrails,
    format_generation_tables,
    run_llm_judge,
)
from ingestion.chart_extractor import enrich_pages_with_charts
from ingestion.chunker import build_parent_child_chunks
from ingestion.parser import parse_pdf_to_markdown_pages, save_parsed_pages
from retrieval.pipeline import FinRAGRetriever


def cmd_ingest(args: argparse.Namespace) -> None:
    pdf_path = Path(args.pdf)
    pages = parse_pdf_to_markdown_pages(
        pdf_path=pdf_path,
        company=args.company,
        fiscal_year=args.fiscal_year,
        doc_type=args.doc_type,
        quarter=args.quarter,
    )
    out_json = Path("data/processed") / f"{pdf_path.stem}_parsed.json"
    save_parsed_pages(pages, out_json)
    parents, children = build_parent_child_chunks(pages)

    retriever = FinRAGRetriever(use_reranker=False, verify_manifest=not args.recreate)
    try:
        retriever.index(parents, children, recreate=args.recreate)
    finally:
        retriever.store.client.close()
    print(f"Ingested {len(pages)} pages -> {len(parents)} parents, {len(children)} children.")


def cmd_ingest_manifest(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    raw_dir = Path("data/raw")
    all_pages = []
    for item in manifest:
        pdf_path = raw_dir / item["file"]
        if not pdf_path.exists():
            print(f"Skipping missing file: {pdf_path}")
            continue
        print(f"Parsing {pdf_path.name}...")
        pages = parse_pdf_to_markdown_pages(
            pdf_path=pdf_path,
            company=item["company"],
            fiscal_year=item["fiscal_year"],
            doc_type=item["doc_type"],
            quarter=item.get("quarter"),
        )
        all_pages.extend(pages)

    save_parsed_pages(all_pages, Path("data/processed/parsed_pages.json"))
    parents, children = build_parent_child_chunks(all_pages)
    retriever = FinRAGRetriever(use_reranker=False, verify_manifest=not args.recreate)
    try:
        retriever.index(parents, children, recreate=args.recreate)
    finally:
        retriever.store.client.close()
    print(f"Manifest ingested: {len(all_pages)} pages -> {len(parents)} parents, {len(children)} children.")


def cmd_index_from_json(args: argparse.Namespace) -> None:
    parsed_path = Path(args.parsed_path)
    pages = json.loads(parsed_path.read_text(encoding="utf-8"))
    parents, children = build_parent_child_chunks(pages)
    retriever = FinRAGRetriever(
        qdrant_path=args.qdrant_path,
        artifacts_dir=args.artifacts_dir,
        embedding_model=args.embedding_model,
        use_reranker=False,
        verify_manifest=False,
    )
    try:
        retriever.index(parents, children, recreate=True)
        fingerprint = (retriever.index_manifest or {}).get("chunk_ids_hash", "")[:12]
    finally:
        retriever.store.client.close()
    print(
        f"Indexed {len(pages)} pages from {parsed_path} -> "
        f"{len(parents)} parents, {len(children)} children (hash={fingerprint})."
    )


def cmd_enrich_charts(args: argparse.Namespace) -> None:
    parsed_path = Path(args.parsed_path)
    pages = json.loads(parsed_path.read_text(encoding="utf-8"))
    count = enrich_pages_with_charts(
        pages,
        raw_dir=Path(args.raw_dir),
        max_pages=args.max_pages,
        delay_sec=args.delay,
        checkpoint_path=parsed_path,
        provider=args.provider,
    )
    print(f"Enriched {count} chart pages in {parsed_path}")


def cmd_query(args: argparse.Namespace) -> None:
    retriever = FinRAGRetriever(use_reranker=True)
    try:
        pipeline = FinCRAGPipeline(retriever=retriever)
        resp = pipeline.run(args.question, use_cache=not args.no_cache)
    finally:
        retriever.store.client.close()
    print("\n=== Answer ===")
    print(resp.answer)
    if resp.calculations:
        print("\n=== Python Calculations ===")
        print(json.dumps(resp.calculations, indent=2))
    tel = resp.telemetry
    tok = tel.get("tokens", {})
    print(
        f"\n[Sub-queries: {len(resp.sub_queries)} | Retries: {resp.retries_used} | "
        f"Refused: {resp.refused} | CacheHit: {resp.cache_hit} | "
        f"Total: {tel.get('total_ms', 0):.0f}ms | Tokens: {tok.get('total_tokens', 0)}]"
    )
    if tel.get("stages_ms"):
        stages_str = " | ".join(f"{k}={v:.0f}ms" for k, v in tel["stages_ms"].items())
        print(f"[Stages: {stages_str}]")


def _load_capture_records(capture_path: Path) -> list[dict]:
    if not capture_path.exists():
        raise FileNotFoundError(
            f"Captured outputs not found at '{capture_path}'. "
            "Run `python main.py eval --stage capture` first."
        )
    data = json.loads(capture_path.read_text(encoding="utf-8"))
    return data.get("records", [])


def cmd_eval(args: argparse.Namespace) -> None:
    dataset_path = Path(args.dataset)
    out_dir = Path(args.output_dir)
    prefix = args.output_prefix
    resume = not args.fresh

    ablation_out = out_dir / f"{prefix}retrieval_ablation_results.json"
    crag_out = Path(args.capture_file) if args.capture_file else (out_dir / f"{prefix}crag_results.json")
    auto_out = out_dir / f"{prefix}auto_metrics_results.json"
    judge_out = out_dir / f"{prefix}llm_judge_results.json"
    grades_out = out_dir / f"{prefix}manual_grades.json"
    report_out = out_dir / f"{prefix}generation_eval_report.json"

    stage = args.stage
    if stage is None:
        stages = ["retrieval", "capture"] if args.include_crag else ["retrieval"]
    elif stage == "score":
        stages = ["auto", "judge"]
    elif stage == "all":
        stages = ["retrieval", "capture", "auto", "judge"]
    else:
        stages = [stage]

    use_rerank = args.reranker != "off"
    prefer_cohere = args.reranker == "cohere"
    cohere_delay = args.cohere_delay if prefer_cohere else None
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else None

    if "retrieval" in stages:
        ablation = run_retrieval_ablation(
            dataset_path,
            include_reranker=use_rerank,
            prefer_cohere=prefer_cohere,
            allow_reranker_fallback=args.allow_fallback,
            cohere_min_interval_sec=cohere_delay,
            modes=modes,
            resume=resume,
            limit_per_tier=args.limit_per_tier,
            output_path=ablation_out,
        )
        print(format_ir_table(ablation))

    capture_res = None
    if "capture" in stages:
        retriever = FinRAGRetriever(
            use_reranker=use_rerank,
            reranker_prefer_cohere=prefer_cohere,
            reranker_allow_fallback=args.allow_fallback,
            cohere_min_interval_sec=cohere_delay,
        )
        try:
            pipeline = FinCRAGPipeline(retriever=retriever)
            capture_res = evaluate_crag_guardrails(
                pipeline,
                dataset_path,
                limit_per_tier=args.limit_per_tier,
                output_path=crag_out,
                resume=resume,
                delay_sec=args.delay,
            )
        finally:
            retriever.store.client.close()

    auto_res = None
    if "auto" in stages:
        records = _load_capture_records(crag_out)
        auto_res = compute_auto_metrics(records, dataset_path=dataset_path, output_path=auto_out)

    judge_res = None
    if "judge" in stages:
        records = _load_capture_records(crag_out)
        judge_res = run_llm_judge(
            records,
            output_path=judge_out,
            judge_model=args.judge_model,
            delay_sec=args.delay,
            resume=resume,
        )

    if any(x is not None for x in (capture_res, auto_res, judge_res)):
        print(format_generation_tables(capture=capture_res, auto=auto_res, judge=judge_res))

    if "manual" in stages:
        report = run_interactive_manual_grading(
            capture_path=crag_out,
            grades_path=grades_out,
            auto_path=auto_out,
            judge_path=judge_out,
            retrieval_path=ablation_out,
            report_path=report_out,
            resume=resume,
        )
        print(format_manual_summary(report))


def main() -> None:
    parser = argparse.ArgumentParser(description="FinRAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Parse and index a single financial PDF")
    p_ing.add_argument("--pdf", required=True)
    p_ing.add_argument("--company", required=True)
    p_ing.add_argument("--fiscal-year", required=True)
    p_ing.add_argument(
        "--doc-type",
        required=True,
        choices=["annual_report", "earnings_transcript", "investor_presentation", "financial_results"],
    )
    p_ing.add_argument("--quarter", default=None)
    p_ing.add_argument("--recreate", action="store_true")
    p_ing.set_defaults(func=cmd_ingest)

    p_man = sub.add_parser("ingest-manifest", help="Parse and index all PDFs in ingestion/manifest.json")
    p_man.add_argument("--manifest", default="ingestion/manifest.json")
    p_man.add_argument("--recreate", action="store_true")
    p_man.set_defaults(func=cmd_ingest_manifest)

    p_idx = sub.add_parser("index-from-json", help="Chunk and re-index from parsed_pages.json with recreate=True")
    p_idx.add_argument("--parsed-path", default="data/processed/parsed_pages.json")
    p_idx.add_argument("--qdrant-path", default=None)
    p_idx.add_argument("--embedding-model", default=None)
    p_idx.add_argument("--artifacts-dir", default="./data/processed")
    p_idx.set_defaults(func=cmd_index_from_json)

    p_ch = sub.add_parser("enrich-charts", help="Extract numbers from chart/image slides via Vision LLM")
    p_ch.add_argument("--parsed-path", default="data/processed/parsed_pages.json")
    p_ch.add_argument("--raw-dir", default="data/raw")
    p_ch.add_argument("--max-pages", type=int, default=None)
    p_ch.add_argument("--delay", type=float, default=None, help="Seconds between calls (auto-paced if omitted)")
    p_ch.add_argument("--provider", choices=["groq", "gemini"], default=None, help="Vision provider override")
    p_ch.set_defaults(func=cmd_enrich_charts)

    p_q = sub.add_parser("query", help="Ask a financial question via FinCRAG")
    p_q.add_argument("question")
    p_q.add_argument("--no-cache", action="store_true", help="Bypass disk query cache")
    p_q.set_defaults(func=cmd_query)

    p_ev = sub.add_parser("eval", help="Run modular, resumable retrieval & generation evaluations")
    p_ev.add_argument(
        "--stage",
        choices=["retrieval", "capture", "auto", "judge", "manual", "score", "all"],
        default=None,
        help="Evaluation stage to run (score=auto+judge on saved capture)",
    )
    p_ev.add_argument("--dataset", default="evals/golden_dataset.json")
    p_ev.add_argument("--include-crag", action="store_true", help="Legacy shortcut: run retrieval + capture")
    p_ev.add_argument("--limit-per-tier", type=int, default=None)
    p_ev.add_argument("--reranker", choices=["cohere", "local", "off"], default="cohere")
    p_ev.add_argument("--allow-fallback", action="store_true", help="Allow Cohere -> local BGE fallback on error")
    p_ev.add_argument("--cohere-delay", type=float, default=6.5, help="Min seconds between Cohere API calls (trial safety)")
    p_ev.add_argument("--delay", type=float, default=4.0, help="Delay seconds between Groq queries in capture/judge")
    p_ev.add_argument("--modes", default=None, help="Comma-separated retrieval modes (e.g. hybrid_rerank)")
    p_ev.add_argument("--judge-model", default=None, help="Groq judge model (default: qwen/qwen3.8-27b)")
    p_ev.add_argument("--capture-file", default=None, help="Override path to crag_results.json for offline scoring")
    p_ev.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and re-run from scratch")
    p_ev.add_argument("--output-dir", default="evals")
    p_ev.add_argument("--output-prefix", default="")
    p_ev.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
