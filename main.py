import argparse
import json
from pathlib import Path

from crag.pipeline import FinCRAGPipeline
from evals.ir_metrics import run_retrieval_ablation
from evals.ragas_eval import evaluate_crag_guardrails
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
    pipeline = FinCRAGPipeline(retriever=retriever)
    resp = pipeline.run(args.question, use_cache=not args.no_cache)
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


def cmd_eval(args: argparse.Namespace) -> None:
    dataset_path = Path(args.dataset)
    out_dir = Path(args.output_dir)
    prefix = args.output_prefix
    ablation_out = out_dir / f"{prefix}retrieval_ablation_results.json"
    ablation = run_retrieval_ablation(
        dataset_path,
        prefer_cohere=False,
        allow_reranker_fallback=False,
        limit_per_tier=args.limit_per_tier,
        output_path=ablation_out,
    )
    print("\n=== Retrieval Ablation ===")
    print(json.dumps(ablation, indent=2))

    if args.include_crag:
        crag_out = out_dir / f"{prefix}crag_results.json"
        retriever = FinRAGRetriever(
            use_reranker=True,
            reranker_prefer_cohere=False,
            reranker_allow_fallback=False,
        )
        try:
            pipeline = FinCRAGPipeline(retriever=retriever)
            crag_eval = evaluate_crag_guardrails(
                pipeline,
                dataset_path,
                limit_per_tier=args.limit_per_tier,
                output_path=crag_out,
            )
            print("\n=== CRAG Guardrail Metrics ===")
            summary = {k: v for k, v in crag_eval.items() if k != "records"}
            print(json.dumps(summary, indent=2))
        finally:
            retriever.store.client.close()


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

    p_ev = sub.add_parser("eval", help="Run retrieval ablation & CRAG evaluation")
    p_ev.add_argument("--dataset", default="evals/golden_dataset.json")
    p_ev.add_argument("--include-crag", action="store_true")
    p_ev.add_argument("--limit-per-tier", type=int, default=None)
    p_ev.add_argument("--output-dir", default="evals")
    p_ev.add_argument("--output-prefix", default="")
    p_ev.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
