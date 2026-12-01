import argparse
import json
from pathlib import Path

from crag.pipeline import FinCRAGPipeline
from evals.ir_metrics import run_retrieval_ablation
from evals.ragas_eval import evaluate_crag_guardrails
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

    retriever = FinRAGRetriever(use_reranker=False)
    retriever.index(parents, children, recreate=args.recreate)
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
    retriever = FinRAGRetriever(use_reranker=False)
    retriever.index(parents, children, recreate=args.recreate)
    print(f"Manifest ingested: {len(all_pages)} pages -> {len(parents)} parents, {len(children)} children.")


def cmd_query(args: argparse.Namespace) -> None:
    retriever = FinRAGRetriever(use_reranker=True)
    pipeline = FinCRAGPipeline(retriever=retriever)
    resp = pipeline.run(args.question)
    print("\n=== Answer ===")
    print(resp.answer)
    if resp.calculations:
        print("\n=== Python Calculations ===")
        print(json.dumps(resp.calculations, indent=2))
    print(f"\n[Sub-queries: {len(resp.sub_queries)} | Retries: {resp.retries_used} | Refused: {resp.refused}]")


def cmd_eval(args: argparse.Namespace) -> None:
    dataset_path = Path(args.dataset)
    ablation = run_retrieval_ablation(dataset_path)
    print("\n=== Retrieval Ablation ===")
    print(json.dumps(ablation, indent=2))

    if args.include_crag:
        retriever = FinRAGRetriever(use_reranker=True)
        pipeline = FinCRAGPipeline(retriever=retriever)
        crag_eval = evaluate_crag_guardrails(pipeline, dataset_path)
        print("\n=== CRAG Guardrail Metrics ===")
        summary = {k: v for k, v in crag_eval.items() if k != "records"}
        print(json.dumps(summary, indent=2))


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

    p_q = sub.add_parser("query", help="Ask a financial question via FinCRAG")
    p_q.add_argument("question")
    p_q.set_defaults(func=cmd_query)

    p_ev = sub.add_parser("eval", help="Run retrieval ablation & CRAG evaluation")
    p_ev.add_argument("--dataset", default="evals/golden_dataset_template.json")
    p_ev.add_argument("--include-crag", action="store_true")
    p_ev.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
